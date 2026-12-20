use super::{
    DayReport, Growth, Readings, Region, Store, Tables, Version,
    archive::{Archive, Boundary},
    growth::Capacities,
    launch::LaunchPlans,
    layered::Layered,
    lifecycle::LifecycleStage,
    reading::Request,
    written::Written,
};
use crate::{
    fault::FaultKinds,
    filter::ActiveSet,
    index::{Index, IndexId, IndexStore},
    near::NearStore,
    operator::RowCopy,
    overall::{Gauge, OverallStore},
    parameters::Parameters,
    play::Play,
    policy::PolicyPlan,
    schedule::CompiledSchedule,
    state::CensusStore,
    system::{ConfigId, Moment},
    table::{
        ColumnId, ColumnSpan, Extents, LatticeShape, Measure, Mirror, Storage, Table, TableInput,
        TableInputLaunch, TableLayout, TableName, TableSchema,
    },
};
use anyhow::{Result, anyhow};
use bad_econ_compute::{
    Device,
    gpu::{device::WordRange, tensor},
    parallel::columns::{Places, WordPatch, patch_words},
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Echoing, Survey, SurveyKind},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::LaunchArg;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::{Arc, Mutex, MutexGuard},
};

type Source = Arc<dyn Fn(&World) -> BoundArgument + Send + Sync>;

#[derive(Clone)]
pub(super) struct Supply {
    pub source: Source,
    over: Option<&'static str>,
}

impl Supply {
    pub fn fixed(source: impl Fn() -> BoundArgument + Send + Sync + 'static) -> Self {
        Self {
            source: Arc::new(move |_| source()),
            over: None,
        }
    }

    pub fn shared(&self, own: &World, other: &Self, world: &World) -> bool {
        let together = |name| own.table(name).coincides(world.table(name));
        Arc::ptr_eq(&self.source, &other.source) && self.over.is_none_or(together)
    }
}

#[derive(Clone)]
pub struct TableStore {
    pub schema: Arc<TableSchema>,
    pub layout: TableLayout,
    pub buffer: CubeTensor,
    pub storage: Storage,
    pub base: usize,
    pub stride: usize,
    pub rows: usize,
    pub lattice: Option<LatticeShape>,
    pub derived: Derived,
}

#[derive(Clone)]
pub struct TableShape {
    pub schema: Arc<TableSchema>,
    pub layout: TableLayout,
}

impl TableShape {
    pub fn rows<T: TableName>() -> Self {
        Self {
            schema: Arc::new(TableSchema::rows::<T>()),
            layout: TableLayout::new([]),
        }
    }

    pub fn of<T: Table>(extents: &Extents) -> Self {
        let schema = Arc::new(T::schema());
        Self {
            layout: schema.layout(extents),
            schema,
        }
    }
}

impl TableStore {
    pub fn within(
        shape: &TableShape,
        buffer: CubeTensor,
        storage: Storage,
        base: usize,
        rows: usize,
    ) -> Self {
        Self {
            schema: shape.schema.clone(),
            layout: shape.layout.clone(),
            buffer,
            storage,
            base,
            stride: rows,
            rows,
            lattice: None,
            derived: Derived::default(),
        }
    }

    pub fn new(device: &Device, schema: Arc<TableSchema>, extents: &Extents, rows: usize) -> Self {
        Self::unwritten(device, schema, extents, rows).wiped(device)
    }

    pub fn unwritten(
        device: &Device,
        schema: Arc<TableSchema>,
        extents: &Extents,
        rows: usize,
    ) -> Self {
        let layout = schema.layout(extents);
        Self::allocated(device, schema, layout, rows)
    }

    fn wiped(self, device: &Device) -> Self {
        device.clear(&self.buffer);
        self
    }

    pub fn laid_over<T: Table>(buffer: &CubeTensor, rows: usize) -> Self {
        let shape = TableShape::of::<T>(&Extents::default());
        assert!(
            shape.layout.row_words() * rows <= buffer.meta.num_elements(),
            "{rows} rows of {} do not fit the buffer they are laid over",
            T::NAME
        );
        Self::within(&shape, buffer.clone(), Storage { owner: T::NAME }, 0, rows)
    }

    pub fn cleared<T: Table>(device: &Device, rows: usize) -> Self {
        Self::new(device, Arc::new(T::schema()), &Extents::default(), rows)
    }

    pub fn filled<T: Table, M: From<Mirror> + Into<Mirror>, R>(
        device: &Device,
        records: impl IntoIterator<Item = R, IntoIter: ExactSizeIterator>,
        fill: impl Fn(&mut M, usize, R),
    ) -> Self {
        let records = records.into_iter();
        Self::unwritten(
            device,
            Arc::new(T::schema()),
            &Extents::default(),
            records.len(),
        )
        .refilled::<M, R>(device, records, fill)
    }

    pub fn written<T: Table, M: From<Mirror> + Into<Mirror>>(
        device: &Device,
        rows: usize,
        write: impl FnOnce(&mut M),
    ) -> Self {
        Self::unwritten(device, Arc::new(T::schema()), &Extents::default(), rows)
            .rewritten::<M>(device, rows, write)
    }

    pub fn numbered<T: TableName>(device: &Device, rows: usize) -> Self {
        Self::within(
            &TableShape::rows::<T>(),
            device.blank(),
            Storage { owner: T::NAME },
            0,
            rows,
        )
    }

    pub fn vacant<T: Table>(device: &Device) -> Self {
        Self::cleared::<T>(device, 0)
    }

    pub fn refilled<M: From<Mirror> + Into<Mirror>, R>(
        &self,
        device: &Device,
        records: impl IntoIterator<Item = R, IntoIter: ExactSizeIterator>,
        fill: impl Fn(&mut M, usize, R),
    ) -> Self {
        let records = records.into_iter();
        self.rewritten::<M>(device, records.len(), |mirror| {
            records
                .enumerate()
                .for_each(|(row, record)| fill(mirror, row, record));
        })
    }

    pub fn rewritten<M: From<Mirror> + Into<Mirror>>(
        &self,
        device: &Device,
        rows: usize,
        write: impl FnOnce(&mut M),
    ) -> Self {
        let store = match rows == self.rows {
            true => Self {
                derived: Derived::default(),
                ..self.clone()
            },
            false => self.reallocated(device, rows),
        };
        let mut mirror = M::from(store.mirror());
        write(&mut mirror);
        store.write(device, &mirror.into());
        store
    }

    pub(super) fn write(&self, device: &Device, mirror: &Mirror) {
        let region = self.region();
        assert!(
            mirror.words.len() == region.len(),
            "{} has no room for the rows written to it",
            self.schema.name
        );
        if !region.is_empty() {
            let cells = tensor::word_slice(&self.buffer, region.start, region.len());
            device.write(&cells, &mirror.words);
        }
    }

    fn allocated(
        device: &Device,
        schema: Arc<TableSchema>,
        layout: TableLayout,
        rows: usize,
    ) -> Self {
        let stride = schema.capacity(rows);
        let buffer = device.empty((layout.row_words() * stride).max(1));
        Self {
            storage: Storage { owner: schema.name },
            schema,
            layout,
            buffer,
            base: 0,
            stride,
            rows,
            lattice: None,
            derived: Derived::default(),
        }
    }

    pub(super) fn words_argument(&self) -> BoundArgument {
        BoundArgument::new::<Words>(self.storage.owner, self.buffer.buffer_arg())
    }

    pub(super) fn argument(&self, layout: TableLayout) -> BoundArgument {
        BoundArgument::new::<TableInput>(
            self.schema.name,
            TableInputLaunch {
                storage: self.storage,
                base: self.base as u32,
                stride: self.stride as u32,
                rows: self.rows as u32,
                width: self.lattice.map_or(self.rows, LatticeShape::width).max(1) as u32,
                layout,
            },
        )
    }

    pub(super) fn coincides(&self, other: &Self) -> bool {
        let columnless = self.layout.row_words() == 0 && self.storage.owner == self.schema.name;
        let placed = (self.base, self.stride, self.rows) == (other.base, other.stride, other.rows);
        columnless || placed && tensor::same_buffer(&self.buffer, &other.buffer)
    }

    pub(super) fn lies_like(&self, other: &Self) -> bool {
        (self.schema.name, self.storage, self.base, self.stride)
            == (other.schema.name, other.storage, other.base, other.stride)
            && self.layout.digest() == other.layout.digest()
            && tensor::same_buffer(&self.buffer, &other.buffer)
    }

    pub(super) fn region(&self) -> Range<usize> {
        self.base..self.base + self.layout.row_words() * self.stride
    }

    pub(super) fn cells(&self, span: &ColumnSpan) -> Range<usize> {
        let start = self.base + span.start as usize * self.stride;
        start..start + span.row_words() as usize * self.stride
    }

    pub(super) fn columns(&self) -> impl Iterator<Item = ColumnId> {
        self.layout.spans().iter().map(|span| span.column)
    }

    pub(super) fn fresh(&self) -> Self {
        Self {
            derived: Derived::default(),
            ..self.clone()
        }
    }

    pub fn column(&self, column: ColumnId) -> CubeTensor {
        let cells = self.cells(&self.layout.span(column));
        tensor::word_slice(&self.buffer, cells.start, cells.len())
    }

    pub fn owned(&self) -> &CubeTensor {
        assert!(
            self.base == 0,
            "{} shares its buffer with another table",
            self.schema.name
        );
        &self.buffer
    }

    pub fn sized(&self, device: &Device, rows: usize) -> Self {
        self.reallocated(device, rows).wiped(device)
    }

    fn reallocated(&self, device: &Device, rows: usize) -> Self {
        Self::allocated(device, self.schema.clone(), self.layout.clone(), rows)
    }

    pub fn laid_out(self, lattice: LatticeShape) -> Self {
        Self {
            lattice: Some(lattice),
            ..self
        }
    }

    pub fn with_rows(&self, rows: usize) -> Self {
        assert!(
            rows <= self.stride,
            "{} has no room for {rows} rows",
            self.schema.name
        );
        Self {
            rows,
            ..self.fresh()
        }
    }

    pub fn duplicate(&self, device: &Device) -> Self {
        let copy = Self {
            buffer: device.empty(self.words()),
            storage: Storage {
                owner: self.schema.name,
            },
            base: 0,
            ..self.fresh()
        };
        RowCopy {
            source: self,
            target: &copy,
            rows: self.stride,
            places: Places::After(0),
        }
        .run(device);
        copy
    }

    pub fn words(&self) -> usize {
        (self.layout.row_words() * self.stride).max(1)
    }

    pub fn mirror(&self) -> Mirror {
        Mirror::empty(self.layout.clone(), self.stride, self.rows)
    }

    pub fn download(&self, device: &Device) -> Result<Mirror> {
        let region = self.region();
        Ok(Mirror {
            words: device.read_range(&self.buffer, region.start, region.len())?,
            ..self.mirror()
        })
    }
}

pub struct World {
    pub device: Device,
    pub moment: Moment,
    pub extents: Extents,
    pub tables: Tables,
    pub policies: Arc<PolicyPlan>,
    pub fault_kinds: FaultKinds,
    pub faults: CubeTensor,
    pub report: DayReport,
    pub(super) unopened: Arc<BTreeSet<ColumnId>>,
    pub(super) plans: Arc<LaunchPlans>,
    pub(super) supplies: Layered<ConfigId, Supply>,
    pub(super) written: Written,
    pub(super) schedule: Option<CompiledSchedule>,
    pub(super) lifecycle: Vec<LifecycleStage>,
    pub(super) archive: Archive,
    pub(super) identities: BTreeMap<&'static str, u64>,
}

pub(super) enum SurveyStore {
    Near(NearStore),
    Overall(OverallStore),
    Census(CensusStore),
}

impl SurveyStore {
    fn take(device: &Device, table: &TableStore, survey: Survey) -> Self {
        let column = survey.column;
        match survey.kind {
            SurveyKind::Nearby => Self::Near(NearStore::build(device, table, column)),
            SurveyKind::Census(states) => {
                Self::Census(CensusStore::build(device, table, column, states))
            }
            SurveyKind::Overall => {
                let measure = table.schema.column(column).map(|column| column.measure);
                let gauge = match measure {
                    Some(Measure::Reading) => Gauge::Decimal,
                    Some(Measure::Amount) | None => Gauge::Whole,
                };
                Self::Overall(OverallStore::build(device, table, column, gauge))
            }
        }
    }

    pub(super) fn argument(&self, survey: Survey) -> BoundArgument {
        match self {
            Self::Near(near) => near.argument(survey),
            Self::Overall(overall) => overall.argument(survey),
            Self::Census(census) => census.argument(survey),
        }
    }
}

#[derive(Default)]
struct DerivedStores {
    indexes: BTreeMap<IndexId, Arc<IndexStore>>,
    surveys: BTreeMap<Survey, Arc<SurveyStore>>,
    active: BTreeMap<&'static str, Arc<ActiveSet>>,
    scratch: BTreeMap<Scratch, CubeTensor>,
    pasts: BTreeMap<Vec<ColumnId>, PastBuffers>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scratch {
    Gift(ColumnId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Echo {
    Untried,
    Fresh,
    Spoiled,
}

struct PastBuffers {
    front: CubeTensor,
    back: CubeTensor,
    echo: Echo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PastSource {
    Table,
    Echo,
}

pub(super) struct OpenPast {
    pub past: CubeTensor,
    pub next: Option<CubeTensor>,
    pub source: PastSource,
}

#[derive(Clone, Default)]
pub struct Derived {
    stores: Arc<Mutex<DerivedStores>>,
}

impl Derived {
    fn stores(&self) -> MutexGuard<'_, DerivedStores> {
        self.stores.lock().expect("derived stores")
    }

    pub fn clear(&self) {
        *self.stores() = DerivedStores::default();
    }

    pub(super) fn index(
        &self,
        id: IndexId,
        domain: usize,
        build: impl FnOnce() -> IndexStore,
    ) -> Arc<IndexStore> {
        let known = self
            .stores()
            .indexes
            .get(&id)
            .filter(|index| index.spans(domain))
            .cloned();
        known.unwrap_or_else(|| {
            let built = Arc::new(build());
            self.stores().indexes.insert(id, built.clone());
            built
        })
    }

    pub(crate) fn rekey(
        &self,
        from: &Self,
        rekey: impl Fn(IndexId, &Arc<IndexStore>) -> Arc<IndexStore>,
    ) {
        let held = from.stores().indexes.clone();
        self.stores().indexes = held
            .iter()
            .map(|(&id, index)| (id, rekey(id, index)))
            .collect();
    }

    fn survey(&self, survey: Survey, take: impl FnOnce() -> SurveyStore) -> Arc<SurveyStore> {
        let known = self.stores().surveys.get(&survey).cloned();
        known.unwrap_or_else(|| {
            let taken = Arc::new(take());
            self.stores().surveys.insert(survey, taken.clone());
            taken
        })
    }

    pub(super) fn active(
        &self,
        name: &'static str,
        build: impl FnOnce() -> ActiveSet,
    ) -> Arc<ActiveSet> {
        let known = self.stores().active.get(name).cloned();
        known.unwrap_or_else(|| {
            let built = Arc::new(build());
            self.stores().active.insert(name, built.clone());
            built
        })
    }

    pub(crate) fn scratch(&self, device: &Device, held: Scratch, words: usize) -> CubeTensor {
        let mut stores = self.stores();
        let known = stores
            .scratch
            .remove(&held)
            .filter(|buffer| buffer.meta.num_elements() == words);
        let buffer = known.unwrap_or_else(|| device.empty(words));
        stores.scratch.insert(held, buffer.clone());
        buffer
    }

    pub(super) fn open_past(
        &self,
        device: &Device,
        columns: Vec<ColumnId>,
        words: usize,
        echoing: Echoing,
    ) -> OpenPast {
        let mut stores = self.stores();
        let known = stores
            .pasts
            .remove(&columns)
            .filter(|past| past.front.meta.num_elements() == words);
        let held = known.unwrap_or_else(|| PastBuffers {
            front: device.empty(words),
            back: device.empty(match echoing {
                Echoing::EveryRow => words,
                Echoing::Silent => 1,
            }),
            echo: match echoing {
                Echoing::EveryRow => Echo::Untried,
                Echoing::Silent => Echo::Spoiled,
            },
        });
        let source = match held.echo {
            Echo::Fresh => PastSource::Echo,
            Echo::Untried | Echo::Spoiled => PastSource::Table,
        };
        let opened = match held.echo {
            Echo::Fresh => PastBuffers {
                front: held.back,
                back: held.front,
                echo: Echo::Untried,
            },
            Echo::Untried | Echo::Spoiled => held,
        };
        let open = OpenPast {
            past: opened.front.clone(),
            next: (opened.echo == Echo::Untried).then(|| opened.back.clone()),
            source,
        };
        stores.pasts.insert(columns, opened);
        open
    }

    pub(super) fn echoed(&self, columns: &[ColumnId]) {
        if let Some(past) = self.stores().pasts.get_mut(columns)
            && past.echo == Echo::Untried
        {
            past.echo = Echo::Fresh;
        }
    }

    fn wrote(&self, columns: &BTreeSet<ColumnId>) {
        let mut stores = self.stores();
        stores
            .pasts
            .iter_mut()
            .filter(|(kept, past)| {
                past.echo == Echo::Fresh && kept.iter().any(|column| columns.contains(column))
            })
            .for_each(|(_, past)| past.echo = Echo::Spoiled);
        stores
            .indexes
            .retain(|index, _| !columns.contains(&index.column));
        stores
            .surveys
            .retain(|survey, _| !columns.contains(&survey.column));
        stores
            .active
            .retain(|_, active| active.reads.iter().all(|column| !columns.contains(column)));
    }
}

pub struct Hosting {
    pub device: Device,
    pub moment: Moment,
    pub extents: Extents,
    pub fault_kinds: FaultKinds,
    pub faults: CubeTensor,
}

impl World {
    pub fn hosted(hosting: Hosting) -> Self {
        Self {
            device: hosting.device,
            moment: hosting.moment,
            extents: hosting.extents,
            tables: Tables::default(),
            policies: Arc::default(),
            fault_kinds: hosting.fault_kinds,
            faults: hosting.faults,
            report: DayReport::default(),
            unopened: Arc::default(),
            plans: Arc::default(),
            supplies: Layered::default(),
            written: Written::default(),
            schedule: None,
            lifecycle: Vec::new(),
            archive: Archive::default(),
            identities: BTreeMap::new(),
        }
    }

    pub fn holding(device: &Device, tables: impl IntoIterator<Item = TableStore>) -> Self {
        let fault_kinds = FaultKinds::new([]);
        let faults = device.tensor(&vec![0; fault_kinds.words()]);
        let mut world = Self::hosted(Hosting {
            device: device.clone(),
            moment: Moment::default(),
            extents: Extents::default(),
            fault_kinds,
            faults,
        });
        world.adopt(tables);
        world
    }

    pub fn beside(&self, tables: impl IntoIterator<Item = TableStore>) -> Self {
        let mut world = Self {
            device: self.device.clone(),
            moment: self.moment,
            extents: self.extents.clone(),
            tables: self.tables.clone(),
            policies: self.policies.clone(),
            fault_kinds: self.fault_kinds.clone(),
            faults: self.faults.clone(),
            report: DayReport::default(),
            unopened: self.unopened.clone(),
            plans: self.plans.clone(),
            supplies: self.supplies.clone(),
            written: self.written.clone(),
            schedule: None,
            lifecycle: Vec::new(),
            archive: Archive::default(),
            identities: BTreeMap::new(),
        };
        world.adopt(tables);
        world
    }

    pub fn play(&self) -> Play<'_> {
        Play::new(self)
    }

    pub fn table(&self, name: &str) -> &TableStore {
        self.tables
            .get(name)
            .unwrap_or_else(|| panic!("no module declares the table {name}"))
    }

    pub(crate) fn index(&self, id: IndexId) -> Arc<IndexStore> {
        let table = self.table(id.column.table);
        table.derived.index(id, IndexStore::domain(id, self), || {
            IndexStore::build(&self.device, table, id, self)
        })
    }

    pub fn grouped<I: Index>(&self) -> Result<Vec<Vec<u32>>> {
        self.index(I::id()).read(&self.device)
    }

    pub(super) fn survey(&self, survey: Survey) -> Arc<SurveyStore> {
        let table = self.table(survey.column.table);
        table
            .derived
            .survey(survey, || SurveyStore::take(&self.device, table, survey))
    }

    pub fn supply<P: LaunchArg>(
        &mut self,
        source: impl Fn() -> P::RuntimeArg + Send + Sync + 'static,
    ) -> &mut Self
    where
        P::RuntimeArg: 'static,
    {
        self.source(
            ConfigId::of::<P>(),
            Supply::fixed(move || ConfigId::argument::<P>(source())),
        )
    }

    pub fn supply_over<T: TableName, P: LaunchArg>(
        &mut self,
        source: impl Fn(&TableStore) -> P::RuntimeArg + Send + Sync + 'static,
    ) -> &mut Self
    where
        P::RuntimeArg: 'static,
    {
        self.source(
            ConfigId::of::<P>(),
            Supply {
                source: Arc::new(move |world| {
                    ConfigId::argument::<P>(source(world.table(T::NAME)))
                }),
                over: Some(T::NAME),
            },
        )
    }

    fn source(&mut self, config: ConfigId, supply: Supply) -> &mut Self {
        self.supplies.insert(config, supply);
        self
    }

    pub fn withdraw<P: 'static>(&mut self) {
        self.supplies.remove(&ConfigId::of::<P>());
    }

    pub fn tune<P: Parameters>(&mut self, parameters: P) {
        self.supply::<P>(move || parameters.launch());
    }

    pub fn follow<R: Region>(&mut self) {
        let owner = self.region::<R>().storage.owner;
        let trail = self.archive.follow(owner);
        let blank = self.device.blank();
        self.source(
            ConfigId::of::<R>(),
            Supply::fixed(move || trail.argument::<R>(&blank)),
        );
    }

    pub fn retrace<R: Region>(&self) {
        self.archive
            .retrace(&self.device, self.region::<R>(), R::COLUMNS);
    }

    fn region<R: Region>(&self) -> &TableStore {
        self.table(R::COLUMNS[0].table)
    }

    pub fn schedule(&self) -> Option<&CompiledSchedule> {
        self.schedule.as_ref()
    }

    pub fn download<T: Table, M: From<Mirror>>(&self) -> Result<M> {
        self.table(<T as TableName>::NAME)
            .download(&self.device)
            .map(M::from)
    }

    pub fn read<T: Table>(&self) -> Result<T::Mirror> {
        self.download::<T, T::Mirror>()
    }

    pub fn read_audited<T: Table>(&self) -> Result<T::Mirror> {
        let columns = self.archive.table(T::NAME)?.columns().collect::<Vec<_>>();
        Ok(self.read_columns(Version::Audited, &columns)?.table::<T>())
    }

    pub fn read_columns(&self, version: Version, columns: &[ColumnId]) -> Result<Readings> {
        let tables = columns.iter().map(|column| column.table);
        let requests = tables
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|name| match version {
                Version::Live => {
                    let table = self.table(name);
                    Ok(Request::new(table, columns, |run| {
                        [WordRange {
                            tensor: &table.buffer,
                            start: run.start,
                            words: run.len(),
                        }]
                    }))
                }
                Version::Audited => {
                    let table = self.archive.table(name)?;
                    Ok(Request::new(table, columns, |run| {
                        self.archive.pieces(table, run)
                    }))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Readings::read(&self.device, &requests)
    }

    pub fn read_store<T: TableName>(&self, version: Version) -> Result<Vec<u32>> {
        let pieces = match version {
            Version::Live => {
                let table = self.table(T::NAME);
                vec![WordRange {
                    tensor: &table.buffer,
                    start: 0,
                    words: self.store(table.storage.owner).words(),
                }]
            }
            Version::Audited => {
                let words = self.archive.store(T::NAME)?.words();
                self.archive
                    .pieces(self.archive.table(T::NAME)?, 0..words)
                    .collect()
            }
        };
        Ok(self.device.read_pieces(&pieces)?.concat())
    }

    pub fn recall<T: TableName>(&self) -> Result<Store> {
        self.archive.recall(&self.device, T::NAME)
    }

    pub fn rows<T: Table>(&self) -> usize {
        self.table(<T as TableName>::NAME).rows
    }

    pub fn fill<T: Table>(&mut self, fill: impl Fn(&mut T::Mirror, usize)) {
        let mut mirror = self.empty::<T, T::Mirror>();
        (0..self.rows::<T>()).for_each(|row| fill(&mut mirror, row));
        self.upload::<T>(&mirror.into());
    }

    pub fn empty<T: Table, M: From<Mirror>>(&self) -> M {
        M::from(self.table(<T as TableName>::NAME).mirror())
    }

    pub fn upload<T: Table>(&mut self, mirror: &Mirror) {
        self.upload_named(T::NAME, mirror);
    }

    pub(super) fn upload_named(&mut self, name: &'static str, mirror: &Mirror) {
        let mirror = &self.identified(name, mirror);
        self.resize(&[Growth::named(name, mirror.rows).holding(mirror.stride)]);
        self.table(name).write(&self.device, mirror);
        self.wrote_all(name);
        self.forget_derived();
    }

    pub(super) fn forget_derived(&self) {
        self.tables.values().for_each(|table| table.derived.clear());
    }

    pub fn adopt(&mut self, tables: impl IntoIterator<Item = TableStore>) {
        tables.into_iter().for_each(|table| self.admit(table));
    }

    fn admit(&mut self, table: TableStore) {
        let name = table.schema.name;
        if self.unopened.iter().any(|column| column.table == name) {
            Arc::make_mut(&mut self.unopened).retain(|column| column.table != name);
        }
        self.tables.insert(table);
    }

    pub fn holds(&self, table: &TableStore) -> bool {
        self.tables
            .get(table.schema.name)
            .is_some_and(|held| held.coincides(table))
    }

    pub(super) fn kept(&self) -> impl Iterator<Item = &TableStore> {
        self.tables
            .values()
            .filter(|table| self.archive.keeps(table))
    }

    pub(super) fn store(&self, owner: &'static str) -> Store {
        let tables = self.tables.values();
        Store::of(
            owner,
            tables
                .filter(|table| table.storage.owner == owner)
                .cloned()
                .collect(),
        )
    }

    pub(super) fn replace(&mut self, store: Store) {
        self.archive.lose_trail(store.owner());
        let columns = store.tables().iter().flat_map(TableStore::columns);
        self.wrote(&columns.collect());
        self.adopt(store.into_tables());
    }

    pub fn keep(&mut self, store: impl Into<Store>) {
        let store = store.into();
        let known = self
            .kept()
            .map(|table| table.schema.name)
            .collect::<BTreeSet<_>>();
        let held = store
            .tables()
            .iter()
            .map(|table| table.schema.name)
            .collect::<BTreeSet<_>>();
        let gone = self
            .tables
            .values()
            .filter(|table| table.storage.owner == store.owner())
            .map(|table| table.schema.name)
            .filter(|name| !held.contains(name))
            .collect::<Vec<_>>();
        gone.into_iter().for_each(|name| self.tables.remove(name));
        self.archive.keep(store.owner());
        self.replace(store);
        if !held.is_subset(&known) {
            let schemas = self.kept().map(|table| table.schema.as_ref());
            self.policies = Arc::new(PolicyPlan::of(schemas));
        }
        if self.archive.holds_a_day() {
            self.stamp_unidentified();
        }
    }

    pub fn save(&mut self) {
        if self.kept().next().is_some() {
            self.stamp_unidentified();
            self.tables.merge();
            let boundary = Boundary {
                tables: self.tables.clone(),
                policies: self.policies.clone(),
                identities: self.identities.clone(),
                moment: self.moment,
            };
            self.archive.save(&self.device, boundary, &self.written);
        }
    }

    pub fn rewind(&mut self) {
        if let Some(boundary) = self.archive.rewind(&self.device, &self.written) {
            self.tables = boundary.tables;
            self.policies = boundary.policies;
            self.identities = boundary.identities;
            self.moment = boundary.moment;
        }
        self.clear_faults();
        self.forget_derived();
    }

    fn resize(&mut self, growths: &[Growth]) {
        let capacities = Capacities::of(growths, |name| self.table(name));
        capacities
            .moving(&self.tables)
            .into_iter()
            .for_each(|owner| {
                let store = self.store(owner);
                self.replace(store.widened(&self.device, |table| capacities.of_table(table)));
            });
        growths.iter().for_each(|growth| {
            let sized = self.table(growth.table).with_rows(growth.rows);
            self.tables.insert(sized);
        });
    }

    pub fn grow(&mut self, growths: impl IntoIterator<Item = Growth>) {
        let growths = growths.into_iter().collect::<Vec<_>>();
        let held = growths
            .iter()
            .map(|growth| self.table(growth.table).clone())
            .collect::<Vec<_>>();
        self.resize(&growths);
        held.iter().zip(&growths).for_each(|(before, growth)| {
            assert!(
                before.rows <= growth.rows,
                "{} cannot grow from {} rows to {}",
                growth.table,
                before.rows,
                growth.rows
            );
            let added = before.rows..growth.rows;
            let table = self.table(growth.table);
            if tensor::same_buffer(&before.buffer, &table.buffer) {
                self.clear_rows(table, table.layout.spans().into(), added.clone());
            }
            self.wrote_all(growth.table);
            self.stamp(growth.table, added);
        });
    }

    pub fn growth_bytes(&self, growths: &[Growth]) -> u64 {
        let capacities = Capacities::of(growths, |name| self.table(name));
        let moving = capacities.moving(&self.tables).into_iter();
        let words = moving.map(|owner| {
            let words = capacities.words(&self.store(owner));
            words + self.archive.additional_words(owner, words)
        });
        (words.sum::<usize>() * size_of::<u32>()) as u64
    }

    pub fn append(&mut self, more: &TableStore) {
        let name = more.schema.name;
        let rows = self.table(name).rows;
        let numbered = self.identity_column(name);
        self.grow([Growth::named(name, rows + more.rows)]);
        RowCopy {
            source: &TableStore {
                layout: more.layout.retain(|column| Some(column) != numbered),
                ..more.clone()
            },
            target: self.table(name),
            rows: more.rows,
            places: Places::After(rows),
        }
        .run(&self.device);
    }

    pub fn amend<T: TableName>(&self, patches: &[WordPatch]) {
        patch_words(&self.device, &self.table(T::NAME).buffer, patches);
        self.wrote_store::<T>();
    }

    pub fn wrote_store<T: TableName>(&self) {
        self.wrote(&self.stored_with(&[T::NAME]));
    }

    pub(crate) fn opens(&self, column: ColumnId) -> bool {
        !self.unopened.contains(&column)
    }

    pub(super) fn stored_with(&self, names: &[&'static str]) -> BTreeSet<ColumnId> {
        let owners = names
            .iter()
            .map(|name| self.table(name).storage.owner)
            .collect::<BTreeSet<_>>();
        self.tables
            .values()
            .filter(|table| owners.contains(table.storage.owner))
            .flat_map(TableStore::columns)
            .collect()
    }

    pub fn wrote(&self, columns: &BTreeSet<ColumnId>) {
        self.written.note(columns);
        self.outdate(columns);
    }

    pub(super) fn launched(&self, columns: &Arc<BTreeSet<ColumnId>>) {
        self.written.launched(columns);
        self.outdate(columns);
    }

    fn outdate(&self, columns: &BTreeSet<ColumnId>) {
        self.tables
            .values()
            .for_each(|table| table.derived.wrote(columns));
    }

    pub(super) fn wrote_all(&self, name: &str) {
        self.wrote(&self.table(name).columns().collect());
    }

    pub fn clear_faults(&self) {
        self.device.clear(&self.faults);
    }

    pub fn clear_progress(&self) {
        self.device
            .clear_outside(&self.faults, self.fault_kinds.span());
    }

    pub fn check(&self) -> Result<()> {
        self.check_words(&self.device.read(&self.faults)?)
    }

    pub fn check_words(&self, words: &[u32]) -> Result<()> {
        let raised = self.fault_kinds.raised(words);
        raised.is_empty().then_some(()).ok_or_else(|| {
            let names = raised
                .iter()
                .map(|fault| fault.name())
                .collect::<Vec<_>>()
                .join(", ");
            anyhow!("day {} raised {names}", self.moment.day)
        })
    }
}
