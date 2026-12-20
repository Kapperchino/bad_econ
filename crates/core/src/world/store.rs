use super::{DayReport, launch::LaunchPlans, lifecycle::LifecycleStage};
use crate::{
    fault::FaultKinds,
    filter::ActiveSet,
    index::{IndexId, IndexStore},
    near::NearStore,
    overall::{Gauge, OverallStore},
    parameters::Parameters,
    policy::PolicyPlan,
    schedule::CompiledSchedule,
    state::CensusStore,
    system::{ConfigId, Moment},
    table::{
        ColumnId, Extents, LatticeShape, Measure, Mirror, Storage, Table, TableInput,
        TableInputLaunch, TableLayout, TableName, TableSchema,
    },
};
use anyhow::{Result, anyhow};
use bad_econ_compute::{
    Device,
    gpu::tensor,
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Echoing, Survey, SurveyKind},
};
use burn_wgpu::CubeTensor;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, MutexGuard},
};

pub type ConfigArgument = Box<dyn Fn() -> BoundArgument + Send + Sync>;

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
        let mirror: Mirror = mirror.into();
        device.write(&store.buffer, &mirror.words);
        store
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

    pub fn column(&self, column: ColumnId) -> CubeTensor {
        let span = self.layout.span(column);
        tensor::word_slice(
            &self.buffer,
            self.base + span.start as usize * self.stride,
            span.row_words() as usize * self.stride,
        )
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
            derived: Derived::default(),
            ..self.clone()
        }
    }

    pub fn duplicate(&self, device: &Device) -> Self {
        let buffer = device.empty(self.words());
        tensor::copy_contiguous(device, self.owned(), &buffer);
        Self {
            buffer,
            derived: Derived::default(),
            ..self.clone()
        }
    }

    pub fn words(&self) -> usize {
        (self.layout.row_words() * self.stride).max(1)
    }

    pub fn mirror(&self) -> Mirror {
        Mirror::empty(self.layout.clone(), self.stride, self.rows)
    }

    pub fn download(&self, device: &Device) -> Result<Mirror> {
        Ok(Mirror {
            words: device.read(&self.buffer)?,
            ..self.mirror()
        })
    }

    pub fn upload(&mut self, device: &Device, mirror: &Mirror) {
        self.derived.clear();
        self.buffer = device.tensor(&mirror.words);
        self.stride = mirror.stride;
        self.rows = mirror.rows;
    }
}

pub struct World {
    pub device: Device,
    pub moment: Moment,
    pub extents: Extents,
    pub tables: BTreeMap<&'static str, Arc<TableStore>>,
    pub policies: Arc<PolicyPlan>,
    pub fault_kinds: FaultKinds,
    pub faults: CubeTensor,
    pub report: DayReport,
    pub(super) opened: Arc<BTreeSet<ColumnId>>,
    pub(super) adopted: Vec<&'static str>,
    pub(super) plans: Arc<LaunchPlans>,
    pub(super) configs: BTreeMap<ConfigId, ConfigArgument>,
    pub(super) schedule: Option<CompiledSchedule>,
    pub(super) lifecycle: Vec<LifecycleStage>,
    pub(super) audited: BTreeMap<&'static str, CubeTensor>,
    pub(super) changed: BTreeSet<ColumnId>,
    pub(super) retired: BTreeMap<&'static str, Arc<TableStore>>,
    pub(super) identities: BTreeMap<&'static str, u64>,
    pub(super) audited_identities: BTreeMap<&'static str, u64>,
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

pub struct HostedShape {
    pub extents: Extents,
    pub policies: Arc<PolicyPlan>,
    pub fault_kinds: FaultKinds,
    opened: Arc<BTreeSet<ColumnId>>,
    plans: Arc<LaunchPlans>,
}

impl HostedShape {
    pub fn new<'a>(
        extents: Extents,
        policies: PolicyPlan,
        fault_kinds: FaultKinds,
        layouts: impl IntoIterator<Item = &'a TableLayout>,
    ) -> Self {
        Self {
            extents,
            policies: Arc::new(policies),
            fault_kinds,
            opened: Arc::new(
                layouts
                    .into_iter()
                    .flat_map(|layout| layout.spans())
                    .map(|span| span.column)
                    .collect(),
            ),
            plans: Arc::default(),
        }
    }
}

pub struct Hosting<'a> {
    pub device: Device,
    pub moment: Moment,
    pub shape: &'a HostedShape,
    pub tables: Vec<TableStore>,
    pub faults: CubeTensor,
}

impl World {
    pub fn hosted(hosting: Hosting<'_>) -> Self {
        let shape = hosting.shape;
        Self {
            device: hosting.device,
            moment: hosting.moment,
            extents: shape.extents.clone(),
            tables: hosting
                .tables
                .into_iter()
                .map(|table| (table.schema.name, Arc::new(table)))
                .collect(),
            policies: shape.policies.clone(),
            fault_kinds: shape.fault_kinds.clone(),
            faults: hosting.faults,
            report: DayReport::default(),
            opened: shape.opened.clone(),
            adopted: Vec::new(),
            plans: shape.plans.clone(),
            configs: BTreeMap::new(),
            schedule: None,
            lifecycle: Vec::new(),
            audited: BTreeMap::new(),
            changed: BTreeSet::new(),
            retired: BTreeMap::new(),
            identities: BTreeMap::new(),
            audited_identities: BTreeMap::new(),
        }
    }

    pub fn holding(device: &Device, tables: impl IntoIterator<Item = TableStore>) -> Self {
        let fault_kinds = FaultKinds::new([]);
        let faults = device.tensor(&vec![0; fault_kinds.words()]);
        let mut world = Self::hosted(Hosting {
            device: device.clone(),
            moment: Moment::default(),
            shape: &HostedShape::new(Extents::default(), PolicyPlan::default(), fault_kinds, []),
            tables: Vec::new(),
            faults,
        });
        world.adopt(tables);
        world
    }

    pub fn beside(&self, tables: impl IntoIterator<Item = TableStore>) -> Self {
        let shape = HostedShape {
            extents: self.extents.clone(),
            policies: self.policies.clone(),
            fault_kinds: self.fault_kinds.clone(),
            opened: self.opened.clone(),
            plans: self.plans.clone(),
        };
        let hosted = Self::hosted(Hosting {
            device: self.device.clone(),
            moment: self.moment,
            shape: &shape,
            tables: Vec::new(),
            faults: self.faults.clone(),
        });
        let mut world = Self {
            tables: self.tables.clone(),
            adopted: self.adopted.clone(),
            ..hosted
        };
        world.adopt(tables);
        world
    }

    pub fn table(&self, name: &str) -> &TableStore {
        self.tables
            .get(name)
            .unwrap_or_else(|| panic!("no module declares the table {name}"))
    }

    pub(super) fn survey(&self, survey: Survey) -> Arc<SurveyStore> {
        let table = self.table(survey.column.table);
        table
            .derived
            .survey(survey, || SurveyStore::take(&self.device, table, survey))
    }

    pub fn tune<P: Parameters>(&mut self, parameters: P) {
        self.configs.insert(
            ConfigId::of::<P>(),
            Box::new(move || ConfigId::argument::<P>(parameters.launch())),
        );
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
        let table = self
            .tables
            .get_mut(name)
            .unwrap_or_else(|| panic!("no module declares the table {name}"));
        Arc::make_mut(table).upload(&self.device, mirror);
        self.forget_derived();
    }

    pub(super) fn forget_derived(&self) {
        self.tables.values().for_each(|table| table.derived.clear());
    }

    pub fn adopt(&mut self, tables: impl IntoIterator<Item = TableStore>) {
        tables.into_iter().for_each(|table| {
            self.adopted.push(table.schema.name);
            self.tables.insert(table.schema.name, Arc::new(table));
        });
    }

    pub(crate) fn opens(&self, column: ColumnId) -> bool {
        self.opened.contains(&column) || self.adopted.contains(&column.table)
    }

    pub(crate) fn columns(&self) -> BTreeSet<ColumnId> {
        self.tables
            .values()
            .flat_map(|table| table.layout.spans())
            .map(|span| span.column)
            .collect()
    }

    pub(super) fn stored_with(&self, names: &[&'static str]) -> BTreeSet<ColumnId> {
        let owners = names
            .iter()
            .map(|name| self.table(name).storage.owner)
            .collect::<BTreeSet<_>>();
        self.tables
            .values()
            .filter(|table| owners.contains(table.storage.owner))
            .flat_map(|table| table.layout.spans())
            .map(|span| span.column)
            .collect()
    }

    pub fn wrote(&self, columns: &BTreeSet<ColumnId>) {
        self.tables
            .values()
            .for_each(|table| table.derived.wrote(columns));
    }

    pub fn check(&self) -> Result<()> {
        let raised = self.fault_kinds.raised(&self.device.read(&self.faults)?);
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
