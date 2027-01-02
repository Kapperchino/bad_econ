use super::incremental::{Action, Subject, Work, record};
use super::{
    DayReport, Growth, Readings, Recorder, Rewound, Shortfall, Store, Tables, Version,
    archive::{Archive, Boundary},
    growth::Capacities,
    launch::LaunchPlans,
    lifecycle::LifecycleStage,
    partition::SeatUse,
    reading::{Request, assembled},
    strips::{Strip, Window},
};
use crate::{
    fault::{FaultKinds, column_mark},
    filter::ActiveSet,
    index::{Index, IndexId, IndexStore, Retained},
    model::Entity,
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
        ColumnId, ColumnSpan, Extents, LatticeShape, Measure, Mirror, PartSchema, Storage, Table,
        TableInput, TableInputLaunch, TableLayout, TableName, TableSchema, Width,
    },
};
use anyhow::{Result, anyhow};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::kernel::prelude::LaunchArg;
use bad_econ_compute::{
    Device,
    gpu::{
        device::{Piece, WordRange},
        tensor,
    },
    parallel::columns::Places,
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Echoing, Journal, Survey, SurveyKind},
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
};

type Provider = dyn Fn() -> BoundArgument + Send + Sync;

pub(super) enum Source {
    Fixed(Box<Provider>),
    Dynamic(Box<Provider>),
}

pub(super) type Supply = Arc<Source>;

impl Source {
    pub fn fixed<P: Parameters>(value: P) -> Supply {
        Arc::new(Self::Fixed(Box::new(move || {
            ConfigId::argument::<P>(value.launch())
        })))
    }

    pub fn dynamic<P: LaunchArg>(get: impl Fn() -> P::RuntimeArg + Send + Sync + 'static) -> Supply
    where
        P::RuntimeArg: 'static,
    {
        Arc::new(Self::Dynamic(Box::new(move || {
            ConfigId::argument::<P>(get())
        })))
    }

    pub fn argument(&self) -> BoundArgument {
        match self {
            Self::Fixed(get) | Self::Dynamic(get) => get(),
        }
    }
}
pub(super) type Supplies = Arc<BTreeMap<ConfigId, Supply>>;

#[derive(Clone)]
pub struct TableStore {
    pub schema: Arc<TableSchema>,
    pub layout: TableLayout,
    pub buffer: GpuBuffer,
    pub storage: Storage,
    pub base: usize,
    pub stride: usize,
    pub rows: usize,
    pub origin: usize,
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
        Self::over(T::schema(), extents)
    }

    pub fn over(schema: TableSchema, extents: &Extents) -> Self {
        Self {
            layout: schema.layout(extents),
            schema: Arc::new(schema),
        }
    }
}

impl TableStore {
    pub fn within(
        shape: &TableShape,
        buffer: GpuBuffer,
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
            origin: 0,
            lattice: None,
            derived: Derived::default(),
        }
    }

    pub fn from_row(self, origin: usize) -> Self {
        Self { origin, ..self }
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

    pub fn laid_over<T: Table>(buffer: &GpuBuffer, rows: usize) -> Self {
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
        Self::written::<T, M>(device, records.len(), |mirror| {
            records
                .enumerate()
                .for_each(|(row, record)| fill(mirror, row, record));
        })
    }

    pub fn written<T: Table, M: From<Mirror> + Into<Mirror>>(
        device: &Device,
        rows: usize,
        write: impl FnOnce(&mut M),
    ) -> Self {
        let TableShape { schema, layout } = TableShape::of::<T>(&Extents::default());
        let mut mirror = M::from(Mirror::empty(layout.clone(), schema.capacity(rows), rows));
        write(&mut mirror);
        let mirror = mirror.into();
        let layout = schema.holding_whole(&layout, &mirror.outgrown(&layout));
        let store = Self::allocated(device, schema, layout, rows);
        store.write(device, &mirror);
        store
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

    pub(super) fn write(&self, device: &Device, mirror: &Mirror) {
        let region = self.region();
        let words = mirror.packed(&self.layout);
        assert!(
            words.len() == region.len(),
            "{} has no room for the rows written to it",
            self.schema.name
        );
        assert!(
            mirror.outgrown(&self.layout).is_empty(),
            "{} has no room for the values written to it",
            self.schema.name
        );
        if !region.is_empty() {
            let cells = tensor::word_slice(&self.buffer, region.start, region.len());
            device.write(&cells, &words);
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
        let storage = Storage { owner: schema.name };
        Self {
            stride,
            ..Self::within(&TableShape { schema, layout }, buffer, storage, 0, rows)
        }
    }

    pub(super) fn words_argument(&self) -> BoundArgument {
        BoundArgument::new::<Words>(self.storage.owner, self.buffer.buffer_arg())
    }

    pub(super) fn argument(
        &self,
        layout: TableLayout,
        parts: Arc<[PartSchema]>,
        marks: TableLayout,
        marking: crate::table::Marking,
        mark_base: u32,
    ) -> BoundArgument {
        BoundArgument::new::<TableInput>(
            self.schema.name,
            TableInputLaunch {
                marks,
                marking,
                mark_base,
                storage: self.storage,
                base: self.base as u32,
                stride: self.stride as u32,
                rows: self.rows as u32,
                width: self.lattice.map_or(self.rows, LatticeShape::width).max(1) as u32,
                origin: self.origin as u32,
                layout,
                parts,
            },
        )
    }

    pub(super) fn coincides(&self, other: &Self) -> bool {
        let columnless = self.layout.row_words() == 0 && self.storage.owner == self.schema.name;
        let placed = (self.base, self.stride, self.rows, self.origin)
            == (other.base, other.stride, other.rows, other.origin);
        columnless || placed && tensor::same_buffer(&self.buffer, &other.buffer)
    }

    pub fn region(&self) -> Range<usize> {
        self.base..self.base + self.layout.row_words() * self.stride
    }

    pub fn strip(&self, column: ColumnId, key: u32) -> Range<usize> {
        let span = self.layout.span(column);
        let cells = span.strip(self.stride, self.rows, key);
        self.base + cells.start..self.base + cells.end
    }

    pub(super) fn cells(&self, span: &ColumnSpan) -> Range<usize> {
        let start = self.base + span.start as usize * self.stride;
        start..start + span.row_words() as usize * self.stride
    }

    pub(super) fn cells_of(
        &self,
        kept: impl Fn(ColumnId) -> bool,
    ) -> impl Iterator<Item = Range<usize>> {
        let spans = self.layout.spans().iter();
        spans
            .filter(move |span| kept(span.column))
            .map(|span| self.cells(span))
    }

    pub(super) fn columns(&self) -> impl Iterator<Item = ColumnId> {
        self.layout.spans().iter().map(|span| span.column)
    }

    fn widened(&self) -> impl Iterator<Item = ColumnId> {
        let columns = self.schema.columns.iter();
        columns
            .filter(|column| column.width == Width::Narrow && self.layout.lists(column.id))
            .filter(|column| self.layout.span(column.id).width == Width::Whole)
            .map(|column| column.id)
    }

    pub(super) fn fresh(&self) -> Self {
        Self {
            derived: Derived::default(),
            ..self.clone()
        }
    }

    pub fn column(&self, column: ColumnId) -> GpuBuffer {
        let cells = self.cells(&self.layout.span(column));
        tensor::word_slice(&self.buffer, cells.start, cells.len())
    }

    pub fn owned(&self) -> &GpuBuffer {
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

    pub(crate) fn reallocated(&self, device: &Device, rows: usize) -> Self {
        Self::allocated(device, self.schema.clone(), self.layout.clone(), rows)
            .from_row(self.origin)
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
        Ok(Mirror::unpacked(
            &self.layout,
            self.stride,
            self.rows,
            device.read_range(&self.buffer, region.start, region.len())?,
        ))
    }

    pub(super) fn pour<'a>(
        &self,
        device: &Device,
        strip: impl Fn(&ColumnSpan, u32) -> Cow<'a, [u32]>,
    ) {
        Window::over(self).into_iter().for_each(|window| {
            let mut words = vec![0; window.words.len()];
            window.strips.into_iter().for_each(|place| {
                let values = strip(&place.span, place.key);
                words[place.words].copy_from_slice(&place.span.packed(&values));
            });
            device.write_range(&self.buffer, window.words.start, words);
        });
    }
}

pub struct World {
    pub device: Device,
    pub moment: Moment,
    pub extents: Extents,
    pub tables: Tables,
    pub policies: Arc<PolicyPlan>,
    pub fault_kinds: FaultKinds,
    pub faults: GpuBuffer,
    pub report: DayReport,
    pub(super) unopened: Arc<BTreeSet<ColumnId>>,
    pub(super) plans: Arc<LaunchPlans>,
    pub(super) supplies: Supplies,
    pub(super) schedule: Option<CompiledSchedule>,
    pub(super) lifecycle: Vec<LifecycleStage>,
    pub(super) archive: Archive,
    pub(super) identities: BTreeMap<&'static str, u64>,
    pub(super) called: BTreeMap<&'static str, usize>,
    pub(super) seat_use: BTreeMap<&'static str, SeatUse>,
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
                    Some(Measure::Amount | Measure::Count) | None => Gauge::Whole,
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
pub(super) struct DerivedStores {
    revisions: BTreeMap<ColumnId, Arc<()>>,
    journals: BTreeMap<bad_econ_compute::system::Journal, Arc<crate::filter::Log>>,
    summed: super::summary::CachedSums,
    indexes: BTreeMap<IndexId, Arc<IndexStore>>,
    stale: BTreeMap<IndexId, Arc<IndexStore>>,
    surveys: BTreeMap<Survey, Arc<SurveyStore>>,
    active: BTreeMap<&'static str, Arc<ActiveSet>>,
    scratch: BTreeMap<Scratch, GpuBuffer>,
    pasts: BTreeMap<Vec<ColumnId>, PastBuffers>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scratch {
    Gift(ColumnId),
    Temporary(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Echo {
    Untried,
    Fresh,
    Spoiled,
}

struct PastBuffers {
    front: GpuBuffer,
    back: GpuBuffer,
    echo: Echo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PastSource {
    Table,
    Echo,
}

pub(super) struct OpenPast {
    pub past: GpuBuffer,
    pub next: Option<GpuBuffer>,
    pub source: PastSource,
}

#[derive(Clone, Default)]
pub struct Derived {
    stores: Arc<Mutex<DerivedStores>>,
    used: Arc<AtomicBool>,
}

impl Derived {
    pub(crate) fn journal(
        &self,
        id: bad_econ_compute::system::Journal,
        world: &World,
    ) -> Arc<crate::filter::Log> {
        let rows = world.table(id.column.table).rows;
        self.known(
            |stores| &mut stores.journals,
            id,
            |log| log.rows == rows,
            || crate::filter::Log::new(world, rows),
        )
    }

    pub(super) fn listeners(
        &self,
        columns: &[ColumnId],
        rows: usize,
    ) -> Vec<(Journal, Arc<crate::filter::Log>)> {
        const MAX_LOGS: usize = 2;
        self.stores()
            .journals
            .iter()
            .filter(|(id, log)| columns.contains(&id.column) && log.rows == rows)
            .take(MAX_LOGS)
            .map(|(&id, log)| (id, log.clone()))
            .collect()
    }

    pub(super) fn retained(&self, id: Journal, log: &Arc<crate::filter::Log>) -> bool {
        self.stores()
            .journals
            .get(&id)
            .is_some_and(|current| Arc::ptr_eq(current, log))
    }

    pub(super) fn forget_log(&self, id: Journal, log: &Arc<crate::filter::Log>) {
        let mut stores = self.stores();
        if stores
            .journals
            .get(&id)
            .is_some_and(|current| Arc::ptr_eq(current, log))
        {
            stores.journals.remove(&id);
        }
    }

    pub(super) fn written_log(
        &self,
        id: bad_econ_compute::system::Journal,
        log: Arc<crate::filter::Log>,
    ) {
        self.keeping().journals.insert(id, log);
    }

    pub(super) fn revision(&self, column: ColumnId) -> Arc<()> {
        self.keeping().revisions.entry(column).or_default().clone()
    }

    pub(super) fn take_summary(
        &self,
        plan: &'static super::SummaryPlan,
        output: &TableStore,
    ) -> BTreeSet<ColumnId> {
        self.keeping()
            .summed
            .take(plan, Arc::downgrade(&output.derived.stores))
    }

    pub(super) fn store_summary(&self, plan: &'static super::SummaryPlan, output: &TableStore) {
        self.keeping().summed =
            super::summary::CachedSums::new(plan, Arc::downgrade(&output.derived.stores));
    }

    fn stores(&self) -> MutexGuard<'_, DerivedStores> {
        self.stores.lock().expect("derived stores")
    }

    fn keeping(&self) -> MutexGuard<'_, DerivedStores> {
        let stores = self.stores();
        self.used.store(true, Ordering::Release);
        stores
    }

    pub fn clear(&self) {
        let mut stores = self.stores();
        *stores = DerivedStores::default();
        self.used.store(false, Ordering::Release);
    }

    fn known<K: Ord, V>(
        &self,
        kept: impl Fn(&mut DerivedStores) -> &mut BTreeMap<K, Arc<V>>,
        key: K,
        fits: impl Fn(&V) -> bool,
        build: impl FnOnce() -> V,
    ) -> Arc<V> {
        let known = kept(&mut self.stores()).get(&key).cloned();
        known.filter(|known| fits(known)).unwrap_or_else(|| {
            let built = Arc::new(build());
            kept(&mut self.keeping()).insert(key, built.clone());
            built
        })
    }

    pub(crate) fn index(
        &self,
        id: IndexId,
        domain: usize,
        rows: usize,
        build: impl FnOnce(Option<IndexStore>) -> IndexStore,
    ) -> Arc<IndexStore> {
        let fits = |index: &IndexStore| {
            index.domain == domain && index.retained.rows().is_none_or(|n| n == rows)
        };
        self.known(
            |stores| &mut stores.indexes,
            id,
            fits,
            || {
                let previous = self.stores().stale.remove(&id).and_then(Arc::into_inner);
                build(previous)
            },
        )
    }

    pub(crate) fn rekey(
        &self,
        from: &Self,
        rekey: impl Fn(IndexId, &Arc<IndexStore>) -> Arc<IndexStore>,
    ) {
        let held = from.stores().indexes.clone();
        self.keeping().indexes = held
            .iter()
            .filter(|(_, index)| !matches!(index.retained, Retained::Ranked(_)))
            .map(|(&id, index)| (id, rekey(id, index)))
            .collect();
    }

    fn survey(&self, survey: Survey, take: impl FnOnce() -> SurveyStore) -> Arc<SurveyStore> {
        self.known(|stores| &mut stores.surveys, survey, |_| true, take)
    }

    pub(super) fn active(
        &self,
        name: &'static str,
        build: impl FnOnce() -> ActiveSet,
    ) -> Arc<ActiveSet> {
        self.known(|stores| &mut stores.active, name, |_| true, build)
    }

    pub(crate) fn scratch(&self, device: &Device, held: Scratch, words: usize) -> GpuBuffer {
        let mut stores = self.stores();
        let known = stores.scratch.remove(&held).filter(|buffer| match held {
            Scratch::Gift(_) => buffer.meta.num_elements() == words,
            Scratch::Temporary(_) => {
                (words..=words.saturating_mul(2)).contains(&buffer.meta.num_elements())
            }
        });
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
        let mut stores = self.keeping();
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
        let (source, opened) = match held.echo {
            Echo::Fresh => (
                PastSource::Echo,
                PastBuffers {
                    front: held.back,
                    back: held.front,
                    echo: Echo::Untried,
                },
            ),
            Echo::Untried | Echo::Spoiled => (PastSource::Table, held),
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
        if self.used.load(Ordering::Acquire) {
            let mut stores = self.stores();
            stores.summed.wrote(columns);
            stores
                .journals
                .retain(|id, _| !columns.contains(&id.column));
            stores
                .revisions
                .retain(|column, _| !columns.contains(column));
            stores
                .pasts
                .iter_mut()
                .filter(|(kept, past)| {
                    past.echo == Echo::Fresh && kept.iter().any(|column| columns.contains(column))
                })
                .for_each(|(_, past)| past.echo = Echo::Spoiled);
            let DerivedStores { indexes, stale, .. } = &mut *stores;
            indexes.retain(|id, index| {
                let changed = id.columns().any(|column| columns.contains(&column));
                if changed && index.retained != Retained::None {
                    stale.insert(*id, index.clone());
                }
                !changed
            });
            stores
                .surveys
                .retain(|survey, _| !columns.contains(&survey.column));
            stores
                .active
                .retain(|_, active| active.reads.iter().all(|column| !columns.contains(column)));
        }
    }
}

pub struct Hosting {
    pub device: Device,
    pub moment: Moment,
    pub extents: Extents,
    pub fault_kinds: FaultKinds,
    pub faults: GpuBuffer,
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
            supplies: Arc::default(),
            schedule: None,
            lifecycle: Vec::new(),
            archive: Archive::default(),
            identities: BTreeMap::new(),
            called: BTreeMap::new(),
            seat_use: BTreeMap::new(),
        }
    }

    pub fn holding(device: &Device, tables: impl IntoIterator<Item = TableStore>) -> Self {
        let fault_kinds = FaultKinds::new([]);
        let faults = fault_kinds.control(device);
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
            tables: self.tables.clone(),
            policies: self.policies.clone(),
            unopened: self.unopened.clone(),
            plans: self.plans.clone(),
            supplies: self.supplies.clone(),
            ..Self::hosted(Hosting {
                device: self.device.clone(),
                moment: self.moment,
                extents: self.extents.clone(),
                fault_kinds: self.fault_kinds.clone(),
                faults: self.faults.clone(),
            })
        };
        world.adopt(tables);
        world
    }

    pub fn isolated(&self, tables: impl IntoIterator<Item = TableStore>) -> Self {
        let mut world = self.beside(tables);
        world.faults = self.fault_kinds.control(&self.device);
        world
    }

    pub fn steps(&self) -> super::Steps {
        super::Steps {
            meter: self.device.meter.clone(),
        }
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
        let mut action = Action::Hit;
        let index = table
            .derived
            .index(id, IndexStore::domain(id, self), table.rows, |prior| {
                action = match &prior {
                    Some(old) if old.retained == Retained::Ranked(table.rows) => Action::Repair,
                    Some(old)
                        if old.retained == Retained::Required(table.rows)
                            && old.domain == IndexStore::domain(id, self) =>
                    {
                        Action::Reorder
                    }
                    _ => Action::Rebuild,
                };
                IndexStore::refresh(&self.device, table, id, self, prior)
            });
        if !matches!(action, Action::Reorder) {
            record(
                self,
                Subject::Index(id),
                action,
                || {
                    match action {
                        Action::Hit => "unchanged index",
                        Action::Repair => "rank inputs changed",
                        _ => "missing or invalidated index",
                    }
                    .into()
                },
                table.rows,
                match action {
                    Action::Hit => Work::None,
                    _ => Work::All,
                },
            );
        }
        index
    }

    pub fn grouped<I: Index>(&self) -> Result<Vec<Vec<u32>>> {
        self.index(I::id()).read(&self.device)
    }

    pub(super) fn survey(&self, survey: Survey) -> Arc<SurveyStore> {
        self.table(survey.column.table).derived.survey(survey, || {
            SurveyStore::take(&self.device, self.home(survey.column), survey)
        })
    }

    pub fn supply<P: LaunchArg>(
        &mut self,
        source: impl Fn() -> P::RuntimeArg + Send + Sync + 'static,
    ) -> &mut Self
    where
        P::RuntimeArg: 'static,
    {
        self.source(ConfigId::of::<P>(), Source::dynamic::<P>(source))
    }

    fn source(&mut self, config: ConfigId, supply: Supply) -> &mut Self {
        Arc::make_mut(&mut self.supplies).insert(config, supply);
        self
    }

    pub fn tune<P: Parameters>(&mut self, parameters: P) {
        self.source(ConfigId::of::<P>(), Source::fixed(parameters));
    }

    pub fn schedule(&self) -> Option<&CompiledSchedule> {
        self.schedule.as_ref()
    }

    pub fn download<T: Table, M: From<Mirror>>(&self) -> Result<M> {
        self.mirrored(<T as TableName>::NAME).map(M::from)
    }

    pub(super) fn mirrored(&self, name: &str) -> Result<Mirror> {
        let table = self.table(name);
        match table.schema.parts.is_empty() {
            true => table.download(&self.device),
            false => {
                let columns = self.tables.columns(name).into_iter().collect::<Vec<_>>();
                Ok(self.read_columns(Version::Live, &columns)?.mirror(name))
            }
        }
    }

    pub fn entities<E: Entity>(&self) -> Result<Vec<E>> {
        let rows = self.read::<E>()?;
        Ok((0..self.rows::<E>())
            .map(|index| E::load(&rows, index))
            .collect())
    }

    pub fn read<T: Table>(&self) -> Result<T::Mirror> {
        self.read_at::<T>(Version::Live)
    }

    pub fn read_at<T: Table>(&self, version: Version) -> Result<T::Mirror> {
        self.located(version, T::NAME)?;
        let columns = self.tables_at(version).columns(T::NAME);
        let columns = columns.into_iter().collect::<Vec<_>>();
        Ok(self.read_columns(version, &columns)?.table::<T>())
    }

    fn tables_at(&self, version: Version) -> &Tables {
        match version {
            Version::Live => &self.tables,
            Version::Audited => self.archive.tables().unwrap_or(&self.tables),
        }
    }

    pub fn logical<T: TableName>(&self) -> TableLayout {
        self.tables.logical(self.table(T::NAME))
    }

    pub fn located(&self, version: Version, name: &str) -> Result<&TableStore> {
        match version {
            Version::Live => Ok(self.table(name)),
            Version::Audited => self.archive.table(name),
        }
    }

    fn piece(&self, version: Version, table: &TableStore, words: Range<usize>) -> Option<Piece> {
        match version {
            Version::Live => (!words.is_empty()).then(|| Piece::of(&table.buffer, words)),
            Version::Audited => self.archive.piece(&self.device, table, words),
        }
    }

    pub fn read_columns(&self, version: Version, columns: &[ColumnId]) -> Result<Readings> {
        let names = columns.iter().map(|column| column.table);
        let tables = names
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|name| self.located(version, name))
            .collect::<Result<Vec<_>>>()?;
        let held = self.tables_at(version);
        let partitions = tables
            .iter()
            .flat_map(|table| held.partitions(table.schema.name))
            .filter(|partition| {
                let mut columns = columns.iter();
                columns.any(|&column| partition.cells.layout.lists(column))
            })
            .collect::<Vec<_>>();
        let seats = partitions.iter().map(|partition| partition.part.seat());
        let seats = seats.collect::<Vec<_>>();
        let parts = partitions.iter();
        let requests = tables
            .iter()
            .map(|&table| (table, columns))
            .chain(parts.clone().map(|partition| (&partition.cells, columns)))
            .chain(parts.map(|partition| (&partition.seats, seats.as_slice())))
            .map(|(table, columns)| {
                Request::new(table, columns, |run| self.piece(version, table, run))
            })
            .collect::<Vec<_>>();
        let readings = Readings::read(&self.device, &requests)?;
        Ok(partitions.iter().fold(readings, |readings, partition| {
            readings.joined(partition, |name| {
                held.get(name).map(|table| held.logical(table))
            })
        }))
    }

    pub fn read_store<T: TableName>(&self, version: Version) -> Result<Vec<u32>> {
        self.read_store_after::<T>(version, 0)
    }

    pub fn read_store_after<T: TableName>(
        &self,
        version: Version,
        start: usize,
    ) -> Result<Vec<u32>> {
        let table = self.located(version, T::NAME)?;
        let words = match version {
            Version::Live => self.store(table.storage.owner).words(),
            Version::Audited => self.archive.store(T::NAME)?.words(),
        };
        self.read_words(version, table, start..words)
    }

    fn read_words(
        &self,
        version: Version,
        table: &TableStore,
        words: Range<usize>,
    ) -> Result<Vec<u32>> {
        let piece = self.piece(version, table, words);
        Ok(assembled(self.device.read_pieces(&piece)?))
    }

    pub fn each_strip<T: TableName>(
        &self,
        version: Version,
        mut visit: impl FnMut(Strip<'_>),
    ) -> Result<()> {
        self.each_held(version, self.located(version, T::NAME)?, &mut visit)?;
        let mut partitions = self.tables_at(version).partitions(T::NAME);
        partitions.try_for_each(|partition| {
            let (cells, seating) = (&partition.cells, partition.seating);
            let seats = partition.seats.base..partition.seats.base + seating.first;
            let seated = seating.seated(&self.read_words(version, &partition.seats, seats)?);
            self.each_held(version, cells, |strip| {
                let width = strip.span.words as usize;
                let mut words = vec![0; seating.rows * width];
                seating.spread(&seated, width, strip.words, &mut words);
                visit(Strip {
                    words: &words,
                    ..strip
                });
            })
        })
    }

    fn each_held(
        &self,
        version: Version,
        table: &TableStore,
        mut visit: impl FnMut(Strip<'_>),
    ) -> Result<()> {
        Window::over(table).into_iter().try_for_each(|window| {
            let words = self.read_words(version, table, window.words)?;
            window.strips.into_iter().for_each(|place| {
                visit(Strip {
                    span: place.span,
                    key: place.key,
                    words: &words[place.words],
                });
            });
            Ok(())
        })
    }

    pub fn recall<T: TableName>(&self) -> Result<Store> {
        self.archive.recall(&self.device, T::NAME)
    }

    pub fn rows<T: Table>(&self) -> usize {
        self.table(T::NAME).rows
    }

    pub fn fill<T: Table>(&mut self, fill: impl Fn(&mut T::Mirror, usize)) {
        let mut mirror = self.empty::<T, T::Mirror>();
        (0..self.rows::<T>()).for_each(|row| fill(&mut mirror, row));
        self.upload::<T>(&mirror.into());
    }

    pub fn empty<T: Table, M: From<Mirror>>(&self) -> M {
        let table = self.table(T::NAME);
        Mirror::empty(self.tables.logical(table), table.stride, table.rows).into()
    }

    pub fn upload<T: Table>(&mut self, mirror: &Mirror) {
        self.upload_named(T::NAME, mirror);
    }

    pub(super) fn upload_named(&mut self, name: &'static str, mirror: &Mirror) {
        let mirror = &self.identified(name, mirror);
        self.resize(&[Growth::named(name, mirror.rows).holding(mirror.stride)]);
        self.hold_whole(&mirror.outgrown(&self.table(name).layout));
        let table = self.table(name);
        table.write(&self.device, mirror);
        self.furnish(name, &|column, key| mirror.strip(column, key).into());
        self.forget_derived();
    }

    pub(super) fn forget_derived(&self) {
        self.tables.values().for_each(|table| table.derived.clear());
        if let Some(recorder) = Recorder::on(&self.device) {
            recorder.wrote(
                self,
                &self.tables.values().flat_map(TableStore::columns).collect(),
            );
        }
    }

    pub fn adopt(&mut self, tables: impl IntoIterator<Item = TableStore>) {
        tables.into_iter().for_each(|table| self.admit(table));
        self.divide();
    }

    fn admit(&mut self, table: TableStore) {
        let name = table.schema.name;
        if self.unopened.iter().any(|column| column.table == name) {
            Arc::make_mut(&mut self.unopened).retain(|column| column.table != name);
        }
        self.extents = self.extents.holding_whole(table.widened());
        self.tables.insert(table);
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

    pub(super) fn rewritten(&self, store: Store) -> Vec<TableStore> {
        let columns = store.tables().iter().flat_map(TableStore::columns);
        self.wrote(&columns.collect());
        store.into_tables()
    }

    pub(super) fn replace(&mut self, store: Store) {
        let tables = self.rewritten(store);
        self.adopt(tables);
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
        self.unseat(&held);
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

    pub fn save(&mut self) -> Result<()> {
        if self.kept().next().is_some() {
            self.called.clear();
            self.tidy()?;
            self.stamp_unidentified();
            self.keep_boundary()?;
        }
        Ok(())
    }

    fn keep_boundary(&mut self) -> Result<()> {
        let boundary = Boundary {
            tables: self.tables.clone(),
            policies: self.policies.clone(),
            identities: self.identities.clone(),
            moment: self.moment,
            supplies: self.supplies.clone(),
        };
        self.archive.save(&self.device, boundary)
    }

    pub fn hold_whole(&mut self, columns: &BTreeSet<ColumnId>) {
        let columns = self
            .tables
            .values()
            .fold(columns.clone(), |columns, table| {
                table.schema.together(&columns)
            });
        let narrow = self.tables.values().flat_map(|table| table.layout.narrow());
        let widened = narrow
            .map(|span| span.column)
            .filter(|column| columns.contains(column))
            .collect::<BTreeSet<_>>();
        let lagging = self
            .tables
            .values()
            .filter(|table| widened.iter().any(|&column| table.layout.lists(column)))
            .map(|table| table.storage.owner)
            .collect::<BTreeSet<_>>();
        lagging.into_iter().for_each(|owner| {
            let store = self.store(owner);
            self.replace(store.holding_whole(&self.device, &widened));
        });
        self.extents = self.extents.holding_whole(widened);
    }

    fn outgrown(&self) -> Result<BTreeSet<ColumnId>> {
        let word = self.fault_kinds.outgrown_word() as usize;
        let mark = self.device.read_range(&self.faults, word, 1)?[0];
        let narrow = self.tables.values().flat_map(|table| table.layout.narrow());
        Ok(narrow
            .map(|span| span.column)
            .filter(|&column| column_mark(column) == mark)
            .collect())
    }

    pub fn shortfall(&self) -> Result<Shortfall> {
        Ok(Shortfall {
            outgrown: self.outgrown()?,
            called: self.overrun()?,
        })
    }

    pub fn rewind(&mut self) -> Result<Rewound> {
        let shortfall = self.shortfall()?;
        self.rewind_past(shortfall)
    }

    pub fn rewind_past(&mut self, shortfall: Shortfall) -> Result<Rewound> {
        if let Some(boundary) = self.archive.rewind(&self.device) {
            self.tables = boundary.tables;
            self.policies = boundary.policies;
            self.identities = boundary.identities;
            self.moment = boundary.moment;
            self.supplies = boundary.supplies;
        }
        self.clear_faults();
        if let Some(recorder) = Recorder::on(&self.device) {
            recorder.rewound(self);
        }
        self.forget_derived();
        let Shortfall { called, outgrown } = self.restorable(shortfall);
        let rewound = match (called.is_empty(), outgrown.is_empty()) {
            (true, true) => Rewound::Alike,
            _ => Rewound::Roomier,
        };
        self.hold_whole(&self.extents.whole().union(&outgrown).copied().collect());
        self.widen(called)?;
        match self.archive.holds_a_day() {
            true => (),
            false => self.keep_boundary()?,
        }
        Ok(rewound)
    }

    fn restorable(&self, shortfall: Shortfall) -> Shortfall {
        let restorable = |name: &str| {
            let table = self.tables.get(name);
            table.is_some_and(|table| self.archive.holds(table))
        };
        Shortfall {
            called: shortfall
                .called
                .into_iter()
                .filter(|(part, _)| restorable(part))
                .collect(),
            outgrown: shortfall
                .outgrown
                .into_iter()
                .filter(|column| restorable(column.table))
                .collect(),
        }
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
        let growths = self.with_parts(&growths.into_iter().collect::<Vec<_>>());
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
        let growths = self.with_parts(growths);
        let capacities = Capacities::of(&growths, |name| self.table(name));
        let moving = capacities.moving(&self.tables).into_iter();
        let words = moving.map(|owner| {
            let words = capacities.words(&self.store(owner));
            words + self.archive.additional_words(owner, words)
        });
        (words.sum::<usize>() * size_of::<u32>()) as u64
    }

    pub fn overwrite<T: TableName>(&self, words: &[u32]) {
        self.overwrite_after::<T>(0, words);
    }

    pub fn overwrite_after<T: TableName>(&self, start: usize, words: &[u32]) {
        let buffer = &self.table(T::NAME).buffer;
        self.device.write_range(buffer, start, words.to_vec());
        self.wrote_store::<T>();
    }

    pub fn pour<'a, T: TableName>(&mut self, strip: impl Fn(ColumnId, u32) -> Cow<'a, [u32]>) {
        let strips = self.table(T::NAME).layout.strips();
        let outgrown = strips
            .filter(|(span, _)| span.width == Width::Narrow)
            .filter(|(span, key)| span.outgrown(&strip(span.column, *key)))
            .map(|(span, _)| span.column)
            .collect();
        self.hold_whole(&outgrown);
        self.table(T::NAME)
            .pour(&self.device, |span, key| strip(span.column, key));
        self.wrote_store::<T>();
        self.furnish(T::NAME, &strip);
    }

    pub fn clear<T: TableName>(&self) {
        let table = self.table(T::NAME);
        self.clear_rows(table, table.layout.spans().into(), 0..table.stride);
        self.vacate(T::NAME);
        self.wrote(&self.settled(T::NAME));
    }

    fn settled(&self, name: &str) -> BTreeSet<ColumnId> {
        let columns = self.tables.columns(name).into_iter();
        columns
            .flat_map(|column| self.settled_with(column))
            .collect()
    }

    fn wrote_store<T: TableName>(&self) {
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
            .flat_map(|table| self.settled(table.schema.name))
            .collect()
    }

    pub fn wrote(&self, columns: &BTreeSet<ColumnId>) {
        self.tables
            .values()
            .for_each(|table| table.derived.wrote(columns));
        if let Some(recorder) = Recorder::on(&self.device) {
            recorder.wrote(self, columns);
        }
    }

    pub(super) fn wrote_all(&self, name: &str) {
        self.wrote(&self.table(name).columns().collect());
    }

    pub fn clear_faults(&self) {
        for table in self.tables.values() {
            table.derived.stores().journals.clear();
        }
        self.device.clear(&self.faults);
    }

    pub fn clear_progress(&self) {
        self.device
            .clear_outside(&self.faults, self.fault_kinds.span());
    }

    pub fn check(&self) -> Result<()> {
        self.check_words(&self.device.read(&self.faults)?)
    }

    pub fn read_checked<'a, const N: usize>(
        &'a self,
        ranges: [WordRange<'a>; N],
    ) -> Result<[Vec<u32>; N]> {
        let control = WordRange::prefix(&self.faults, self.faults.meta.num_elements());
        let mut batch = self
            .device
            .read_batch(ranges.into_iter().chain([control]))?;
        let words = batch.pop().ok_or_else(|| anyhow!("missing fault report"))?;
        self.check_words(&words)?;
        batch
            .try_into()
            .map_err(|_| anyhow!("incomplete GPU readback"))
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
