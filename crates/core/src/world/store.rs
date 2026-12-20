use super::{DayReport, launch::LaunchPlans, lifecycle::LifecycleStage};
use crate::{
    fault::FaultKinds,
    filter::ActiveSet,
    index::{IndexId, IndexStore},
    policy::PolicyPlan,
    schedule::CompiledSchedule,
    system::{ConfigId, Moment},
    table::{
        ColumnId, Extents, Mirror, Storage, Table, TableInput, TableInputLaunch, TableLayout,
        TableName, TableSchema,
    },
};
use anyhow::{Result, anyhow};
use bad_econ_compute::{
    Device,
    gpu::tensor,
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument},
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
            derived: Derived::default(),
        }
    }

    pub fn new(device: &Device, schema: Arc<TableSchema>, extents: &Extents, rows: usize) -> Self {
        let layout = schema.layout(extents);
        Self::allocated(device, schema, layout, rows)
    }

    pub fn filled<T: Table, M: From<Mirror> + Into<Mirror>, R>(
        device: &Device,
        records: impl IntoIterator<Item = R, IntoIter: ExactSizeIterator>,
        fill: impl Fn(&mut M, usize, R),
    ) -> Self {
        let records = records.into_iter();
        let mut store = Self::new(
            device,
            Arc::new(T::schema()),
            &Extents::default(),
            records.len(),
        );
        let mut mirror = M::from(store.mirror());
        records
            .enumerate()
            .for_each(|(row, record)| fill(&mut mirror, row, record));
        store.upload(device, &mirror.into());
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
        device.clear(&buffer);
        Self {
            storage: Storage { owner: schema.name },
            schema,
            layout,
            buffer,
            base: 0,
            stride,
            rows,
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
                layout,
            },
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
        Self::allocated(device, self.schema.clone(), self.layout.clone(), rows)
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
    pub tables: BTreeMap<&'static str, TableStore>,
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
    pub(super) retired: BTreeMap<&'static str, TableStore>,
    pub(super) identities: BTreeMap<&'static str, u64>,
    pub(super) audited_identities: BTreeMap<&'static str, u64>,
}

#[derive(Default)]
struct DerivedStores {
    indexes: BTreeMap<IndexId, Arc<IndexStore>>,
    active: BTreeMap<&'static str, Arc<ActiveSet>>,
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

    fn wrote(&self, columns: &BTreeSet<ColumnId>) {
        let mut stores = self.stores();
        stores
            .indexes
            .retain(|index, _| !columns.contains(&index.column));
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
                .map(|table| (table.schema.name, table))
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

    pub fn table(&self, name: &str) -> &TableStore {
        self.tables
            .get(name)
            .unwrap_or_else(|| panic!("no module declares the table {name}"))
    }

    pub fn schedule(&self) -> Option<&CompiledSchedule> {
        self.schedule.as_ref()
    }

    pub fn download<T: Table, M: From<Mirror>>(&self) -> Result<M> {
        self.table(<T as TableName>::NAME)
            .download(&self.device)
            .map(M::from)
    }

    pub fn empty<T: Table, M: From<Mirror>>(&self) -> M {
        M::from(self.table(<T as TableName>::NAME).mirror())
    }

    pub fn upload<T: Table>(&mut self, mirror: &Mirror) {
        self.upload_named(T::NAME, mirror);
    }

    pub(super) fn upload_named(&mut self, name: &'static str, mirror: &Mirror) {
        let mirror = &self.identified(name, mirror);
        self.tables
            .get_mut(name)
            .unwrap_or_else(|| panic!("no module declares the table {name}"))
            .upload(&self.device, mirror);
        self.forget_derived();
    }

    pub(super) fn forget_derived(&self) {
        self.tables.values().for_each(|table| table.derived.clear());
    }

    pub fn adopt(&mut self, tables: impl IntoIterator<Item = TableStore>) {
        tables.into_iter().for_each(|table| {
            self.adopted.push(table.schema.name);
            self.tables.insert(table.schema.name, table);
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
