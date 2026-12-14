use super::{DayReport, launch::LaunchPlans, lifecycle::LifecycleStage};
use crate::{
    fault::FaultKinds,
    index::{IndexId, IndexStore},
    policy::PolicyPlan,
    schedule::CompiledSchedule,
    system::{ConfigId, Moment},
    table::{ColumnId, Extents, Mirror, Storage, Table, TableLayout, TableName, TableSchema},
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
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub type ConfigArgument = Box<dyn Fn() -> BoundArgument + Send + Sync>;

pub struct TableStore {
    pub schema: Arc<TableSchema>,
    pub layout: TableLayout,
    pub buffer: CubeTensor,
    pub storage: Storage,
    pub base: usize,
    pub stride: usize,
    pub rows: usize,
}

impl TableStore {
    pub fn new(device: &Device, schema: Arc<TableSchema>, extents: &Extents, rows: usize) -> Self {
        let layout = schema.layout(extents);
        Self::allocated(device, schema, layout, rows)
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
        }
    }

    pub(crate) fn words_argument(&self) -> BoundArgument {
        BoundArgument::new::<Words>(self.storage.owner, self.buffer.buffer_arg())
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

    pub fn duplicate(&self, device: &Device) -> Self {
        let buffer = device.empty(self.words());
        tensor::copy_contiguous(device, self.owned(), &buffer);
        Self {
            schema: self.schema.clone(),
            layout: self.layout.clone(),
            buffer,
            storage: self.storage,
            base: 0,
            stride: self.stride,
            rows: self.rows,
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
    pub(crate) opened: Arc<BTreeSet<ColumnId>>,
    pub(super) plans: LaunchPlans,
    pub(super) configs: BTreeMap<ConfigId, ConfigArgument>,
    pub(super) schedule: Option<CompiledSchedule>,
    pub(super) lifecycle: Vec<LifecycleStage>,
    pub(super) audited: BTreeMap<&'static str, CubeTensor>,
    pub(super) changed: BTreeSet<ColumnId>,
    pub(super) retired: BTreeMap<&'static str, TableStore>,
    pub(super) indexes: RefCell<BTreeMap<IndexId, IndexStore>>,
}

pub struct HostedShape {
    pub extents: Extents,
    pub policies: Arc<PolicyPlan>,
    pub fault_kinds: FaultKinds,
    opened: Arc<BTreeSet<ColumnId>>,
    plans: LaunchPlans,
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
            plans: LaunchPlans::default(),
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
            plans: shape.plans.clone(),
            configs: BTreeMap::new(),
            schedule: None,
            lifecycle: Vec::new(),
            audited: BTreeMap::new(),
            changed: BTreeSet::new(),
            retired: BTreeMap::new(),
            indexes: RefCell::default(),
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
        self.tables
            .get_mut(name)
            .unwrap_or_else(|| panic!("no module declares the table {name}"))
            .upload(&self.device, mirror);
        self.stale_indexes();
    }

    pub(super) fn stale_indexes(&self) {
        self.indexes.borrow_mut().clear();
    }

    pub fn wrote(&self, columns: impl Fn(ColumnId) -> Wrote) {
        self.indexes
            .borrow_mut()
            .retain(|index, _| columns(index.column) == Wrote::Untouched);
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrote {
    Changed,
    Untouched,
}

impl Wrote {
    pub fn among(columns: &BTreeSet<ColumnId>, column: ColumnId) -> Self {
        match columns.contains(&column) {
            true => Self::Changed,
            false => Self::Untouched,
        }
    }
}
