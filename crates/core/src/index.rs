use crate::{
    kernel::BoundArgument,
    system::{SystemParam, Unit},
    table::{Column, ColumnId, ColumnMarker, ColumnSpan, Domain, Ref},
    world::{TableStore, World},
};
use bad_econ_compute::{
    Device,
    parallel::group::{Grouped, GroupedOrder, KeyGroups},
    storage::tiles::Words,
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::marker::PhantomData;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IndexId {
    pub column: ColumnId,
    pub domain: Domain,
}

pub trait Index: 'static {
    fn id() -> IndexId;
}

impl IndexId {
    fn label(&self) -> String {
        format!(
            "{}::{} {:?}",
            self.column.table, self.column.name, self.domain
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RangePass {
    Keys,
    Ranges,
}

#[derive(CubeType, CubeLaunch)]
struct RangeInput {
    table: Words,
    order: Words,
    keys: Words,
    ranges: Words,
    rows: u32,
    stride: u32,
    items: u32,
    region: u32,
    domain: u32,
    #[cube(comptime)]
    span: ColumnSpan,
    #[cube(comptime)]
    coding: Domain,
    #[cube(comptime)]
    pass: RangePass,
}

#[cube]
impl RangeInput {
    fn stored(&self, row: u32) -> u32 {
        let value = self
            .table
            .get(comptime!(self.span.start) * self.stride + row * comptime!(self.span.words));
        match comptime!(self.coding) {
            Domain::Links(_) => value,
            Domain::Rows(_) | Domain::Codes(_) | Domain::Unbounded => min(value, u32::MAX - 1) + 1,
        }
    }

    fn fill_key(&mut self, row: u32) {
        let stored = self.stored(row);
        self.keys.set(row, select(row < self.rows, stored, 0u32));
    }

    fn fill_ranges(&mut self, position: u32) {
        let grouped = Grouped::new(self.items, self.region);
        if position < grouped.count(&self.order) {
            let key = grouped.key(&self.order, position);
            if grouped.first(&self.order, position) {
                self.ranges.set(key, position);
            }
            if grouped.last(&self.order, position) {
                self.ranges.set(self.domain + key, position + 1);
            }
        }
    }
}

struct BuildRanges;

#[cube]
impl Kernel for BuildRanges {
    type Input = RangeInput;

    fn execute(mut input: RangeInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let item = Members::of(space, &unit).item;
                if item < input.items {
                    match comptime!(input.pass) {
                        RangePass::Keys => input.fill_key(item),
                        RangePass::Ranges => input.fill_ranges(item),
                    }
                }
            }
        }
    }
}

pub struct IndexStore {
    order: CubeTensor,
    ranges: CubeTensor,
    sorted: GroupedOrder,
    domain: usize,
}

impl IndexStore {
    pub fn build(device: &Device, table: &TableStore, id: IndexId, world: &World) -> Self {
        let domain = match id.domain {
            Domain::Rows(target) | Domain::Links(target) => world.table(target).rows.max(1),
            Domain::Codes(codes) => codes as usize,
            Domain::Unbounded => 1,
        };
        let bits = match id.domain {
            Domain::Unbounded => u32::BITS,
            Domain::Rows(_) | Domain::Links(_) | Domain::Codes(_) => {
                usize::BITS - domain.leading_zeros()
            }
        };
        let items = table.rows.max(1);
        let groups = KeyGroups::new(device, items);
        let ranges = device.empty(2 * domain);
        device.clear(&ranges);
        let launch = |pass, sorted: GroupedOrder| {
            BuildRanges::launch_tiled(
                device,
                Tiling::whole(ITEMS, items, device.workgroup()),
                |_| RangeInputLaunch {
                    table: table.owned().buffer_arg(),
                    order: groups.buffer.buffer_arg(),
                    keys: groups.keys.buffer_arg(),
                    ranges: ranges.buffer_arg(),
                    rows: table.rows as u32,
                    stride: table.stride as u32,
                    items: items as u32,
                    region: sorted.region,
                    domain: domain as u32,
                    span: table.layout.span(id.column),
                    coding: id.domain,
                    pass,
                },
            );
        };
        launch(
            RangePass::Keys,
            GroupedOrder {
                items: items as u32,
                region: 0,
            },
        );
        let sorted = groups.sort(device, bits);
        match id.domain {
            Domain::Unbounded => {}
            Domain::Rows(_) | Domain::Links(_) | Domain::Codes(_) => {
                launch(RangePass::Ranges, sorted)
            }
        }
        Self {
            order: groups.buffer,
            ranges,
            sorted,
            domain,
        }
    }

    pub fn argument(&self, id: IndexId) -> BoundArgument {
        BoundArgument::new::<IndexInput>(
            &id.label(),
            IndexInputLaunch {
                order: self.order.buffer_arg(),
                ranges: self.ranges.buffer_arg(),
                items: self.sorted.items,
                region: self.sorted.region,
                domain: self.domain as u32,
            },
        )
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct IndexInput {
    order: Words,
    ranges: Words,
    items: u32,
    region: u32,
    domain: u32,
}

#[derive(CubeType)]
pub struct Partition<C: 'static> {
    input: IndexInput,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: ColumnMarker> Partition<C> {
    pub fn over(input: &IndexInput) -> Partition<C> {
        Partition::<C> {
            input: input.clone(),
            column: comptime!(PhantomData),
        }
    }

    pub fn count(&self, key: u32) -> u32 {
        self.input.ranges.get(self.input.domain + key) - self.input.ranges.get(key)
    }

    pub fn nth(&self, key: u32, at: u32) -> Ref<C::Table> {
        let grouped = Grouped::new(self.input.items, self.input.region);
        Ref::<C::Table>::new(grouped.item(&self.input.order, self.input.ranges.get(key) + at))
    }
}

#[derive(CubeType)]
pub struct SortedBy<C: 'static> {
    input: IndexInput,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: ColumnMarker> SortedBy<C> {
    pub fn over(input: &IndexInput) -> SortedBy<C> {
        SortedBy::<C> {
            input: input.clone(),
            column: comptime!(PhantomData),
        }
    }

    pub fn count(&self) -> u32 {
        Grouped::new(self.input.items, self.input.region).count(&self.input.order)
    }

    pub fn nth(&self, at: u32) -> Ref<C::Table> {
        let grouped = Grouped::new(self.input.items, self.input.region);
        Ref::<C::Table>::new(grouped.item(&self.input.order, at))
    }
}

impl<C: ColumnMarker> Index for Partition<C> {
    fn id() -> IndexId {
        IndexId {
            column: C::ID,
            domain: C::Value::domain(),
        }
    }
}

impl<C: ColumnMarker> Index for SortedBy<C> {
    fn id() -> IndexId {
        IndexId {
            column: C::ID,
            domain: Domain::Unbounded,
        }
    }
}

impl<C: ColumnMarker> SystemParam for Partition<C> {
    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let input = unit.arguments().read::<IndexInput>(&Self::id().label());
        Partition::<C>::__expand_over(unit.scope(), &input)
    }
}

impl<C: ColumnMarker> SystemParam for SortedBy<C> {
    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let input = unit.arguments().read::<IndexInput>(&Self::id().label());
        SortedBy::<C>::__expand_over(unit.scope(), &input)
    }
}
