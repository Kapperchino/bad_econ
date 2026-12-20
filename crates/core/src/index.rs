use crate::{
    rekey::{KeyMoves, KeyedRows, KeyedRowsLaunch, Rekey},
    system,
    system::{StandIn, StandIns, SystemParam, Unit},
    table::{Column, ColumnMarker, Domain, LinksTo, Ref, Unique},
    world::{TableStore, World},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        group::{Grouped, GroupedOrder, KeyGroups, key_bits},
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::marker::PhantomData;

pub use bad_econ_compute::system::IndexId;

pub trait Index: 'static {
    fn id() -> IndexId;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RangePass {
    Keys,
    Ranges,
}

#[derive(CubeType, CubeLaunch)]
struct RangeInput {
    table: KeyedRows,
    order: Words,
    keys: Words,
    ranges: Words,
    items: u32,
    region: u32,
    domain: u32,
    #[cube(comptime)]
    pass: RangePass,
}

#[cube]
impl RangeInput {
    fn fill_key(&mut self, row: u32) {
        self.keys.set(row, self.table.stored(row));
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

#[system(threads)]
fn build_ranges(input: Config<RangeInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    if item < input.items {
        match comptime!(input.pass) {
            RangePass::Keys => input.fill_key(item),
            RangePass::Ranges => input.fill_ranges(item),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OrderPlace {
    pub first: u32,
    pub total: u32,
}

impl From<GroupedOrder> for OrderPlace {
    fn from(sorted: GroupedOrder) -> Self {
        Self {
            first: sorted.start() as u32,
            total: sorted.total() as u32,
        }
    }
}

pub struct IndexStore {
    pub(crate) keys: CubeTensor,
    pub(crate) order: CubeTensor,
    pub(crate) ranges: CubeTensor,
    pub(crate) place: OrderPlace,
    pub(crate) domain: usize,
}

impl IndexStore {
    pub fn domain(id: IndexId, world: &World) -> usize {
        match id.domain {
            Domain::Rows(target) | Domain::Links(target) => world.table(target).rows.max(1),
            Domain::Codes(codes) => codes as usize,
            Domain::Unbounded => 1,
        }
    }

    pub fn spans(&self, domain: usize) -> bool {
        self.domain == domain
    }

    pub fn build(device: &Device, table: &TableStore, id: IndexId, world: &World) -> Self {
        let domain = Self::domain(id, world);
        let bits = match id.domain {
            Domain::Unbounded => u32::BITS,
            Domain::Rows(_) | Domain::Links(_) | Domain::Codes(_) => key_bits(domain),
        };
        let items = table.rows.max(1);
        let groups = KeyGroups::new(device, items);
        let ranges = device.empty(2 * domain);
        device.clear(&ranges);
        let launch = |pass, region| {
            dispatch(device, build_ranges, Tiling::items(items), {
                RangeInputLaunch {
                    table: KeyedRowsLaunch::of(table, id),
                    order: groups.buffer.buffer_arg(),
                    keys: groups.keys.buffer_arg(),
                    ranges: ranges.buffer_arg(),
                    items: items as u32,
                    region,
                    domain: domain as u32,
                    pass,
                }
            });
        };
        launch(RangePass::Keys, 0);
        let sorted = groups.sort(device, bits);
        match id.domain {
            Domain::Unbounded => {}
            Domain::Rows(_) | Domain::Links(_) | Domain::Codes(_) => {
                launch(RangePass::Ranges, sorted.region)
            }
        }
        Self {
            keys: groups.keys,
            order: groups.buffer,
            ranges,
            place: sorted.into(),
            domain,
        }
    }

    pub fn rekeyed(
        &self,
        device: &Device,
        table: &TableStore,
        id: IndexId,
        moves: &KeyMoves,
    ) -> Self {
        Rekey {
            held: self,
            table,
            id,
            moves,
        }
        .run(device)
    }

    pub fn read(&self, device: &Device) -> Result<Vec<Vec<u32>>> {
        let order = device.read(&self.order)?;
        let ranges = device.read(&self.ranges)?;
        let first = self.place.first as usize;
        Ok((0..self.domain)
            .map(|key| {
                let [start, end] = [key, self.domain + key].map(|at| first + ranges[at] as usize);
                order[start..end].to_vec()
            })
            .collect())
    }

    pub fn argument(&self, id: IndexId) -> BoundArgument {
        BoundArgument::new::<IndexInput>(
            &id.label(),
            IndexInputLaunch {
                order: self.order.buffer_arg(),
                ranges: self.ranges.buffer_arg(),
                first: self.place.first,
                total: self.place.total,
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
    first: u32,
    total: u32,
    domain: u32,
}

#[cube]
impl IndexInput {
    fn count(&self) -> u32 {
        self.order.get(self.total)
    }

    fn row(&self, at: u32) -> u32 {
        self.order.get(self.first + at)
    }
}

impl IndexInput {
    fn stand_ins(id: IndexId) -> StandIns {
        StandIns::Known(vec![StandIn::new::<Self>(
            &id.label(),
            IndexInputCompilationArg {
                order: Words::standing(),
                ranges: Words::standing(),
                first: Default::default(),
                total: Default::default(),
                domain: Default::default(),
            },
        )])
    }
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
        self.listed(self.first(key) + at)
    }

    pub fn first(&self, key: u32) -> u32 {
        self.input.ranges.get(key)
    }

    pub fn past(&self, key: u32) -> u32 {
        self.input.ranges.get(self.input.domain + key)
    }

    pub fn before(&self, key: u32, row: Ref<C::Table>) -> u32 {
        let probe = RowBefore {
            input: self.input.clone(),
            row: row.row(),
        };
        partition_point::<RowBefore>(&probe, self.first(key), self.past(key)) - self.first(key)
    }

    pub fn listed(&self, at: u32) -> Ref<C::Table> {
        Ref::<C::Table>::new(self.input.row(at))
    }

    pub fn total(&self) -> u32 {
        self.input.count()
    }
}

#[derive(CubeType)]
struct RowBefore {
    input: IndexInput,
    row: u32,
}

#[cube]
impl SortedProbe for RowBefore {
    fn precedes(&self, index: u32) -> bool {
        self.input.row(index) < self.row
    }
}

#[cube]
impl<C: ColumnMarker> Partition<C>
where
    C::Value: LinksTo,
{
    pub fn own(&self, owner: Unique<<C::Value as LinksTo>::Target>, at: u32) -> Unique<C::Table> {
        Unique::<C::Table>::assume(self.nth(owner.row(), at))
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
        self.input.count()
    }

    pub fn nth(&self, at: u32) -> Ref<C::Table> {
        Ref::<C::Table>::new(self.input.row(at))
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
    fn indexes() -> Vec<IndexId> {
        vec![Self::id()]
    }

    fn stand_ins() -> StandIns {
        IndexInput::stand_ins(Self::id())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let input = unit.arguments.read::<IndexInput>(&Self::id().label());
        Partition::<C>::__expand_over(unit.scope, &input)
    }
}

impl<C: ColumnMarker> SystemParam for SortedBy<C> {
    fn indexes() -> Vec<IndexId> {
        vec![Self::id()]
    }

    fn stand_ins() -> StandIns {
        IndexInput::stand_ins(Self::id())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let input = unit.arguments.read::<IndexInput>(&Self::id().label());
        SortedBy::<C>::__expand_over(unit.scope, &input)
    }
}
