mod ranked;
use crate::{
    rekey::{KeyedRows, KeyedRowsLaunch},
    system,
    system::{StandIn, StandIns, SystemParam, Unit},
    table::{Column, ColumnMarker, Domain, LinksTo, Ref, Unique},
    world::{TableStore, World},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        group::{Grouped, GroupedOrder, KeyGroups, SortRoute, key_bits},
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
pub use ranked::{Highest, Lowest, Nonzero, RankedColumns, Unfiltered};
use std::marker::PhantomData;

pub use bad_econ_compute::system::IndexId;
use bad_econ_compute::system::{NumericKey, TieKey};

pub trait Index: 'static {
    fn id() -> IndexId;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RangePass {
    Keys,
    Half { shift: u32, mask: u32 },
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
            RangePass::Half { shift, mask } => {
                let key = input.table.half(item, comptime!(shift), comptime!(mask));
                input.keys.set(item, key);
            }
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

struct Digit {
    column: crate::table::ColumnId,
    pass: RangePass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retained {
    None,
    Ranked(usize),
    Required(usize),
}

impl Retained {
    pub(crate) fn rows(self) -> Option<usize> {
        match self {
            Self::None => None,
            Self::Ranked(n) | Self::Required(n) => Some(n),
        }
    }
}

pub struct IndexStore {
    pub(crate) order: CubeTensor,
    pub(crate) ranges: CubeTensor,
    pub(crate) place: OrderPlace,
    pub(crate) domain: usize,
    pub(crate) retained: Retained,
}

impl IndexStore {
    pub fn domain(id: IndexId, world: &World) -> usize {
        match id.domain {
            Domain::Rows(target) | Domain::Links(target) => world.table(target).rows.max(1),
            Domain::Codes(codes) => codes as usize,
            Domain::Unbounded | Domain::Ordered { .. } | Domain::Ranked { .. } => 1,
        }
    }

    pub fn build(device: &Device, table: &TableStore, id: IndexId, world: &World) -> Self {
        Self::refresh(device, table, id, world, None)
    }

    pub(crate) fn refresh(
        device: &Device,
        table: &TableStore,
        id: IndexId,
        world: &World,
        prior: Option<Self>,
    ) -> Self {
        match id.domain {
            Domain::Ranked { order, limit, gate } => ranked::Selection {
                column: id.column,
                order,
                limit,
                gate,
            }
            .build(device, table, prior),
            _ => Self::sort(device, table, id, world, prior),
        }
    }

    fn sort(
        device: &Device,
        table: &TableStore,
        id: IndexId,
        world: &World,
        prior: Option<Self>,
    ) -> Self {
        let domain = Self::domain(id, world);
        let bits = match id.domain {
            Domain::Ranked { .. } => unreachable!(),
            Domain::Unbounded | Domain::Ordered { .. } => u32::BITS,
            Domain::Rows(_) | Domain::Links(_) | Domain::Codes(_) => key_bits(domain),
        };
        let items = table.rows.max(1);
        let groups = KeyGroups::new(device, items);
        let ranges = device.empty(2 * domain);
        device.clear(&ranges);
        let launch = |column, pass, region| {
            dispatch(device, build_ranges, Tiling::items(items), {
                RangeInputLaunch {
                    table: KeyedRowsLaunch::of(table, IndexId { column, ..id }),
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
        let retained = match id.domain {
            Domain::Rows(_) | Domain::Codes(_)
                if groups.route(bits) == SortRoute::Groups
                    && items.div_ceil(device.workgroup() as usize) <= u16::MAX as usize =>
            {
                Retained::Required(items)
            }
            _ => Retained::None,
        };
        let sorted = match id.domain {
            Domain::Ranked { .. } => unreachable!(),
            Domain::Unbounded | Domain::Ordered { .. } => {
                let (key, tie) = match id.domain {
                    Domain::Ordered { key, tie } => (key, tie),
                    _ => (NumericKey::Unsigned, None),
                };
                let primary = TieKey {
                    column: id.column,
                    kind: key,
                };
                let keys = tie.into_iter().chain([primary]);
                let digits = keys
                    .flat_map(|key| {
                        let words = table.layout.span(key.column).words;
                        let mask = match key.kind {
                            NumericKey::Signed => 1u32 << 31,
                            NumericKey::Unsigned | NumericKey::Wide => 0,
                        };
                        (0..words * 2).map(move |half| Digit {
                            column: key.column,
                            pass: RangePass::Half {
                                shift: half * 16,
                                mask,
                            },
                        })
                    })
                    .collect::<Vec<_>>();
                groups.sort_words(device, &vec![16; digits.len()], |word| {
                    let digit = &digits[word];
                    launch(digit.column, digit.pass, 0);
                })
            }
            Domain::Rows(_) | Domain::Links(_) | Domain::Codes(_) => {
                launch(id.column, RangePass::Keys, 0);
                let sorted = match prior {
                    Some(old)
                        if old.retained == Retained::Required(items)
                            && old.retained == retained
                            && old.domain == domain =>
                    {
                        let choices = groups.repair_required(device, bits, &old.order);
                        use crate::world::incremental::{Action, Subject, Work, record};
                        record(
                            world,
                            Subject::Index(id),
                            Action::Reorder,
                            || "changed keys".into(),
                            items,
                            Work::Order(&choices),
                        );
                        groups.order(bits)
                    }
                    _ => groups.sort(device, bits),
                };
                launch(id.column, RangePass::Ranges, sorted.region);
                sorted
            }
        };
        Self {
            order: groups.buffer,
            retained,
            ranges,
            place: sorted.into(),
            domain,
        }
    }

    pub fn read(&self, device: &Device) -> Result<Vec<Vec<u32>>> {
        let order = device.read(&self.order)?;
        let ranges = match self.retained {
            Retained::Ranked(_) => vec![0, order[self.place.total as usize]],
            _ => device.read(&self.ranges)?,
        };
        let first = self.place.first as usize;
        Ok((0..self.domain)
            .map(|key| {
                let [start, end] = [key, self.domain + key].map(|at| first + ranges[at] as usize);
                order[start..end].to_vec()
            })
            .collect())
    }

    pub fn argument(&self, id: IndexId) -> BoundArgument {
        BoundArgument::new::<IndexInput>(&id.label(), self.input())
    }

    pub(crate) fn input(&self) -> IndexInputLaunch {
        IndexInputLaunch {
            order: self.order.buffer_arg(),
            ranges: self.ranges.buffer_arg(),
            first: self.place.first,
            total: self.place.total,
            domain: self.domain as u32,
        }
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
    pub(crate) fn count(&self) -> u32 {
        self.order.get(self.total)
    }

    pub(crate) fn row(&self, at: u32) -> u32 {
        self.order.get(self.first + at)
    }

    pub(crate) fn first(&self, key: u32) -> u32 {
        self.ranges.get(key)
    }

    pub(crate) fn past(&self, key: u32) -> u32 {
        self.ranges.get(self.domain + key)
    }

    pub(crate) fn held(&self, key: u32) -> u32 {
        self.past(key) - self.first(key)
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
    input: ComptimeOption<IndexInput>,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: ColumnMarker> Partition<C> {
    pub fn over(input: &IndexInput) -> Partition<C> {
        Partition::<C> {
            input: ComptimeOption::Some(input.clone()),
            column: comptime!(PhantomData),
        }
    }

    pub fn count(&self, key: u32) -> u32 {
        self.input.clone().unwrap().held(key)
    }

    pub fn nth(&self, key: u32, at: u32) -> Ref<C::Table> {
        self.listed(self.first(key) + at)
    }

    pub fn first(&self, key: u32) -> u32 {
        self.input.clone().unwrap().first(key)
    }

    pub fn past(&self, key: u32) -> u32 {
        self.input.clone().unwrap().past(key)
    }

    pub fn before(&self, key: u32, row: Ref<C::Table>) -> u32 {
        let probe = RowBefore {
            input: self.input.clone().unwrap(),
            row: row.row(),
        };
        partition_point::<RowBefore>(&probe, self.first(key), self.past(key)) - self.first(key)
    }

    pub fn listed(&self, at: u32) -> Ref<C::Table> {
        Ref::<C::Table>::new(self.input.clone().unwrap().row(at))
    }

    pub fn total(&self) -> u32 {
        self.input.clone().unwrap().count()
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

pub trait Sortable: Column {
    const KEY: NumericKey;
}

impl Sortable for u32 {
    const KEY: NumericKey = NumericKey::Unsigned;
}

impl Sortable for i32 {
    const KEY: NumericKey = NumericKey::Signed;
}

impl Sortable for u64 {
    const KEY: NumericKey = NumericKey::Wide;
}

pub trait SortColumns: 'static {
    type Table: crate::table::TableName;
    fn order() -> IndexId;
}

impl<C: ColumnMarker<Value: Sortable>> SortColumns for C {
    type Table = C::Table;
    fn order() -> IndexId {
        let domain = match C::Value::KEY {
            NumericKey::Unsigned => Domain::Unbounded,
            key => Domain::Ordered { key, tie: None },
        };
        IndexId {
            column: C::ID,
            domain,
        }
    }
}

pub struct Then<A, B>(PhantomData<(A, B)>);

impl<A, B> SortColumns for Then<A, B>
where
    A: ColumnMarker<Value: Sortable>,
    B: ColumnMarker<Value: Sortable, Table = A::Table>,
{
    type Table = A::Table;

    fn order() -> IndexId {
        IndexId {
            column: A::ID,
            domain: Domain::Ordered {
                key: A::Value::KEY,
                tie: Some(TieKey {
                    column: B::ID,
                    kind: B::Value::KEY,
                }),
            },
        }
    }
}

#[derive(CubeType)]
pub struct SortedBy<C: 'static> {
    input: IndexInput,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: SortColumns> SortedBy<C> {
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

    pub fn position(&self, at: u32) -> u32 {
        self.input.row(at)
    }
}

#[cube]
impl<C: RankedColumns> SortedBy<C> {
    pub fn winner(&self) -> crate::model::query::Match {
        crate::model::query::Match {
            index: self.input.row(0u32),
            key: self.input.row(comptime!(C::LIMIT)),
        }
    }

    pub fn prefix(&self, #[comptime] count: usize) -> crate::model::query::Matches {
        crate::model::query::Matches::from_index(
            &self.input,
            comptime!(C::LIMIT),
            comptime!(C::prefix_size(count)),
            comptime!(C::ORDER),
        )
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

impl<C: SortColumns> Index for SortedBy<C> {
    fn id() -> IndexId {
        C::order()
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
        PartitionExpand {
            input: match unit.arguments.find::<IndexInput>(&Self::id().label()) {
                Some(input) => ComptimeOptionExpand::Some(input.clone()),
                None => ComptimeOptionExpand::None,
            },
            column: PhantomData,
        }
    }
}

impl<C: SortColumns> SystemParam for SortedBy<C> {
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
