use super::{Attribute, Tie};
use crate::{
    bundle,
    gift::AtomicWords,
    index::{Index, IndexStore, Partition},
    play::Play,
    system,
    table::{ColumnMarker, ColumnSpan, Key, KeyCount, LinksTo, Ref, Table, TableName, cell_word},
    world::{TableStore, World},
};
use bad_econ_compute::{
    Device,
    parallel::{
        ScanHierarchy,
        group::{Grouped, KeyGroups, key_bits},
        scan,
    },
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::marker::PhantomData;

pub struct Each<A>(PhantomData<A>);

impl<A: Attribute> Key for Each<A> {
    const COUNT: KeyCount = KeyCount::Fixed(A::ALL.len() as u32);
}

pub trait Member: Table {
    type Attribute: Attribute;
    type Traits: ColumnMarker<Table = Self, Value = u32>;
    type Group: ColumnMarker<Table = Self, Value: LinksTo<Target: TableName>>;

    fn values(attribute: Self::Attribute, world: &World) -> usize;
}

type GroupOf<M> = <<<M as Member>::Group as ColumnMarker>::Value as LinksTo>::Target;

const MOST_CROWDED: usize = 4;

pub(super) fn largest_group(groups: usize, members: usize) -> usize {
    members.div_ceil(groups.max(1)).saturating_mul(MOST_CROWDED)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fineness {
    Alone,
    Shared(GroupSize),
}

impl Fineness {
    pub fn reaching(groups: usize, members: usize) -> Self {
        match groups >= members {
            true => Self::Alone,
            false => Self::Shared(GroupSize {
                groups,
                largest: largest_group(groups, members),
            }),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupSize {
    pub(super) groups: usize,
    pub(super) largest: usize,
}

impl GroupSize {
    fn most_groups(self, members: usize, kinds: usize) -> usize {
        let needed = kinds.saturating_add(members.div_ceil(self.largest));
        members.min(self.groups.max(needed)).max(1)
    }

    fn room(self, members: usize) -> usize {
        self.groups.saturating_sub(members.div_ceil(self.largest))
    }
}

#[derive(Clone)]
pub enum Groups {
    Apart(TableStore),
    Together {
        members: TableStore,
        groups: TableStore,
    },
}

impl Groups {
    pub fn gather<M: Member>(
        world: &World,
        rows: usize,
        fineness: Fineness,
        describe: impl FnOnce(&Play<'_>),
    ) -> Self {
        match fineness {
            Fineness::Alone => Self::Apart(TableStore::numbered::<GroupOf<M>>(&world.device, rows)),
            Fineness::Shared(size) => {
                let members = TableStore::cleared::<M>(&world.device, rows);
                let stage = world.beside([members.clone()]);
                describe(&stage.play());
                Self::Together {
                    groups: form::<M>(&stage, size),
                    members,
                }
            }
        }
    }

    pub fn count(&self) -> usize {
        match self {
            Self::Apart(groups) | Self::Together { groups, .. } => groups.rows,
        }
    }

    pub fn members(&self) -> usize {
        match self {
            Self::Apart(members) | Self::Together { members, .. } => members.rows,
        }
    }

    pub fn tables(&self) -> Vec<TableStore> {
        match self {
            Self::Apart(groups) => vec![groups.clone()],
            Self::Together { members, groups } => vec![members.clone(), groups.clone()],
        }
    }
}

#[bundle]
pub struct GroupMembers<M: Member> {
    seats: ComptimeOption<Partition<M::Group>>,
}

#[cube]
impl<M: Member> GroupMembers<M> {
    pub fn first(&self, group: u32) -> u32 {
        #[comptime]
        match &self.seats {
            ComptimeOption::Some(seats) => seats.first(group),
            ComptimeOption::None => group,
        }
    }

    pub fn past(&self, group: u32) -> u32 {
        #[comptime]
        match &self.seats {
            ComptimeOption::Some(seats) => seats.past(group),
            ComptimeOption::None => group + 1,
        }
    }

    pub fn member(&self, seat: u32) -> Ref<M> {
        #[comptime]
        match &self.seats {
            ComptimeOption::Some(seats) => seats.listed(seat),
            ComptimeOption::None => Ref::<M>::new(seat),
        }
    }

    pub fn count(&self, group: u32) -> u32 {
        self.past(group) - self.first(group)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TraitSpan {
    key: u32,
    bits: u32,
    tie: Tie,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Likeness {
    spans: Vec<TraitSpan>,
    kinds: usize,
}

impl Likeness {
    fn of<M: Member>(world: &World) -> Self {
        let measured = M::Attribute::ALL
            .iter()
            .map(|&attribute| (attribute.tie(), M::values(attribute, world).max(1)))
            .collect::<Vec<_>>();
        Self {
            kinds: measured
                .iter()
                .filter(|(tie, _)| *tie == Tie::Strict)
                .fold(1usize, |kinds, (_, values)| kinds.saturating_mul(*values)),
            spans: measured
                .iter()
                .zip(0..)
                .map(|(&(tie, values), key)| TraitSpan {
                    key,
                    bits: key_bits(values - 1),
                    tie,
                })
                .inspect(|span| assert!(span.bits < u32::BITS, "a trait is one word"))
                .collect(),
        }
    }

    fn bits(spans: &[TraitSpan]) -> u32 {
        spans.iter().map(|span| span.bits).sum()
    }

    fn strict(&self) -> u32 {
        self.spans
            .iter()
            .filter(|span| span.tie == Tie::Strict)
            .map(|span| span.bits)
            .sum()
    }

    fn words(&self) -> Vec<Vec<TraitSpan>> {
        self.spans
            .iter()
            .rev()
            .fold(vec![Vec::new()], |mut words, &span| {
                match words.last_mut() {
                    Some(word) if Self::bits(word) + span.bits < u32::BITS => word.insert(0, span),
                    _ => words.push(vec![span]),
                }
                words
            })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GroupPass {
    Key,
    Compare,
    Choose,
    Mark,
    Seat,
}

#[derive(CubeType, CubeLaunch)]
struct GroupInput {
    table: Words,
    order: Words,
    places: Words,
    ranges: Words,
    counts: AtomicWords,
    base: u32,
    stride: u32,
    rows: u32,
    region: u32,
    room: u32,
    largest: u32,
    domain: u32,
    #[cube(comptime)]
    spans: Vec<TraitSpan>,
    #[cube(comptime)]
    strict: u32,
    #[cube(comptime)]
    traits: ColumnSpan,
    #[cube(comptime)]
    group: ColumnSpan,
    #[cube(comptime)]
    pass: GroupPass,
}

#[cube]
impl GroupInput {
    fn value(&self, row: u32, #[comptime] span: TraitSpan) -> u32 {
        let at = cell_word(
            comptime!(self.traits),
            self.base,
            self.stride,
            row,
            comptime!(span.key).runtime(),
        );
        min(
            self.table.get(at),
            comptime!(((1u64 << span.bits) - 1) as u32),
        )
    }

    fn link(&self, row: u32) -> u32 {
        cell_word(comptime!(self.group), self.base, self.stride, row, 0u32)
    }

    fn key(&mut self, row: u32) {
        let mut key = 0u32;
        for span in comptime!(self.spans.clone()) {
            key = (key << comptime!(span.bits)) | self.value(row, span);
        }
        let joins = self.table.get(self.link(row)) != 0;
        self.order.set(row, select(joins, key + 1, 0u32));
    }

    fn in_common(&self, row: u32, other: u32) -> u32 {
        let mut common = 0u32;
        let mut alike = true;
        for span in comptime!(self.spans.clone()) {
            let bits = comptime!(span.bits).runtime();
            let difference = self.value(row, span) ^ self.value(other, span);
            let leading = match comptime!(span.tie) {
                Tie::Fine => bits + difference.leading_zeros() - comptime!(u32::BITS),
                Tie::Strict | Tie::Loose => select(difference == 0, bits, 0u32),
            };
            common += select(alike, leading, 0u32);
            alike = alike && difference == 0;
        }
        common
    }

    fn compare(&mut self, position: u32) {
        let grouped = Grouped::new(self.rows, self.region);
        if position < grouped.count(&self.order) {
            let mut common = 0u32;
            if position > 0 {
                common = self.in_common(
                    grouped.item(&self.order, position),
                    grouped.item(&self.order, max(position, 1) - 1),
                );
            }
            self.places.set(position, common);
            if common < comptime!(Likeness::bits(&self.spans)) {
                self.counts[common as usize].fetch_add(1u32);
            }
        }
    }

    fn choose(&mut self) {
        let mut groups = 0u32;
        let mut shared = comptime!(self.strict).runtime();
        for bit in 0..comptime!(Likeness::bits(&self.spans)) {
            groups += self.counts[bit as usize].load();
            if groups <= self.room && bit >= comptime!(self.strict) {
                shared = bit + 1;
            }
        }
        self.counts[comptime!(Likeness::bits(&self.spans)) as usize].store(shared);
    }

    fn mark(&mut self, position: u32) {
        let grouped = Grouped::new(self.rows, self.region);
        let mut leads = false;
        if position < grouped.count(&self.order) {
            let shared = self.counts[comptime!(Likeness::bits(&self.spans)) as usize].load();
            leads = position.is_multiple_of(self.largest) || self.places.get(position) < shared;
        }
        self.places.set(position, u32::cast_from(leads));
    }

    fn seat(&mut self, position: u32) {
        let grouped = Grouped::new(self.rows, self.region);
        let count = grouped.count(&self.order);
        if position < count {
            let group = self.places.get(position);
            let link = self.link(grouped.item(&self.order, position));
            self.table.set(link, group);
            if position == 0 || self.places.get(max(position, 1) - 1) != group {
                self.ranges.set(group - 1, position);
            }
            if position + 1 == count || self.places.get(min(position + 1, count - 1)) != group {
                self.ranges.set(self.domain + group - 1, position + 1);
            }
        }
    }
}

#[system(threads)]
fn form_groups(input: Config<GroupInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    match comptime!(input.pass) {
        GroupPass::Choose => {
            if item == 0 {
                input.choose();
            }
        }
        GroupPass::Key => {
            if item < input.rows {
                input.key(item);
            }
        }
        GroupPass::Compare => {
            if item < input.rows {
                input.compare(item);
            }
        }
        GroupPass::Mark => {
            if item < input.rows {
                input.mark(item);
            }
        }
        GroupPass::Seat => {
            if item < input.rows {
                input.seat(item);
            }
        }
    }
}

pub(super) fn form<M: Member>(world: &World, size: GroupSize) -> TableStore {
    let device = &world.device;
    let members = world.table(M::NAME);
    let likeness = Likeness::of::<M>(world);
    let groups =
        TableStore::numbered::<GroupOf<M>>(device, size.most_groups(members.rows, likeness.kinds));
    let index = seated::<M>(device, members, &likeness, size, groups.rows);
    members
        .derived
        .index(Partition::<M::Group>::id(), groups.rows, || index);
    groups
}

fn seated<M: Member>(
    device: &Device,
    members: &TableStore,
    likeness: &Likeness,
    size: GroupSize,
    domain: usize,
) -> IndexStore {
    let rows = members.rows.max(1);
    let sorting = KeyGroups::new(device, rows);
    let places = device.empty(
        ScanHierarchy::new(0, rows, device.workgroup(), 1)
            .end
            .max(rows),
    );
    let ranges = device.empty(2 * domain);
    let counts = device.empty(Likeness::bits(&likeness.spans) as usize + 1);
    device.clear(&ranges);
    device.clear(&counts);
    let launch = |pass, spans: &[TraitSpan], region| {
        let items = match pass {
            GroupPass::Choose => 1,
            _ => rows,
        };
        dispatch(
            device,
            form_groups,
            Tiling::items(items),
            GroupInputLaunch {
                table: members.buffer.buffer_arg(),
                order: sorting.buffer.buffer_arg(),
                places: places.buffer_arg(),
                ranges: ranges.buffer_arg(),
                counts: counts.buffer_arg(),
                base: members.base as u32,
                stride: members.stride as u32,
                rows: members.rows as u32,
                region,
                room: size.room(rows) as u32,
                largest: size.largest as u32,
                domain: domain as u32,
                spans: spans.to_vec(),
                strict: likeness.strict(),
                traits: members.layout.span(M::Traits::ID),
                group: members.layout.span(M::Group::ID),
                pass,
            },
        );
    };
    let words = likeness.words();
    let widths = words
        .iter()
        .map(|word| Likeness::bits(word))
        .collect::<Vec<_>>();
    let sorted = sorting.sort_words(device, &widths, |word| {
        launch(GroupPass::Key, &words[word], 0)
    });
    launch(GroupPass::Compare, &likeness.spans, sorted.region);
    launch(GroupPass::Choose, &likeness.spans, sorted.region);
    launch(GroupPass::Mark, &likeness.spans, sorted.region);
    scan(device, &places, 0, rows);
    launch(GroupPass::Seat, &likeness.spans, sorted.region);
    IndexStore {
        order: sorting.buffer,
        ranges,
        place: sorted.into(),
        domain,
    }
}
