use super::admission::{Admission, PriceOrder};
use super::clearing::{Clearing, Fare, Side, Site, Sorted, Terms, Trade, gap, trade};
use super::order::{OrderKey, Ordering, reorder};
use super::rationing::{Rationing, Sharing};
use crate::{
    Ticks, record,
    stream::{Counts, FieldSpan, Record, StreamStore},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::random::mix,
    parallel::{
        group::Grouped,
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::{
        codes::max_word,
        layout::TICK_WORDS,
        tiles::Words,
        words::{equal, minus, zero},
    },
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[record]
pub struct Want {
    pub owner: u32,
    pub home: u32,
    pub node: u32,
    pub rank: u32,
    pub limit: u32,
    pub x: u32,
    pub y: u32,
    pub amount: Ticks,
}

#[record]
pub struct Supply {
    pub owner: u32,
    pub home: u32,
    pub node: u32,
    pub rank: u32,
    pub price: u32,
    pub x: u32,
    pub y: u32,
    pub amount: Ticks,
}

#[derive(Clone)]
pub enum Places {
    Spots { side: u32 },
    Areas { node_of: CubeTensor, nodes: usize },
    Nearest { side: u32, rounds: usize },
}

impl Places {
    fn rule(&self) -> PlaceRule {
        match self {
            Self::Spots { .. } | Self::Nearest { .. } => PlaceRule::Spots,
            Self::Areas { .. } => PlaceRule::Areas,
        }
    }

    fn bits(&self) -> u32 {
        match self {
            Self::Spots { side } | Self::Nearest { side, .. } => {
                let spots = u64::from(*side).pow(2);
                (u64::BITS - spots.leading_zeros()).min(u32::BITS)
            }
            Self::Areas { nodes, .. } => usize::BITS - nodes.leading_zeros(),
        }
    }

    fn side(&self) -> u32 {
        match self {
            Self::Spots { side } | Self::Nearest { side, .. } => *side,
            Self::Areas { .. } => 0,
        }
    }

    fn rounds(&self) -> usize {
        match self {
            Self::Spots { .. } | Self::Areas { .. } => 1,
            Self::Nearest { rounds, .. } => *rounds,
        }
    }
}

#[derive(Clone)]
pub struct Level {
    pub places: Places,
    pub shortest_trip: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PlaceRule {
    Spots,
    Areas,
}

pub struct Ladder<'a> {
    pub levels: &'a [Level],
    pub want_bits: u32,
    pub supply_bits: u32,
    pub wants: Sharing,
    pub supplies: Sharing,
    pub prices: PriceOrder,
    pub fare: Fare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Turn {
    pub level: usize,
    pub round: usize,
    pub class: usize,
}

pub struct Rung {
    pub turn: Turn,
    pub counts: Counts,
    pub trades: StreamStore,
}

pub struct Cleared {
    pub rungs: Vec<Rung>,
    pub wants_left: CubeTensor,
    pub supplies_left: Vec<CubeTensor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RowFields {
    owner: FieldSpan,
    home: FieldSpan,
    node: FieldSpan,
    rank: FieldSpan,
    x: FieldSpan,
    y: FieldSpan,
    amount: FieldSpan,
}

impl RowFields {
    fn wants() -> Self {
        Self {
            owner: FieldSpan::of::<want::owner>(),
            home: FieldSpan::of::<want::home>(),
            node: FieldSpan::of::<want::node>(),
            rank: FieldSpan::of::<want::rank>(),
            x: FieldSpan::of::<want::x>(),
            y: FieldSpan::of::<want::y>(),
            amount: FieldSpan::of::<want::amount>(),
        }
    }

    fn supplies() -> Self {
        Self {
            owner: FieldSpan::of::<supply::owner>(),
            home: FieldSpan::of::<supply::home>(),
            node: FieldSpan::of::<supply::node>(),
            rank: FieldSpan::of::<supply::rank>(),
            x: FieldSpan::of::<supply::x>(),
            y: FieldSpan::of::<supply::y>(),
            amount: FieldSpan::of::<supply::amount>(),
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct PlaceInput {
    records: Words,
    node_of: Words,
    counts: Words,
    count_word: u32,
    capacity: u32,
    side: u32,
    #[cube(comptime)]
    fields: RowFields,
    #[cube(comptime)]
    rule: PlaceRule,
}

#[cube]
impl PlaceInput {
    fn field(&self, row: u32, #[comptime] field: FieldSpan) -> u32 {
        self.records
            .get(comptime!(field.start) * self.capacity + row)
    }

    fn node(&self, row: u32) -> u32 {
        match comptime!(self.rule) {
            PlaceRule::Spots => {
                let x = self.field(row, comptime!(self.fields.x));
                let y = self.field(row, comptime!(self.fields.y));
                x * self.side + y
            }
            PlaceRule::Areas => {
                let home = self.field(row, comptime!(self.fields.home));
                self.node_of.get(home)
            }
        }
    }
}

struct PlaceRows;

#[cube]
impl Kernel for PlaceRows {
    type Input = PlaceInput;

    fn execute(mut input: PlaceInput, space: &Partitioning) {
        let count = input.counts.get(input.count_word);
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row < count {
                    let node = input.node(row);
                    input.records.set(
                        comptime!(input.fields.node.start) * input.capacity + row,
                        node,
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum StallPass {
    Open,
    Number,
}

#[derive(CubeType)]
struct StallProbe {
    stalls: Words,
    first_rows: u32,
    row: u32,
}

#[cube]
impl SortedProbe for StallProbe {
    fn precedes(&self, index: u32) -> bool {
        self.stalls.get(self.first_rows + index) <= self.row
    }
}

#[derive(CubeType, CubeLaunch)]
struct StallInput {
    supplies: Words,
    flags: Words,
    supply_counts: Words,
    supply_count: u32,
    stalls: Words,
    stall_counts: Words,
    stall_count: u32,
    capacity: u32,
    #[cube(comptime)]
    fields: RowFields,
    #[cube(comptime)]
    price: FieldSpan,
    #[cube(comptime)]
    pass: StallPass,
}

#[cube]
impl StallInput {
    fn supply(&self, row: u32, #[comptime] field: FieldSpan) -> u32 {
        self.supplies
            .get(comptime!(field.start) * self.capacity + row)
    }

    fn set_supply(&mut self, row: u32, #[comptime] field: FieldSpan, value: u32) {
        self.supplies
            .set(comptime!(field.start) * self.capacity + row, value);
    }

    fn open(&mut self, row: u32) {
        let previous = max(row, 1) - 1;
        let opens = row == 0
            || self.supply(previous, comptime!(self.fields.node))
                != self.supply(row, comptime!(self.fields.node))
            || self.supply(previous, self.price) != self.supply(row, self.price);
        self.flags.set(row, u32::cast_from(opens));
        self.set_supply(row, comptime!(self.fields.rank), row);
    }

    fn number(&mut self, row: u32) {
        let probe = StallProbe {
            stalls: self.stalls.clone(),
            first_rows: comptime!(self.fields.rank.start) * self.capacity,
            row,
        };
        let opened =
            partition_point::<StallProbe>(&probe, 0u32, self.stall_counts.get(self.stall_count));
        self.set_supply(row, comptime!(self.fields.node), opened - 1);
    }
}

struct SetStalls;

#[cube]
impl Kernel for SetStalls {
    type Input = StallInput;

    fn execute(mut input: StallInput, space: &Partitioning) {
        let count = input.supply_counts.get(input.supply_count);
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row < count {
                    match comptime!(input.pass) {
                        StallPass::Open => input.open(row),
                        StallPass::Number => input.number(row),
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ChoiceInput {
    wants: Words,
    want_counts: Words,
    want_count: u32,
    want_capacity: u32,
    stalls: Words,
    stall_counts: Words,
    stall_count: u32,
    stall_capacity: u32,
    round: u32,
    fare: Fare,
    #[cube(comptime)]
    buyer: RowFields,
    #[cube(comptime)]
    limit: FieldSpan,
    #[cube(comptime)]
    seller: RowFields,
    #[cube(comptime)]
    price: FieldSpan,
}

#[cube]
impl ChoiceInput {
    fn want(&self, row: u32, #[comptime] field: FieldSpan) -> u32 {
        self.wants
            .get(comptime!(field.start) * self.want_capacity + row)
    }

    fn stall(&self, row: u32, #[comptime] field: FieldSpan) -> u32 {
        self.stalls
            .get(comptime!(field.start) * self.stall_capacity + row)
    }

    fn nearest(&self, want: u32) -> u32 {
        let x = self.want(want, comptime!(self.buyer.x));
        let y = self.want(want, comptime!(self.buyer.y));
        let owner = self.want(want, comptime!(self.buyer.owner));
        let limit = self.want(want, self.limit);
        let mut chosen = max_word();
        let mut lowest_fare = max_word();
        let mut lowest_lot = max_word();
        for stall in 0..self.stall_counts.get(self.stall_count) {
            let distance = gap(x, self.stall(stall, comptime!(self.seller.x)))
                + gap(y, self.stall(stall, comptime!(self.seller.y)));
            let fare = self.fare.cost(distance);
            let lot = mix(owner ^ mix(stall ^ self.round));
            let affordable =
                distance <= self.fare.reach && self.stall(stall, self.price) + fare <= limit;
            let nearer = fare < lowest_fare || (fare == lowest_fare && lot < lowest_lot);
            if affordable && nearer {
                chosen = stall;
                lowest_fare = fare;
                lowest_lot = lot;
            }
        }
        chosen
    }
}

struct ChooseStalls;

#[cube]
impl Kernel for ChooseStalls {
    type Input = ChoiceInput;

    fn execute(mut input: ChoiceInput, space: &Partitioning) {
        let count = input.want_counts.get(input.want_count);
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row < count {
                    let node = input.nearest(row);
                    input.wants.set(
                        comptime!(input.buyer.node.start) * input.want_capacity + row,
                        node,
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ReturnPass {
    Opening,
    Leftover,
}

#[derive(CubeType, CubeLaunch)]
struct ReturnInput {
    records: Words,
    flags: Words,
    order: Words,
    offered: Words,
    left: Words,
    by_owner: Words,
    counts: Words,
    count_word: u32,
    capacity: u32,
    items: u32,
    region: u32,
    #[cube(comptime)]
    fields: RowFields,
    #[cube(comptime)]
    pass: ReturnPass,
}

struct ReturnRows;

#[cube]
impl Kernel for ReturnRows {
    type Input = ReturnInput;

    fn execute(mut input: ReturnInput, space: &Partitioning) {
        let count = input.counts.get(input.count_word);
        let words = comptime!(TICK_WORDS as u32);
        for group in space {
            for unit in &group {
                let position = Members::of(space, &unit).item;
                if position < count {
                    let mut row = position;
                    if comptime!(input.pass == ReturnPass::Leftover) {
                        row = Grouped::new(input.items, input.region).item(&input.order, position);
                    }
                    let amount =
                        comptime!(input.fields.amount.start) * input.capacity + row * words;
                    if comptime!(input.pass == ReturnPass::Leftover) {
                        let offered = input.offered.amount(
                            comptime!(input.fields.amount.start) * input.capacity
                                + position * words,
                        );
                        let traded = minus(offered, input.left.amount(position * words));
                        let remaining = minus(input.records.amount(amount), traded);
                        input.records.set_amount(amount, remaining);
                    }
                    let owner = input
                        .records
                        .get(comptime!(input.fields.owner.start) * input.capacity + row);
                    let left = input.records.amount(amount);
                    input.by_owner.set_amount(owner * words, left);
                    input.flags.set(row, u32::cast_from(!equal(left, zero())));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct OwnerInput {
    trades: Words,
    flags: Words,
    wants: Words,
    supplies: Words,
    capacity: u32,
    want_capacity: u32,
    supply_capacity: u32,
    #[cube(comptime)]
    claim: FieldSpan,
    #[cube(comptime)]
    offer: FieldSpan,
    #[cube(comptime)]
    buyer: FieldSpan,
    #[cube(comptime)]
    seller: FieldSpan,
}

struct NameOwners;

#[cube]
impl Kernel for NameOwners {
    type Input = OwnerInput;

    fn execute(mut input: OwnerInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row < input.capacity && input.flags.get(row) != 0 {
                    let claim = comptime!(input.claim.start) * input.capacity + row;
                    let offer = comptime!(input.offer.start) * input.capacity + row;
                    let buyer = input.wants.get(
                        comptime!(input.buyer.start) * input.want_capacity
                            + input.trades.get(claim),
                    );
                    let seller = input.supplies.get(
                        comptime!(input.seller.start) * input.supply_capacity
                            + input.trades.get(offer),
                    );
                    input.trades.set(claim, buyer);
                    input.trades.set(offer, seller);
                }
            }
        }
    }
}

const ROWS: usize = 0;
const GROUPED: usize = 1;
const SLOTS: usize = 2;

struct Queue<'a> {
    device: &'a Device,
    fields: RowFields,
    by_owner: CubeTensor,
    counts: Counts,
    rows: Option<StreamStore>,
}

struct Packed {
    counts: Counts,
    rows: Option<StreamStore>,
}

impl Packed {
    fn new<R: Record>(
        device: &Device,
        ordering: &Ordering,
        source: &StreamStore,
        count: usize,
    ) -> Self {
        let counts = Counts::new(device, SLOTS);
        let rows = (count > 0).then(|| {
            let rows = StreamStore::new::<R>(device, "rows", count, ROWS);
            reorder::<R>(device, &counts, ordering, source, &rows);
            rows
        });
        Self { counts, rows }
    }
}

struct Booked {
    counts: Counts,
    trades: StreamStore,
    wants: Packed,
    supplies: Packed,
}

struct Stalls {
    counts: Counts,
    rows: StreamStore,
}

struct Placed {
    counts: Counts,
    ordering: Ordering,
    grouped: StreamStore,
}

impl Placed {
    fn sorted(&self) -> Sorted<'_> {
        Sorted {
            counts: &self.counts,
            rows: &self.grouped,
        }
    }
}

impl<'a> Queue<'a> {
    fn side(&self) -> Side {
        Side {
            group: self.fields.node,
            quantity: self.fields.amount,
        }
    }

    fn open<R: Record>(
        device: &'a Device,
        emitted: &StreamStore,
        fields: RowFields,
        rank_bits: u32,
    ) -> Result<Self> {
        let by_owner = device.empty(emitted.capacity * TICK_WORDS);
        device.clear(&by_owner);
        let emission = Ordering::new(
            device,
            &Counts::new(device, SLOTS),
            emitted,
            OrderKey::Emitted,
            0,
        );
        let [count] = Ordering::counts(device, [&emission])?;
        let Packed { counts, rows } = Packed::new::<R>(device, &emission, emitted, count);
        let queue = Self {
            device,
            fields,
            by_owner,
            counts,
            rows,
        };
        let ranked = queue.rows.as_ref().map(|rows| {
            let ordering = queue.ordering(rows, fields.rank, rank_bits);
            let ranked = StreamStore::new::<R>(device, "ranked", rows.capacity, ROWS);
            reorder::<R>(device, &queue.counts, &ordering, rows, &ranked);
            queue.give_back(&ranked, None);
            ranked
        });
        Ok(Self {
            rows: ranked,
            ..queue
        })
    }

    fn ordering(&self, rows: &StreamStore, field: FieldSpan, bits: u32) -> Ordering {
        Ordering::new(
            self.device,
            &self.counts,
            rows,
            OrderKey::Field(field),
            bits,
        )
    }

    fn remaining(&self, rows: &StreamStore) -> Ordering {
        Ordering::new(self.device, &self.counts, rows, OrderKey::Emitted, 0)
    }

    fn with(self, packed: Packed) -> Self {
        Self {
            counts: packed.counts,
            rows: packed.rows,
            ..self
        }
    }

    fn place(&self, rows: &StreamStore, places: &Places) {
        let node_of = match places {
            Places::Spots { .. } | Places::Nearest { .. } => self.device.empty(1),
            Places::Areas { node_of, .. } => node_of.clone(),
        };
        PlaceRows::launch_tiled(
            self.device,
            Tiling::whole(ITEMS, rows.capacity, self.device.workgroup()),
            |_| PlaceInputLaunch {
                records: rows.records().buffer_arg(),
                node_of: node_of.buffer_arg(),
                counts: self.counts.words.buffer_arg(),
                count_word: Counts::count_word(rows.slot) as u32,
                capacity: rows.capacity as u32,
                side: places.side(),
                fields: self.fields,
                rule: places.rule(),
            },
        );
    }

    fn grouped<R: Record>(&self, rows: &StreamStore, bits: u32) -> Placed {
        let ordering = self.ordering(rows, self.fields.node, bits);
        let grouped = StreamStore::new::<R>(self.device, "grouped", rows.capacity, GROUPED);
        reorder::<R>(self.device, &self.counts, &ordering, rows, &grouped);
        Placed {
            counts: self.counts.clone(),
            ordering,
            grouped,
        }
    }

    fn stalls(&self, placed: &Placed) -> Stalls {
        let supplies = &placed.grouped;
        let stalls = Stalls {
            counts: Counts::new(self.device, SLOTS),
            rows: StreamStore::new::<Supply>(self.device, "stalls", supplies.capacity, ROWS),
        };
        let launch = |pass| {
            SetStalls::launch_tiled(
                self.device,
                Tiling::whole(ITEMS, supplies.capacity, self.device.workgroup()),
                |_| StallInputLaunch {
                    supplies: supplies.records().buffer_arg(),
                    flags: supplies.flags().buffer_arg(),
                    supply_counts: placed.counts.words.buffer_arg(),
                    supply_count: Counts::count_word(supplies.slot) as u32,
                    stalls: stalls.rows.records().buffer_arg(),
                    stall_counts: stalls.counts.words.buffer_arg(),
                    stall_count: Counts::count_word(stalls.rows.slot) as u32,
                    capacity: supplies.capacity as u32,
                    fields: self.fields,
                    price: FieldSpan::of::<supply::price>(),
                    pass,
                },
            );
        };
        supplies.clear_flags(self.device);
        launch(StallPass::Open);
        let opened = Ordering::new(self.device, &placed.counts, supplies, OrderKey::Emitted, 0);
        reorder::<Supply>(self.device, &stalls.counts, &opened, supplies, &stalls.rows);
        launch(StallPass::Number);
        stalls
    }

    fn choose(&self, rows: &StreamStore, stalls: &Stalls, fare: Fare, round: usize) {
        ChooseStalls::launch_tiled(
            self.device,
            Tiling::whole(ITEMS, rows.capacity, self.device.workgroup()),
            |_| ChoiceInputLaunch {
                wants: rows.records().buffer_arg(),
                want_counts: self.counts.words.buffer_arg(),
                want_count: Counts::count_word(rows.slot) as u32,
                want_capacity: rows.capacity as u32,
                stalls: stalls.rows.records().buffer_arg(),
                stall_counts: stalls.counts.words.buffer_arg(),
                stall_count: Counts::count_word(stalls.rows.slot) as u32,
                stall_capacity: stalls.rows.capacity as u32,
                round: round as u32,
                fare: fare.launch(),
                buyer: self.fields,
                limit: FieldSpan::of::<want::limit>(),
                seller: RowFields::supplies(),
                price: FieldSpan::of::<supply::price>(),
            },
        );
    }

    fn give_back(&self, rows: &StreamStore, leftover: Option<(&Placed, &CubeTensor)>) {
        let launch =
            |order: &CubeTensor, offered: &CubeTensor, left: &CubeTensor, items, region, pass| {
                ReturnRows::launch_tiled(
                    self.device,
                    Tiling::whole(ITEMS, rows.capacity, self.device.workgroup()),
                    |_| ReturnInputLaunch {
                        records: rows.records().buffer_arg(),
                        flags: rows.flags().buffer_arg(),
                        order: order.buffer_arg(),
                        offered: offered.buffer_arg(),
                        left: left.buffer_arg(),
                        by_owner: self.by_owner.buffer_arg(),
                        counts: self.counts.words.buffer_arg(),
                        count_word: Counts::count_word(ROWS) as u32,
                        capacity: rows.capacity as u32,
                        items,
                        region,
                        fields: self.fields,
                        pass,
                    },
                );
            };
        match leftover {
            Some((placed, left)) => launch(
                &placed.ordering.groups.buffer,
                &placed.grouped.records(),
                left,
                placed.ordering.order.items,
                placed.ordering.order.region,
                ReturnPass::Leftover,
            ),
            None => {
                let unused = self.device.empty(1);
                launch(&unused, &unused, &unused, 1, 0, ReturnPass::Opening);
            }
        }
    }
}

struct Standing<'a> {
    wants: Queue<'a>,
    supplies: Vec<Queue<'a>>,
    rungs: Vec<Rung>,
}

impl<'a> Standing<'a> {
    fn settled(&self, level: usize, round: usize) -> bool {
        round > 0
            && !self
                .rungs
                .iter()
                .any(|rung| rung.turn.level == level && rung.turn.round + 1 == round)
    }

    fn after(mut self, supplies: Queue<'a>, booked: Option<Booked>, turn: Turn) -> Self {
        match booked {
            None => {
                self.supplies.push(supplies);
                self
            }
            Some(booked) => {
                self.supplies.push(supplies.with(booked.supplies));
                self.rungs.push(Rung {
                    turn,
                    counts: booked.counts,
                    trades: booked.trades,
                });
                Self {
                    wants: self.wants.with(booked.wants),
                    ..self
                }
            }
        }
    }
}

impl Ladder<'_> {
    pub fn run(
        &self,
        device: &Device,
        wants: &StreamStore,
        supplies: &[&StreamStore],
    ) -> Result<Cleared> {
        let wants = Queue::open::<Want>(device, wants, RowFields::wants(), self.want_bits)?;
        let supplies = supplies
            .iter()
            .map(|supplies| {
                Queue::open::<Supply>(device, supplies, RowFields::supplies(), self.supply_bits)
            })
            .collect::<Result<Vec<_>>>()?;
        let opening = Standing {
            wants,
            supplies,
            rungs: Vec::new(),
        };
        let Standing {
            wants,
            supplies,
            rungs,
        } = self
            .levels
            .iter()
            .enumerate()
            .try_fold(opening, |standing, (index, level)| {
                self.trade(index, level, standing)
            })?;
        Ok(Cleared {
            rungs,
            wants_left: wants.by_owner,
            supplies_left: supplies.into_iter().map(|queue| queue.by_owner).collect(),
        })
    }

    fn trade<'b>(
        &self,
        index: usize,
        level: &Level,
        standing: Standing<'b>,
    ) -> Result<Standing<'b>> {
        (0..level.places.rounds()).try_fold(standing, |standing, round| {
            match standing.settled(index, round) {
                true => Ok(standing),
                false => self.round(index, round, level, standing),
            }
        })
    }

    fn round<'b>(
        &self,
        index: usize,
        round: usize,
        level: &Level,
        standing: Standing<'b>,
    ) -> Result<Standing<'b>> {
        let opening = Standing {
            supplies: Vec::new(),
            ..standing
        };
        standing.supplies.into_iter().enumerate().try_fold(
            opening,
            |standing, (class, supplies)| {
                let booked = match (&standing.wants.rows, &supplies.rows) {
                    (Some(buying), Some(selling)) => {
                        self.climb(level, round, &standing.wants, buying, &supplies, selling)?
                    }
                    _ => None,
                };
                let turn = Turn {
                    level: index,
                    round,
                    class,
                };
                Ok(standing.after(supplies, booked, turn))
            },
        )
    }

    fn ration(
        &self,
        queue: &Queue<'_>,
        rows: &Placed,
        other: &Queue<'_>,
        against: &Placed,
        sharing: Sharing,
    ) {
        match sharing {
            Sharing::InTurn => (),
            Sharing::ProRata => Rationing {
                side: queue.side(),
                against: other.side(),
            }
            .run(queue.device, rows.sorted(), against.sorted()),
        }
    }

    fn climb(
        &self,
        level: &Level,
        round: usize,
        wants: &Queue<'_>,
        buying: &StreamStore,
        supplies: &Queue<'_>,
        selling: &StreamStore,
    ) -> Result<Option<Booked>> {
        let device = wants.device;
        supplies.place(selling, &level.places);
        let supply = supplies.grouped::<Supply>(selling, level.places.bits());
        let nodes = match &level.places {
            Places::Spots { .. } | Places::Areas { .. } => {
                wants.place(buying, &level.places);
                level.places.bits()
            }
            Places::Nearest { .. } => {
                wants.choose(buying, &supplies.stalls(&supply), self.fare, round);
                usize::BITS - selling.capacity.leading_zeros()
            }
        };
        let demand = wants.grouped::<Want>(buying, nodes);
        Admission {
            claims: wants.side(),
            offers: supplies.side(),
            limit: FieldSpan::of::<want::limit>(),
            price: FieldSpan::of::<supply::price>(),
            fare: level.shortest_trip * self.fare.rate,
            prices: self.prices,
        }
        .run(device, demand.sorted(), supply.sorted());
        self.ration(wants, &demand, supplies, &supply, self.wants);
        self.ration(supplies, &supply, wants, &demand, self.supplies);
        let trades = StreamStore::new::<Trade>(
            device,
            "trades",
            Clearing::trades(&demand.grouped, &supply.grouped),
            ROWS,
        );
        let left = Clearing {
            claims: wants.side(),
            offers: supplies.side(),
            terms: Terms::Delivered {
                limit: FieldSpan::of::<want::limit>(),
                price: FieldSpan::of::<supply::price>(),
                claim: Site {
                    x: FieldSpan::of::<want::x>(),
                    y: FieldSpan::of::<want::y>(),
                },
                offer: Site {
                    x: FieldSpan::of::<supply::x>(),
                    y: FieldSpan::of::<supply::y>(),
                },
            },
            fare: self.fare,
        }
        .run(device, demand.sorted(), supply.sorted(), &trades);
        NameOwners::launch_tiled(
            device,
            Tiling::whole(ITEMS, trades.capacity, device.workgroup()),
            |_| OwnerInputLaunch {
                trades: trades.records().buffer_arg(),
                flags: trades.flags().buffer_arg(),
                wants: demand.grouped.records().buffer_arg(),
                supplies: supply.grouped.records().buffer_arg(),
                capacity: trades.capacity as u32,
                want_capacity: demand.grouped.capacity as u32,
                supply_capacity: supply.grouped.capacity as u32,
                claim: FieldSpan::of::<trade::claim>(),
                offer: FieldSpan::of::<trade::offer>(),
                buyer: wants.fields.owner,
                seller: supplies.fields.owner,
            },
        );
        wants.give_back(buying, Some((&demand, &left.claims)));
        supplies.give_back(selling, Some((&supply, &left.offers)));
        let traded = wants.remaining(&trades);
        let wanted = wants.remaining(buying);
        let offered = supplies.remaining(selling);
        let [trades_made, wants_left, supplies_left] =
            Ordering::counts(device, [&traded, &wanted, &offered])?;
        let Packed { counts, rows } = Packed::new::<Trade>(device, &traded, &trades, trades_made);
        Ok(rows.map(|trades| Booked {
            counts,
            trades,
            wants: Packed::new::<Want>(device, &wanted, buying, wants_left),
            supplies: Packed::new::<Supply>(device, &offered, selling, supplies_left),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::super::clearing::TradeHost;
    use super::*;
    use bad_econ_compute::testing::device;
    use std::collections::BTreeMap;

    fn mixed(value: usize, span: usize) -> usize {
        (value.wrapping_mul(2_654_435_761) ^ (value >> 5)) % span
    }

    fn stream<R: Record>(device: &Device, hosts: &[R::Host], slot: usize) -> StreamStore {
        let flags = (0..hosts.len().next_multiple_of(64)).map(|row| u32::from(row < hosts.len()));
        let words = flags
            .chain(R::encode(hosts, hosts.len()))
            .collect::<Vec<_>>();
        StreamStore::over(
            device.tensor(&words),
            "emitted",
            R::WORDS,
            hosts.len(),
            slot,
        )
    }

    const TOWN: usize = 40;

    fn hierarchy(homes: usize) -> Vec<Vec<u32>> {
        [1, 8, homes]
            .into_iter()
            .map(|span| (0..homes).map(|home| (home / span) as u32).collect())
            .collect()
    }

    fn market(wants: usize, supplies: usize) -> (Vec<WantHost>, Vec<SupplyHost>) {
        let crowded = |row: usize| match row % 3 {
            0 => mixed(row + 1, TOWN) as u32,
            _ => 7,
        };
        (
            (0..wants)
                .map(|row| WantHost {
                    owner: row as u32,
                    home: crowded(row),
                    node: 0,
                    rank: (60 - mixed(row + 5, 60) as u32) << 6 | mixed(row + 3, 64) as u32,
                    limit: 70 + mixed(row + 5, 60) as u32,
                    x: crowded(row) * 90,
                    y: mixed(row + 8, 200) as u32,
                    amount: 1 + mixed(row + 9, 9) as u64,
                })
                .collect(),
            (0..supplies)
                .map(|row| SupplyHost {
                    owner: row as u32,
                    home: mixed(row + 2, TOWN) as u32,
                    node: 0,
                    rank: 50 + mixed(row + 4, 70) as u32,
                    price: 50 + mixed(row + 4, 70) as u32,
                    x: mixed(row + 2, TOWN) as u32 * 90,
                    y: mixed(row + 7, 200) as u32,
                    amount: (mixed(row + 6, 50) * wants / supplies / 8) as u64,
                })
                .collect(),
        )
    }

    const FARE: Fare = Fare {
        speed: 100,
        rate: 3,
        reach: 1_500,
    };

    fn agreed(want: &WantHost, supply: &SupplyHost) -> bool {
        let distance = want.x.abs_diff(supply.x) + want.y.abs_diff(supply.y);
        distance <= FARE.reach
            && supply.price + distance.div_ceil(FARE.speed) * FARE.rate <= want.limit
    }

    struct Climbed {
        trades: Vec<(usize, TradeHost)>,
        wants_left: Vec<u64>,
        supplies_left: Vec<u64>,
    }

    fn in_turn(
        levels: &[Vec<u32>],
        wants: &[WantHost],
        supplies: &[SupplyHost],
    ) -> Vec<(usize, TradeHost)> {
        let mut wants = wants.to_vec();
        let mut supplies = supplies.to_vec();
        levels
            .iter()
            .enumerate()
            .flat_map(|(level, node_of)| {
                let node = |home: u32| node_of[home as usize];
                wants.sort_by_key(|want| (node(want.home), want.rank, want.owner));
                supplies.sort_by_key(|supply| (node(supply.home), supply.rank, supply.owner));
                let cheapest = supplies.iter().filter(|supply| supply.amount > 0).fold(
                    BTreeMap::new(),
                    |mut cheapest, supply| {
                        let price = cheapest.entry(node(supply.home)).or_insert(u32::MAX);
                        *price = supply.price.min(*price);
                        cheapest
                    },
                );
                let keenest = wants.iter().filter(|want| want.amount > 0).fold(
                    BTreeMap::new(),
                    |mut keenest, want| {
                        let limit = keenest.entry(node(want.home)).or_insert(0);
                        *limit = want.limit.max(*limit);
                        keenest
                    },
                );
                let mut on_offer = supplies
                    .iter()
                    .map(|supply| {
                        match keenest
                            .get(&node(supply.home))
                            .is_some_and(|&limit| supply.price <= limit)
                        {
                            true => supply.amount,
                            false => 0,
                        }
                    })
                    .collect::<Vec<_>>();
                let mut trades = Vec::new();
                wants.iter_mut().for_each(|want| {
                    let here = *want;
                    let mut turn = match cheapest
                        .get(&node(here.home))
                        .is_some_and(|&price| price <= here.limit)
                    {
                        true => want.amount,
                        false => 0,
                    };
                    supplies
                        .iter_mut()
                        .zip(&mut on_offer)
                        .filter(|(supply, _)| node(supply.home) == node(here.home))
                        .for_each(|(supply, on_offer)| {
                            let amount = turn.min(*on_offer);
                            turn -= amount;
                            *on_offer -= amount;
                            if amount > 0 && agreed(&here, supply) {
                                want.amount -= amount;
                                supply.amount -= amount;
                                trades.push((
                                    level,
                                    TradeHost {
                                        claim: want.owner,
                                        offer: supply.owner,
                                        amount,
                                    },
                                ));
                            }
                        });
                });
                trades
            })
            .collect()
    }

    fn climbed(
        device: &Device,
        levels: &[Vec<u32>],
        wants: &[WantHost],
        supplies: &[SupplyHost],
        sharing: Sharing,
    ) -> Result<Climbed> {
        let levels = levels
            .iter()
            .map(|node_of| Level {
                places: Places::Areas {
                    node_of: device.tensor(node_of),
                    nodes: node_of.iter().max().map_or(1, |&node| node as usize + 1),
                },
                shortest_trip: 0,
            })
            .collect::<Vec<_>>();
        let cleared = Ladder {
            levels: &levels,
            want_bits: 12,
            supply_bits: 8,
            wants: Sharing::InTurn,
            supplies: sharing,
            prices: PriceOrder::CheapestFirst,
            fare: FARE,
        }
        .run(
            device,
            &stream::<Want>(device, wants, 0),
            &[&stream::<Supply>(device, supplies, 1)],
        )?;
        let trades = cleared
            .rungs
            .iter()
            .try_fold(Vec::new(), |mut trades, rung| {
                trades.extend(
                    rung.trades
                        .download::<Trade>(device, &rung.counts)?
                        .into_iter()
                        .map(|trade| (rung.turn.level, trade)),
                );
                Ok::<_, anyhow::Error>(trades)
            })?;
        let amounts = |words: Vec<u32>| {
            words
                .chunks_exact(TICK_WORDS)
                .map(|pair| u64::from(pair[0]) | u64::from(pair[1]) << 32)
                .collect::<Vec<_>>()
        };
        Ok(Climbed {
            trades,
            wants_left: amounts(device.read(&cleared.wants_left)?),
            supplies_left: amounts(device.read(&cleared.supplies_left[0])?),
        })
    }

    #[test]
    fn leftovers_climb_from_town_to_region_to_map_on_gpu() -> Result<()> {
        let device = device(64)?;
        let levels = hierarchy(TOWN);
        let key = |&(level, trade): &(usize, TradeHost)| (level, trade.claim, trade.offer);
        for (wants, supplies) in [(1, 1), (900, 120), (5_000, 64), (50, 700)] {
            let (wants, supplies) = market(wants, supplies);
            let mut expected = in_turn(&levels, &wants, &supplies);
            let mut actual = climbed(&device, &levels, &wants, &supplies, Sharing::InTurn)?.trades;
            expected.sort_by_key(key);
            actual.sort_by_key(key);
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn every_level_trades_and_leftovers_are_exact_on_gpu() -> Result<()> {
        let device = device(64)?;
        let levels = hierarchy(TOWN);
        let (wants, supplies) = market(20_000, 300);
        let climbed = climbed(&device, &levels, &wants, &supplies, Sharing::ProRata)?;
        let trades = &climbed.trades;
        (0..levels.len()).for_each(|level| assert!(trades.iter().any(|trade| trade.0 == level)));
        let mut bought = vec![0; wants.len()];
        let mut sold = vec![0; supplies.len()];
        trades.iter().for_each(|(_, trade)| {
            bought[trade.claim as usize] += trade.amount;
            sold[trade.offer as usize] += trade.amount;
        });
        let left = |opening: Vec<u64>, traded: &[u64]| {
            opening
                .into_iter()
                .zip(traded)
                .map(|(opening, traded)| opening - traded)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            climbed.wants_left,
            left(wants.iter().map(|want| want.amount).collect(), &bought)
        );
        assert_eq!(
            climbed.supplies_left,
            left(supplies.iter().map(|supply| supply.amount).collect(), &sold)
        );
        Ok(())
    }

    fn seller(row: u32, x: u32) -> SupplyHost {
        SupplyHost {
            owner: row,
            home: 0,
            node: 0,
            rank: row % 128,
            price: 10,
            x,
            y: 0,
            amount: 5 + u64::from(row % 7),
        }
    }

    fn buyer(owner: u32, x: u32, limit: u32, amount: u64) -> WantHost {
        WantHost {
            owner,
            home: 0,
            node: 0,
            rank: 100 - limit,
            limit,
            x,
            y: 0,
            amount,
        }
    }

    #[test]
    fn plenty_is_shared_in_proportion_on_gpu() -> Result<()> {
        let device = device(64)?;
        let supplies = (0..400).map(|row| seller(row, 0)).collect::<Vec<_>>();
        let wants = [buyer(0, 0, 100, 1_000)];
        let climbed = climbed(&device, &hierarchy(1), &wants, &supplies, Sharing::ProRata)?;
        let offered = supplies.iter().map(|supply| supply.amount).sum::<u64>();
        let sold = supplies
            .iter()
            .zip(&climbed.supplies_left)
            .map(|(supply, left)| supply.amount - left)
            .collect::<Vec<_>>();
        assert_eq!(sold.iter().sum::<u64>(), 1_000);
        assert!(
            supplies
                .iter()
                .zip(&sold)
                .all(|(supply, &sold)| sold <= (supply.amount * 1_000).div_ceil(offered))
        );
        Ok(())
    }

    #[test]
    fn buyers_who_cannot_pay_the_fare_only_trade_on_their_own_spot_on_gpu() -> Result<()> {
        let device = device(64)?;
        let supplies = (0..300)
            .map(|row| seller(row, 50 * (row % 2)))
            .collect::<Vec<_>>();
        let wants = [buyer(0, 0, 12, 10_000), buyer(1, 900, 40, 500)];
        let stream_of = |rows: &[SupplyHost]| stream::<Supply>(&device, rows, 1);
        let cleared = Ladder {
            levels: &[
                Level {
                    places: Places::Spots { side: 1_000 },
                    shortest_trip: 0,
                },
                Level {
                    places: Places::Areas {
                        node_of: device.tensor(&[0]),
                        nodes: 1,
                    },
                    shortest_trip: 1,
                },
            ],
            want_bits: 8,
            supply_bits: 8,
            wants: Sharing::ProRata,
            supplies: Sharing::ProRata,
            prices: PriceOrder::DearestFirst,
            fare: FARE,
        }
        .run(
            &device,
            &stream::<Want>(&device, &wants, 0),
            &[&stream_of(&supplies[..100]), &stream_of(&supplies[100..])],
        )?;
        let here = supplies
            .iter()
            .filter(|supply| supply.x == 0)
            .map(|supply| supply.amount)
            .sum::<u64>();
        let left = device.read(&cleared.wants_left)?;
        assert_eq!([left[0], left[2]], [10_000 - here as u32, 0]);
        Ok(())
    }

    #[test]
    fn every_spot_is_its_own_market_on_gpu() -> Result<()> {
        let device = device(64)?;
        let spots = 6_000u32;
        let place = |row: u32| {
            (
                row.wrapping_mul(7_919) % 9_973,
                row.wrapping_mul(104_729) % 9_967,
            )
        };
        let supplies = (0..spots)
            .map(|row| SupplyHost {
                owner: row,
                x: place(row).0,
                y: place(row).1,
                amount: 10,
                ..seller(row, 0)
            })
            .collect::<Vec<_>>();
        let wants = (0..spots)
            .map(|row| WantHost {
                y: place(row).1,
                ..buyer(row, place(row).0, 10 + row % 50, 10)
            })
            .collect::<Vec<_>>();
        let cleared = Ladder {
            levels: &[Level {
                places: Places::Spots { side: 10_000 },
                shortest_trip: 0,
            }],
            want_bits: 8,
            supply_bits: 8,
            wants: Sharing::ProRata,
            supplies: Sharing::ProRata,
            prices: PriceOrder::DearestFirst,
            fare: FARE,
        }
        .run(
            &device,
            &stream::<Want>(&device, &wants, 0),
            &[&stream::<Supply>(&device, &supplies, 1)],
        )?;
        let left = device.read(&cleared.wants_left)?;
        assert!(left.iter().all(|&word| word == 0));
        Ok(())
    }

    #[test]
    fn nearest_rounds_leave_no_affordable_trade_on_gpu() -> Result<()> {
        let device = device(64)?;
        for (buyers, sellers) in [(1, 1), (40, 900), (700, 60), (500, 500)] {
            let (wants, supplies) = market(buyers, sellers);
            let cleared = Ladder {
                levels: &[
                    Level {
                        places: Places::Spots { side: 4_000 },
                        shortest_trip: 0,
                    },
                    Level {
                        places: Places::Nearest {
                            side: 4_000,
                            rounds: 200,
                        },
                        shortest_trip: 0,
                    },
                ],
                want_bits: 12,
                supply_bits: 8,
                wants: Sharing::ProRata,
                supplies: Sharing::ProRata,
                prices: PriceOrder::CheapestFirst,
                fare: FARE,
            }
            .run(
                &device,
                &stream::<Want>(&device, &wants, 0),
                &[&stream::<Supply>(&device, &supplies, 1)],
            )?;
            let wants_left = device.read(&cleared.wants_left)?;
            let supplies_left = device.read(&cleared.supplies_left[0])?;
            let missed = wants
                .iter()
                .filter(|want| wants_left[2 * want.owner as usize] > 0)
                .flat_map(|want| supplies.iter().map(move |supply| (want, supply)))
                .filter(|(_, supply)| supplies_left[2 * supply.owner as usize] > 0)
                .filter(|(want, supply)| agreed(want, supply))
                .count();
            assert_eq!(missed, 0, "{buyers} buyers, {sellers} sellers");
        }
        Ok(())
    }
}
