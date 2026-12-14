use super::admission::{Admission, PriceOrder, Trip};
use super::clearing::{
    Clearing, Fare, Purse, Side, Site, Sorted, Terms, Trade, Welcome, gap, trade,
};
use super::order::{OrderKey, Ordering, reorder};
use super::rationing::{Rationing, Sharing};
use super::trades::TradeBook;
use crate::{
    Ticks, record,
    stream::{Counts, FieldMarker, FieldSpan, Record, StreamStore},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::random::mix,
    parallel::{
        group::{Grouped, GroupedOrder},
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::{
        codes::max_word,
        layout::TICK_WORDS,
        tiles::Words,
        words::{equal, lt, minus, ticks, zero},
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
    pub access: u32,
    pub limit: u32,
    pub rate: u32,
    pub x: u32,
    pub y: u32,
    pub amount: Ticks,
    pub budget: Ticks,
}

const PURSE: Purse = Purse {
    limit: FieldSpan {
        start: <want::limit as FieldMarker>::START as u32,
        words: 1,
    },
    budget: FieldSpan {
        start: <want::budget as FieldMarker>::START as u32,
        words: TICK_WORDS as u32,
    },
    rate: FieldSpan {
        start: <want::rate as FieldMarker>::START as u32,
        words: 1,
    },
};

const BUYER_SITE: Site = Site {
    x: FieldSpan {
        start: <want::x as FieldMarker>::START as u32,
        words: 1,
    },
    y: FieldSpan {
        start: <want::y as FieldMarker>::START as u32,
        words: 1,
    },
};

const SELLER_SITE: Site = Site {
    x: FieldSpan {
        start: <supply::x as FieldMarker>::START as u32,
        words: 1,
    },
    y: FieldSpan {
        start: <supply::y as FieldMarker>::START as u32,
        words: 1,
    },
};

#[record]
pub struct Supply {
    pub owner: u32,
    pub kind: u32,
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
    Spots {
        side: u32,
    },
    Areas {
        node_of: CubeTensor,
        nodes: usize,
    },
    Stalls {
        side: u32,
        rounds: usize,
        choice: Choice,
    },
    Circles {
        per_mille: usize,
    },
    Lots {
        bits: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Choice {
    Nearest,
    Cheapest,
}

pub const LOT_BITS: u32 = 16;

fn circle_bits(known: usize, sellers: usize) -> u32 {
    match known {
        0 => LOT_BITS,
        _ => sellers
            .div_ceil(known)
            .next_power_of_two()
            .ilog2()
            .min(LOT_BITS),
    }
}

impl Places {
    fn rule(&self) -> PlaceRule {
        match self {
            Self::Spots { .. } | Self::Stalls { .. } => PlaceRule::Spots,
            Self::Areas { .. } => PlaceRule::Areas,
            Self::Circles { .. } | Self::Lots { .. } => PlaceRule::Lots,
        }
    }

    fn bits(&self) -> u32 {
        match self {
            Self::Spots { side } | Self::Stalls { side, .. } => {
                let spots = u64::from(*side).pow(2);
                (u64::BITS - spots.leading_zeros()).min(u32::BITS)
            }
            Self::Areas { nodes, .. } => usize::BITS - nodes.leading_zeros(),
            Self::Circles { .. } => 0,
            Self::Lots { bits } => *bits,
        }
    }

    fn scale(&self) -> u32 {
        match self {
            Self::Spots { side } | Self::Stalls { side, .. } => *side,
            Self::Areas { .. } => 0,
            Self::Circles { .. } => LOT_BITS,
            Self::Lots { bits } => LOT_BITS - bits,
        }
    }

    fn rounds(&self) -> usize {
        match self {
            Self::Stalls { rounds, .. } => *rounds,
            _ => 1,
        }
    }
}

#[derive(Clone)]
pub struct Level {
    pub places: Places,
    pub shortest_trip: u32,
}

impl Level {
    fn resolved(&self, sellers: usize) -> Vec<Self> {
        match &self.places {
            Places::Circles { per_mille } => [circle_bits(sellers * per_mille / 1_000, sellers), 0]
                .map(|bits| Self {
                    places: Places::Lots { bits },
                    ..self.clone()
                })
                .into(),
            _ => vec![self.clone()],
        }
    }

    fn trip(&self) -> Trip {
        match &self.places {
            Places::Stalls { .. } => Trip::Actual,
            _ => Trip::AtLeast(self.shortest_trip),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PlaceRule {
    Spots,
    Areas,
    Lots,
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
    budget: Option<FieldSpan>,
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
            budget: Some(PURSE.budget),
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
            budget: None,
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
    scale: u32,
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
                x * self.scale + y
            }
            PlaceRule::Areas => {
                let home = self.field(row, comptime!(self.fields.home));
                self.node_of.get(home)
            }
            PlaceRule::Lots => self.field(row, comptime!(self.fields.home)) >> self.scale,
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
    kind: FieldSpan,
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
            || self.supply(previous, self.price) != self.supply(row, self.price)
            || self.supply(previous, self.kind) != self.supply(row, self.kind);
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
    access: FieldSpan,
    #[cube(comptime)]
    seller: RowFields,
    #[cube(comptime)]
    price: FieldSpan,
    #[cube(comptime)]
    kind: FieldSpan,
    #[cube(comptime)]
    choice: Choice,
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

    fn best(&self, want: u32) -> u32 {
        let x = self.want(want, comptime!(self.buyer.x));
        let y = self.want(want, comptime!(self.buyer.y));
        let owner = self.want(want, comptime!(self.buyer.owner));
        let welcome = Welcome {
            access: self.want(want, self.access),
            limit: self.want(want, comptime!(PURSE.limit)),
        };
        let rate = self.want(want, comptime!(PURSE.rate));
        let budget = self.wants.amount(
            comptime!(PURSE.budget.start) * self.want_capacity
                + want * comptime!(TICK_WORDS as u32),
        );
        let mut chosen = max_word();
        let mut lowest_score = max_word();
        let mut lowest_lot = max_word();
        for stall in 0..self.stall_counts.get(self.stall_count) {
            let distance = gap(x, self.stall(stall, comptime!(self.seller.x)))
                + gap(y, self.stall(stall, comptime!(self.seller.y)));
            let trips = self.fare.trips(distance);
            let lot = mix(owner ^ mix(stall ^ self.round));
            let cost = self.stall(stall, self.price) + trips * rate;
            let affordable = welcome.accepts(self.stall(stall, self.kind), cost)
                && distance <= self.fare.reach
                && !lt(budget, ticks(cost, 0));
            let score = match comptime!(self.choice) {
                Choice::Nearest => trips,
                Choice::Cheapest => cost,
            };
            let better = score < lowest_score || (score == lowest_score && lot < lowest_lot);
            if affordable && better {
                chosen = stall;
                lowest_score = score;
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
                    let node = input.best(row);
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
    spent: Words,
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
                        match comptime!(input.fields.budget) {
                            Some(budget) => {
                                let purse = comptime!(budget.start) * input.capacity + row * words;
                                let kept = minus(
                                    input.records.amount(purse),
                                    input.spent.amount(position * words),
                                );
                                input.records.set_amount(purse, kept);
                            }
                            None => (),
                        }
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

impl Cleared {
    pub fn by_claim(&self, device: &Device, claims: usize) -> Option<TradeBook> {
        let parts = self
            .rungs
            .iter()
            .map(|rung| &rung.trades)
            .collect::<Vec<_>>();
        TradeBook::by_claim(device, &parts, claims)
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

struct Leftover<'a> {
    placed: &'a Placed,
    left: &'a CubeTensor,
    spent: &'a CubeTensor,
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
            Places::Areas { node_of, .. } => node_of.clone(),
            _ => self.device.empty(1),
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
                scale: places.scale(),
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
                    kind: FieldSpan::of::<supply::kind>(),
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

    fn choose(&self, rows: &StreamStore, stalls: &Stalls, fare: Fare, turn: Turn, choice: Choice) {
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
                round: turn.round as u32,
                fare: fare.launch(),
                buyer: self.fields,
                access: FieldSpan::of::<want::access>(),
                seller: RowFields::supplies(),
                price: FieldSpan::of::<supply::price>(),
                kind: FieldSpan::of::<supply::kind>(),
                choice,
            },
        );
    }

    fn give_back(&self, rows: &StreamStore, leftover: Option<Leftover<'_>>) {
        let unused = self.device.empty(1);
        let launch = |order, offered, left, spent, placed: GroupedOrder, pass| {
            ReturnRows::launch_tiled(
                self.device,
                Tiling::whole(ITEMS, rows.capacity, self.device.workgroup()),
                |_| ReturnInputLaunch {
                    records: rows.records().buffer_arg(),
                    flags: rows.flags().buffer_arg(),
                    order: CubeTensor::buffer_arg(order),
                    offered: CubeTensor::buffer_arg(offered),
                    left: CubeTensor::buffer_arg(left),
                    spent: CubeTensor::buffer_arg(spent),
                    by_owner: self.by_owner.buffer_arg(),
                    counts: self.counts.words.buffer_arg(),
                    count_word: Counts::count_word(ROWS) as u32,
                    capacity: rows.capacity as u32,
                    items: placed.items,
                    region: placed.region,
                    fields: self.fields,
                    pass,
                },
            );
        };
        match leftover {
            Some(Leftover {
                placed,
                left,
                spent,
            }) => launch(
                &placed.ordering.groups.buffer,
                &placed.grouped.records(),
                left,
                spent,
                placed.ordering.order,
                ReturnPass::Leftover,
            ),
            None => launch(
                &unused,
                &unused,
                &unused,
                &unused,
                GroupedOrder {
                    items: 1,
                    region: 0,
                },
                ReturnPass::Opening,
            ),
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
        let sellers = supplies
            .iter()
            .filter_map(|queue| queue.rows.as_ref())
            .map(|rows| rows.capacity)
            .sum::<usize>();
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
            .flat_map(|level| level.resolved(sellers))
            .enumerate()
            .try_fold(opening, |standing, (index, level)| {
                self.trade(index, &level, standing)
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
                let turn = Turn {
                    level: index,
                    round,
                    class,
                };
                let booked = match (&standing.wants.rows, &supplies.rows) {
                    (Some(buying), Some(selling)) => {
                        self.climb(level, turn, &standing.wants, buying, &supplies, selling)?
                    }
                    _ => None,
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
            Sharing::ProRata | Sharing::CheapestFirst => Rationing {
                side: queue.side(),
                against: other.side(),
                tier: match sharing {
                    Sharing::CheapestFirst => Some(FieldSpan::of::<supply::price>()),
                    _ => None,
                },
            }
            .run(queue.device, rows.sorted(), against.sorted()),
        }
    }

    fn climb(
        &self,
        level: &Level,
        turn: Turn,
        wants: &Queue<'_>,
        buying: &StreamStore,
        supplies: &Queue<'_>,
        selling: &StreamStore,
    ) -> Result<Option<Booked>> {
        let device = wants.device;
        supplies.place(selling, &level.places);
        let supply = supplies.grouped::<Supply>(selling, level.places.bits());
        let nodes = match &level.places {
            Places::Stalls { choice, .. } => {
                wants.choose(buying, &supplies.stalls(&supply), self.fare, turn, *choice);
                usize::BITS - selling.capacity.leading_zeros()
            }
            places => {
                wants.place(buying, places);
                places.bits()
            }
        };
        let demand = wants.grouped::<Want>(buying, nodes);
        Admission {
            claims: wants.side(),
            offers: supplies.side(),
            purse: PURSE,
            access: FieldSpan::of::<want::access>(),
            price: FieldSpan::of::<supply::price>(),
            kind: FieldSpan::of::<supply::kind>(),
            claim: BUYER_SITE,
            offer: SELLER_SITE,
            trip: level.trip(),
            fare: self.fare,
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
                purse: PURSE,
                access: FieldSpan::of::<want::access>(),
                price: FieldSpan::of::<supply::price>(),
                kind: FieldSpan::of::<supply::kind>(),
                claim: BUYER_SITE,
                offer: SELLER_SITE,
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
        wants.give_back(
            buying,
            Some(Leftover {
                placed: &demand,
                left: &left.claims,
                spent: &left.spent,
            }),
        );
        supplies.give_back(
            selling,
            Some(Leftover {
                placed: &supply,
                left: &left.offers,
                spent: &left.spent,
            }),
        );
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
                    rank: (mixed(row + 5, 60) as u32) << 6 | mixed(row + 3, 64) as u32,
                    access: 1,
                    limit: 70 + mixed(row + 5, 60) as u32,
                    rate: RATE,
                    x: crowded(row) * 90,
                    y: mixed(row + 8, 200) as u32,
                    amount: 1 + mixed(row + 9, 9) as u64,
                    budget: 130 * (1 + mixed(row + 9, 9) as u64),
                })
                .collect(),
            (0..supplies)
                .map(|row| SupplyHost {
                    owner: row as u32,
                    kind: 0,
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

    const RATE: u32 = 3;
    const FARE: Fare = Fare {
        speed: 100,
        reach: 1_500,
    };

    fn agreed(want: &WantHost, supply: &SupplyHost) -> bool {
        let distance = want.x.abs_diff(supply.x) + want.y.abs_diff(supply.y);
        distance <= FARE.reach
            && supply.price + distance.div_ceil(FARE.speed) * want.rate <= want.limit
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
            kind: 0,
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
            access: 1,
            limit,
            rate: RATE,
            x,
            y: 0,
            amount,
            budget: u64::from(limit) * amount,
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
        let wants = [buyer(0, 0, 12, 10_000), buyer(1, 900, 40, 500)]
            .map(|want| WantHost { access: 3, ..want });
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
                        places: Places::Stalls {
                            side: 4_000,
                            rounds: 200,
                            choice: Choice::Nearest,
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

    #[test]
    fn budgets_are_spent_fully_but_never_exceeded_on_gpu() -> Result<()> {
        let device = device(64)?;
        for (buyers, sellers) in [(1, 3), (900, 150), (400, 700)] {
            let (wants, supplies) = market(buyers, sellers);
            let wants = wants
                .into_iter()
                .map(|want| WantHost {
                    rank: want.owner.wrapping_mul(2_654_435_761) >> 20,
                    limit: 1 << 20,
                    budget: 40 + mixed(want.owner as usize + 4, 900) as u64,
                    ..want
                })
                .collect::<Vec<_>>();
            let supplies = supplies
                .into_iter()
                .map(|supply| SupplyHost {
                    amount: supply.amount + 3,
                    ..supply
                })
                .collect::<Vec<_>>();
            let cleared = Ladder {
                levels: &[
                    Level {
                        places: Places::Spots { side: 4_000 },
                        shortest_trip: 0,
                    },
                    Level {
                        places: Places::Stalls {
                            side: 4_000,
                            rounds: 200,
                            choice: Choice::Nearest,
                        },
                        shortest_trip: 0,
                    },
                ],
                want_bits: 12,
                supply_bits: 8,
                wants: Sharing::ProRata,
                supplies: Sharing::InTurn,
                prices: PriceOrder::CheapestFirst,
                fare: FARE,
            }
            .run(
                &device,
                &stream::<Want>(&device, &wants, 0),
                &[&stream::<Supply>(&device, &supplies, 1)],
            )?;
            let book = cleared
                .by_claim(&device, buyers)
                .ok_or_else(|| anyhow::anyhow!("no trades"))?;
            let trades = book.trades.download::<Trade>(&device, &book.counts)?;
            assert!(trades.is_sorted_by_key(|trade| trade.claim));
            let deepest = trades.chunk_by(|here, next| here.claim == next.claim);
            assert_eq!(Some(book.waves(&device)?), deepest.map(<[_]>::len).max());
            let mut budgets = wants.iter().map(|want| want.budget).collect::<Vec<_>>();
            let mut wanted = wants.iter().map(|want| want.amount).collect::<Vec<_>>();
            let mut stock = supplies
                .iter()
                .map(|supply| supply.amount)
                .collect::<Vec<_>>();
            let cost = |want: &WantHost, supply: &SupplyHost| {
                let distance = want.x.abs_diff(supply.x) + want.y.abs_diff(supply.y);
                u64::from(supply.price + distance.div_ceil(FARE.speed) * want.rate)
            };
            trades.iter().for_each(|trade| {
                let (claim, offer) = (trade.claim as usize, trade.offer as usize);
                budgets[claim] -= trade.amount * cost(&wants[claim], &supplies[offer]);
                wanted[claim] -= trade.amount;
                stock[offer] -= trade.amount;
            });
            let missed = wants
                .iter()
                .zip(budgets.iter().zip(&wanted))
                .filter(|(_, (_, wanted))| **wanted > 0)
                .flat_map(|(want, (budget, _))| {
                    supplies
                        .iter()
                        .zip(&stock)
                        .filter(|(_, stock)| **stock > 0)
                        .map(move |(supply, _)| (want, *budget, supply))
                })
                .filter(|(want, budget, supply)| {
                    agreed(want, supply) && cost(want, supply) <= *budget
                })
                .count();
            assert_eq!(missed, 0, "{buyers} buyers, {sellers} sellers");
        }
        Ok(())
    }

    #[test]
    fn buyers_only_trade_with_the_classes_they_may_use_on_gpu() -> Result<()> {
        let device = device(64)?;
        let wants = (0..300)
            .map(|row| WantHost {
                access: 1 + row % 3,
                ..buyer(row, 90 * (row % 7), 100, 5)
            })
            .collect::<Vec<_>>();
        let supplies = (0..200)
            .map(|row| SupplyHost {
                kind: row / 100,
                ..seller(row, 90 * (row % 7))
            })
            .collect::<Vec<_>>();
        let cleared = Ladder {
            levels: &[
                Level {
                    places: Places::Spots { side: 1_000 },
                    shortest_trip: 0,
                },
                Level {
                    places: Places::Stalls {
                        side: 1_000,
                        rounds: 20,
                        choice: Choice::Nearest,
                    },
                    shortest_trip: 0,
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
            &[
                &stream::<Supply>(&device, &supplies[..100], 1),
                &stream::<Supply>(&device, &supplies[100..], 1),
            ],
        )?;
        let mut classes = [0, 0];
        cleared.rungs.iter().try_for_each(|rung| {
            rung.trades
                .download::<Trade>(&device, &rung.counts)?
                .iter()
                .for_each(|trade| {
                    assert_eq!(wants[trade.claim as usize].access >> rung.turn.class & 1, 1);
                    classes[rung.turn.class] += trade.amount;
                });
            Ok::<_, anyhow::Error>(())
        })?;
        assert!(classes.into_iter().all(|traded| traded > 0));
        Ok(())
    }

    #[test]
    fn buyers_left_over_by_their_circle_see_every_seller_on_gpu() -> Result<()> {
        let device = device(64)?;
        let lot = |row: u32| row.wrapping_mul(2_654_435_761) >> (u32::BITS - LOT_BITS);
        let supplies = (0..500)
            .map(|row| SupplyHost {
                home: lot(row + 7),
                amount: 10,
                ..seller(row, 0)
            })
            .collect::<Vec<_>>();
        let wants = (0..40)
            .map(|row| WantHost {
                home: lot(row + 900),
                ..buyer(row, 0, 100, 1_000)
            })
            .collect::<Vec<_>>();
        for per_mille in [0, 100, 1_000] {
            let cleared = Ladder {
                levels: &[Level {
                    places: Places::Circles { per_mille },
                    shortest_trip: 0,
                }],
                want_bits: 8,
                supply_bits: 8,
                wants: Sharing::ProRata,
                supplies: Sharing::InTurn,
                prices: PriceOrder::CheapestFirst,
                fare: FARE,
            }
            .run(
                &device,
                &stream::<Want>(&device, &wants, 0),
                &[&stream::<Supply>(&device, &supplies, 1)],
            )?;
            let left = device.read(&cleared.supplies_left[0])?;
            assert!(left.iter().all(|&word| word == 0), "{per_mille}");
        }
        Ok(())
    }

    #[test]
    fn cheaper_sellers_sell_first_and_equal_prices_share_on_gpu() -> Result<()> {
        let device = device(64)?;
        let supplies = (0..300)
            .map(|row| SupplyHost {
                price: 10 + row / 100,
                rank: 10 + row / 100,
                amount: 20,
                ..seller(row, 0)
            })
            .collect::<Vec<_>>();
        let wants = (0..50)
            .map(|row| buyer(row, 0, 100, 60))
            .collect::<Vec<_>>();
        let cleared = Ladder {
            levels: &[Level {
                places: Places::Spots { side: 1_000 },
                shortest_trip: 0,
            }],
            want_bits: 8,
            supply_bits: 8,
            wants: Sharing::ProRata,
            supplies: Sharing::CheapestFirst,
            prices: PriceOrder::CheapestFirst,
            fare: FARE,
        }
        .run(
            &device,
            &stream::<Want>(&device, &wants, 0),
            &[&stream::<Supply>(&device, &supplies, 1)],
        )?;
        let left = device.read(&cleared.supplies_left[0])?;
        let sold = (0..300).map(|row| 20 - left[2 * row]).collect::<Vec<_>>();
        assert!(sold[..100].iter().all(|&units| units == 20));
        assert!(sold[100..200].iter().all(|&units| units == 10));
        assert!(sold[200..].iter().all(|&units| units == 0));
        Ok(())
    }

    #[test]
    fn large_orders_spend_their_whole_budget_on_dearer_goods_on_gpu() -> Result<()> {
        let device = device(64)?;
        let supplies = [(10, 1), (40, 100_000)].map(|(price, amount)| SupplyHost {
            owner: u32::from(price > 10),
            price,
            rank: price,
            amount,
            ..seller(0, 0)
        });
        let wants = [WantHost {
            limit: 1 << 20,
            budget: 200_000,
            ..buyer(0, 0, 100, 20_000)
        }];
        let cleared = Ladder {
            levels: &[Level {
                places: Places::Spots { side: 1_000 },
                shortest_trip: 0,
            }],
            want_bits: 8,
            supply_bits: 8,
            wants: Sharing::ProRata,
            supplies: Sharing::CheapestFirst,
            prices: PriceOrder::CheapestFirst,
            fare: FARE,
        }
        .run(
            &device,
            &stream::<Want>(&device, &wants, 0),
            &[&stream::<Supply>(&device, &supplies, 1)],
        )?;
        let left = device.read(&cleared.supplies_left[0])?;
        assert_eq!([1 - left[0], 100_000 - left[2]], [1, 4_999]);
        Ok(())
    }

    #[test]
    fn limits_bind_only_the_seller_kinds_they_cover_on_gpu() -> Result<()> {
        let device = device(64)?;
        let sold = |kind: u32, x: u32| -> Result<u64> {
            let supplies = [SupplyHost {
                kind,
                price: 10,
                amount: 5,
                ..seller(0, x)
            }];
            let wants = [WantHost {
                access: 0b11 | Welcome::exempt(0b10),
                limit: 8,
                rate: 0,
                budget: 1_000,
                ..buyer(0, 0, 8, 5)
            }];
            let cleared = Ladder {
                levels: &[
                    Level {
                        places: Places::Spots { side: 1_000 },
                        shortest_trip: 0,
                    },
                    Level {
                        places: Places::Stalls {
                            side: 1_000,
                            rounds: 2,
                            choice: Choice::Nearest,
                        },
                        shortest_trip: 0,
                    },
                ],
                want_bits: 8,
                supply_bits: 8,
                wants: Sharing::ProRata,
                supplies: Sharing::CheapestFirst,
                prices: PriceOrder::CheapestFirst,
                fare: FARE,
            }
            .run(
                &device,
                &stream::<Want>(&device, &wants, 0),
                &[&stream::<Supply>(&device, &supplies, 1)],
            )?;
            Ok(5 - u64::from(device.read(&cleared.supplies_left[0])?[0]))
        };
        assert_eq!([sold(0, 0)?, sold(0, 20)?], [0, 0]);
        assert_eq!([sold(1, 0)?, sold(1, 20)?], [5, 5]);
        Ok(())
    }
}
