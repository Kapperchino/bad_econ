use super::climb::{Choosing, Grounds, PlaceRule};
use super::forecast::{Emptiness, Forecast, Listed, Listing};
use super::order::{Arranging, Keying, OrderKey, Ordering, Reordering};
use super::pool::{Census, ContributionHost, Pool, Service, Unspent};
use super::room::Room;
use super::square::{
    Allowance, Booking, Breadth, Goods, Route, Sellers, Square, Standing, Terms, Trader,
};
use super::terms::{Fare, PriceOrder, Sharing};
use super::trades::{Booked, Claimed, TradeBook};
use crate::{
    Ticks, record,
    stream::{Counts, FieldSpan, Part, Parts, Record, RecordLoad, StreamStore, Strip},
    system,
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    gpu::{device::WordRange, ledger::Scope, sightings::Site, tensor::word_slice},
    parallel::group::KeyGroups,
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{equal, zero},
    },
    system::{AsBufferArg, Binding, Config, Members, Program, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{
    cell::{OnceCell, RefCell},
    collections::BTreeSet,
    ops::Range,
    rc::Rc,
};

const PACKED: usize = 0;
const RANKED: usize = 1;
pub(super) const SLOTS: usize = 2;
const TRIAL_ROUNDS: usize = 3;
const PATIENT_ROUNDS: usize = 4;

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
    Spots { side: u32 },
    Areas { node_of: CubeTensor, nodes: usize },
    Stalls { side: u32, rounds: usize },
    Shelves { side: u32, rounds: usize },
    Circles { per_mille: usize },
    Lots { bits: u32 },
}

pub const LOT_BITS: u32 = 16;

struct PlaceOrder {
    key: OrderKey,
    bits: u32,
    areas: Option<CubeTensor>,
}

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
    fn grounds(&self, shortest_trip: u32) -> Grounds {
        match self {
            Self::Spots { side } => Grounds {
                place: PlaceRule::Spots,
                choosing: Choosing::Nearest,
                node_of: None,
                scale: *side,
                bits: 0,
                shortest_trip,
            },
            Self::Stalls { side, .. } => Grounds {
                place: PlaceRule::Stalls,
                choosing: Choosing::Nearest,
                node_of: None,
                scale: *side,
                bits: 0,
                shortest_trip,
            },
            Self::Shelves { side, .. } => Grounds {
                place: PlaceRule::Stalls,
                choosing: Choosing::Browsing,
                node_of: None,
                scale: *side,
                bits: 0,
                shortest_trip,
            },
            Self::Areas { node_of, nodes } => Grounds {
                place: PlaceRule::Areas,
                choosing: Choosing::Nearest,
                node_of: Some(node_of.clone()),
                scale: 0,
                bits: usize::BITS - nodes.leading_zeros(),
                shortest_trip,
            },
            Self::Circles { .. } => Grounds {
                place: PlaceRule::Lots,
                choosing: Choosing::Nearest,
                node_of: None,
                scale: LOT_BITS,
                bits: 0,
                shortest_trip,
            },
            Self::Lots { bits } => Grounds {
                place: PlaceRule::Lots,
                choosing: Choosing::Nearest,
                node_of: None,
                scale: LOT_BITS - bits,
                bits: *bits,
                shortest_trip,
            },
        }
    }

    fn order(&self) -> Option<PlaceOrder> {
        let home = FieldSpan::of::<supply::home>();
        let Grounds {
            node_of,
            scale,
            bits,
            ..
        } = self.grounds(0);
        let key = match self {
            Self::Areas { .. } => Some(OrderKey::Area { home }),
            Self::Lots { .. } | Self::Circles { .. } => Some(OrderKey::Lot { home, shift: scale }),
            Self::Spots { .. } | Self::Stalls { .. } | Self::Shelves { .. } => None,
        };
        key.map(|key| PlaceOrder {
            key,
            bits,
            areas: node_of,
        })
    }

    fn spots(side: u32) -> PlaceOrder {
        PlaceOrder {
            key: OrderKey::Spot {
                x: FieldSpan::of::<supply::x>(),
                y: FieldSpan::of::<supply::y>(),
                side,
            },
            bits: u64::BITS - u64::from(side).pow(2).leading_zeros(),
            areas: None,
        }
    }

    fn side(&self) -> Option<u32> {
        match self {
            Self::Spots { side } | Self::Stalls { side, .. } | Self::Shelves { side, .. } => {
                Some(*side)
            }
            _ => None,
        }
    }

    fn circle_bits(&self, sellers: usize) -> Option<u32> {
        match self {
            Self::Circles { per_mille } => Some(circle_bits(sellers * per_mille / 1_000, sellers)),
            _ => None,
        }
    }

    fn rounds(&self) -> usize {
        match self {
            Self::Stalls { rounds, .. } | Self::Shelves { rounds, .. } => *rounds,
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
        match self.places.circle_bits(sellers) {
            Some(bits) => [bits, 0]
                .map(|bits| Self {
                    places: Places::Lots { bits },
                    ..self.clone()
                })
                .into(),
            None => vec![self.clone()],
        }
    }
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

#[record]
pub struct Leaving {
    owners: u32,
    amounts: u32,
    rows: u32,
    target: u32,
}

impl LeavingHost {
    fn of(first: usize, queue: &Queue, stride: usize, amount: FieldSpan, target: usize) -> Self {
        Self {
            owners: first as u32 + queue.owner.start * stride as u32,
            amounts: first as u32 + amount.start * stride as u32,
            rows: queue.count as u32,
            target: target as u32,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct LeftInput {
    records: Words,
    by_owner: Words,
}

#[system(threads)]
fn list_left(input: Config<LeftInput>, part: Part<Leaving>, members: Members) {
    let mut input = input.value;
    let part = part.value;
    let words = comptime!(TICK_WORDS as u32);
    let row = members.item;
    let owner = input.records.get(part.owners + row);
    let left = input.records.amount(part.amounts + row * words);
    input.by_owner.set_amount(part.target + owner * words, left);
}

fn list_leaving(
    device: &Device,
    records: &CubeTensor,
    by_owner: &CubeTensor,
    leaving: &[LeavingHost],
) {
    let parts = Parts::<Leaving>::new(device, leaving);
    Program::over(device, leaving.len())
        .items(list_left, |part| leaving[part].rows as usize)
        .build()
        .run(
            device,
            &[
                parts.binding(),
                Binding::of::<LeftInput>(|| LeftInputLaunch {
                    records: records.buffer_arg(),
                    by_owner: by_owner.buffer_arg(),
                }),
            ],
        );
}

#[record]
pub struct Unmet {
    pub owner: u32,
    pub amount: Ticks,
    pub budget: Ticks,
}

#[record]
pub struct Remaining {
    wants: u32,
    stride: u32,
    rows: u32,
    flags: u32,
    unmet: u32,
}

#[derive(CubeType, CubeLaunch)]
struct UnmetInput {
    wants: Words,
    unmet: Words,
}

#[system(threads)]
fn list_unmet(input: Config<UnmetInput>, part: Part<Remaining>, members: Members) {
    let mut input = input.value;
    let part = part.value;
    let row = members.item;
    let want = Want::load(&input.wants.window(part.wants), part.stride, row);
    let unmet = Unmet {
        owner: want.owner,
        amount: want.amount,
        budget: want.budget,
    };
    let mut records = input.unmet.window(part.unmet);
    Unmet::store(&mut records, part.rows, row, unmet);
    input.unmet.set(part.flags + row, 1u32);
}

#[derive(Clone, Copy)]
struct Outstanding {
    first: usize,
    stride: usize,
    rows: usize,
}

struct Leftovers {
    wants: CubeTensor,
    outstanding: Vec<Outstanding>,
    unmet: OnceCell<Vec<StreamStore>>,
}

impl Leftovers {
    fn unmet(&self, device: &Device, place: usize) -> StreamStore {
        self.unmet.get_or_init(|| self.list(device))[place].clone()
    }

    fn list(&self, device: &Device) -> Vec<StreamStore> {
        let strip = Strip::new(
            device,
            self.outstanding
                .iter()
                .map(|left| stored::<Unmet>(left.rows)),
        );
        let lists = self
            .outstanding
            .iter()
            .enumerate()
            .map(|(place, left)| match left.rows {
                0 => StreamStore::vacant::<Unmet>(device),
                rows => StreamStore::over(strip.part(place), "unmet", Unmet::WORDS, rows, 0),
            })
            .collect::<Vec<_>>();
        let remaining = self
            .outstanding
            .iter()
            .zip(&lists)
            .enumerate()
            .filter(|(_, (left, _))| left.rows > 0)
            .map(|(place, (left, list))| RemainingHost {
                wants: left.first as u32,
                stride: left.stride as u32,
                rows: left.rows as u32,
                flags: strip.start(place) as u32,
                unmet: (strip.start(place) + list.records_start()) as u32,
            })
            .collect::<Vec<_>>();
        let parts = Parts::<Remaining>::new(device, &remaining);
        Program::over(device, remaining.len())
            .items(list_unmet, |part| remaining[part].rows as usize)
            .build()
            .run(
                device,
                &[
                    parts.binding(),
                    Binding::of::<UnmetInput>(|| UnmetInputLaunch {
                        wants: self.wants.buffer_arg(),
                        unmet: strip.words.buffer_arg(),
                    }),
                ],
            );
        lists
    }
}

struct Placed {
    store: StreamStore,
    first: usize,
    listed: Listed,
}

impl Placed {
    fn of<R: Record>(strip: &Strip, place: usize, listed: Listed) -> Self {
        let store = StreamStore::over(strip.part(place), "ranked", R::WORDS, listed.room, RANKED);
        Self {
            listed,
            first: strip.start(place) + store.records_start(),
            store,
        }
    }
}

struct Queue {
    rows: Option<Placed>,
    count: usize,
    owners: usize,
    owner: FieldSpan,
}

#[derive(Clone)]
struct Tallied {
    strip: Strip,
    parts: Vec<Option<usize>>,
}

impl Tallied {
    fn span(&self, places: Range<usize>) -> Self {
        Self {
            strip: self.strip.clone(),
            parts: self.parts[places].to_vec(),
        }
    }

    fn counts(&self, place: usize) -> Option<Counts> {
        self.parts[place].map(|part| Counts::part(&self.strip, part))
    }

    fn word(&self, place: usize) -> Option<usize> {
        self.parts[place].map(|part| self.strip.start(part) + Counts::count_word(PACKED))
    }
}

#[derive(Clone)]
struct Tallies {
    wanted: Tallied,
    stocked: Tallied,
}

impl Tallies {
    fn span(&self, stands: Range<usize>, stocks: Range<usize>) -> Self {
        Self {
            wanted: self.wanted.span(stands),
            stocked: self.stocked.span(stocks),
        }
    }

    fn census(&self) -> Census<'_> {
        Census {
            wanted: &self.wanted.strip.words,
            stocked: &self.stocked.strip.words,
        }
    }
}

struct Emitted<'a> {
    stream: &'a StreamStore,
    ordering: &'a Ordering,
    listed: Listed,
}

impl Emitted<'_> {
    fn rank_all<R: Record>(
        device: &Device,
        emitted: impl Iterator<Item = Self>,
        strip: &Strip,
        rank: FieldSpan,
        rank_bits: u32,
    ) -> Tallied {
        let emitted = emitted.collect::<Vec<_>>();
        let listed = emitted
            .iter()
            .enumerate()
            .filter(|(_, emitted)| emitted.listed.room > 0)
            .collect::<Vec<_>>();
        let sizes = || listed.iter().map(|(_, emitted)| emitted.listed.room);
        let tallies = Counts::unset_strip(device, SLOTS, listed.len());
        let counts = (0..listed.len())
            .map(|part| Counts::part(&tallies, part))
            .collect::<Vec<_>>();
        let packed = StreamStore::strip::<R>(device, "packed", sizes(), PACKED)
            .into_iter()
            .map(StreamStore::interleaved)
            .collect::<Vec<_>>();
        let ranked = listed
            .iter()
            .map(|(place, emitted)| Placed::of::<R>(strip, *place, emitted.listed).store)
            .collect::<Vec<_>>();
        let reorderings = listed
            .iter()
            .zip(&counts)
            .zip(&packed)
            .map(|(((_, emitted), counts), packed)| Reordering {
                rows: emitted.listed.rows(),
                counts,
                ordering: emitted.ordering,
                source: emitted.stream,
                target: packed,
            })
            .collect::<Vec<_>>();
        Reordering::all::<R>(device, &reorderings);
        let arrangings = counts
            .iter()
            .zip(listed.iter().zip(packed.iter().zip(&ranked)))
            .map(|(counts, ((_, emitted), (packed, ranked)))| Arranging {
                rows: emitted.listed.rows(),
                counts,
                read: counts,
                source: packed,
                target: ranked,
                key: OrderKey::Field(rank),
                key_bits: rank_bits,
                items: packed.capacity,
            })
            .collect::<Vec<_>>();
        Arranging::all::<R>(device, &arrangings);
        Tallied {
            strip: tallies,
            parts: (0..emitted.len())
                .map(|place| listed.iter().position(|(listed, _)| *listed == place))
                .collect(),
        }
    }
}

impl Queue {
    fn new<R: Record>(
        emitted: &StreamStore,
        listed: Listed,
        strip: (&Strip, usize),
        owner: FieldSpan,
    ) -> Self {
        let (strip, place) = strip;
        Self {
            rows: (listed.room > 0).then(|| Placed::of::<R>(strip, place, listed)),
            count: listed.room,
            owners: emitted.capacity,
            owner,
        }
    }

    fn left(&self, device: &Device, amount: FieldSpan) -> CubeTensor {
        let by_owner = device.empty(self.owners * TICK_WORDS);
        device.clear(&by_owner);
        self.rows.iter().for_each(|rows| {
            let leaving = LeavingHost::of(0, self, rows.store.capacity, amount, 0);
            list_leaving(device, &rows.store.records(), &by_owner, &[leaving]);
        });
        by_owner
    }
}

pub struct Rung {
    pub turn: Turn,
    pub trades: Range<usize>,
}

pub struct Cleared {
    trades: Option<Booked>,
    pub rungs: Vec<Rung>,
    wants: Queue,
    supplies: Vec<Queue>,
    place: usize,
    leftovers: Rc<Leftovers>,
}

impl Cleared {
    pub fn booked(&self) -> Option<&Booked> {
        self.trades.as_ref()
    }

    pub fn for_buyers(self, buyers: usize) -> Purchases {
        Purchases {
            trades: self.trades,
            buyers,
        }
    }

    pub fn wants_left(&self, device: &Device) -> CubeTensor {
        self.wants.left(device, FieldSpan::of::<want::amount>())
    }

    pub fn budgets_left(&self, device: &Device) -> CubeTensor {
        self.wants.left(device, FieldSpan::of::<want::budget>())
    }

    pub fn unmet(&self, device: &Device) -> StreamStore {
        self.leftovers.unmet(device, self.place)
    }

    pub fn keep_unmet(&self, device: &Device, wants: &StreamStore) {
        dispatch(
            device,
            keep_remainders,
            Tiling::items(wants.capacity),
            RemainderInputLaunch {
                left: self.wants_left(device).buffer_arg(),
                flags: wants.flags().buffer_arg(),
                records: wants.records().buffer_arg(),
                rows: wants.capacity as u32,
            },
        );
    }

    pub fn supplies_left(&self, device: &Device, class: usize) -> CubeTensor {
        self.supplies[class].left(device, FieldSpan::of::<supply::amount>())
    }

    pub fn by_claim(&self, device: &Device, claims: usize) -> Option<TradeBook> {
        TradeBook::by_claim(device, &self.trades, claims)
    }

    pub fn claimed(&self, claims: usize) -> Claimed<'_> {
        Claimed {
            parts: self.trades.iter().collect(),
            claims,
        }
    }
}

#[must_use]
pub struct Purchases {
    trades: Option<Booked>,
    buyers: usize,
}

impl Purchases {
    #[cfg(test)]
    pub(crate) fn fixture(rows: StreamStore, buyers: usize) -> Self {
        Self {
            trades: Some(Booked {
                count: rows.capacity,
                rows,
            }),
            buyers,
        }
    }

    pub fn sort(device: &Device, purchases: Vec<Self>) -> Vec<MatchedTrades> {
        let claimed = purchases
            .iter()
            .map(|purchase| Claimed {
                parts: purchase.trades.iter().collect(),
                claims: purchase.buyers,
            })
            .collect::<Vec<_>>();
        TradeBook::lists(device, &claimed)
            .into_iter()
            .zip(purchases)
            .map(|(rows, purchase)| MatchedTrades {
                rows,
                buyers: purchase.buyers,
            })
            .collect()
    }
}

#[must_use]
pub struct MatchedTrades {
    rows: StreamStore,
    pub(crate) buyers: usize,
}

impl MatchedTrades {
    pub fn is_empty(&self) -> bool {
        self.rows.capacity == 0
    }

    pub(crate) fn rows(&self) -> StreamStore {
        self.rows.clone()
    }
}

#[derive(CubeType, CubeLaunch)]
struct RemainderInput {
    left: Words,
    flags: Words,
    records: Words,
    rows: u32,
}

#[system(threads)]
fn keep_remainders(input: Config<RemainderInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows && input.flags.get(row) != 0 {
        let mut want = Want::load(&input.records, input.rows, row);
        let left = input.left.amount(want.owner * comptime!(TICK_WORDS as u32));
        want.amount = left;
        Want::store(&mut input.records, input.rows, row, want);
        input.flags.set(row, u32::cast_from(!equal(left, zero())));
    }
}

pub struct Stand<'a> {
    pub wants: &'a StreamStore,
    pub supplies: Vec<&'a StreamStore>,
}

impl Stand<'_> {
    fn streams(&self) -> impl Iterator<Item = &StreamStore> {
        std::iter::once(self.wants).chain(self.supplies.iter().copied())
    }

    fn listings(&self) -> Vec<Listing> {
        let supplied = match self.supplies.len() {
            ..=1 => Emptiness::Rare,
            _ => Emptiness::Usual,
        };
        std::iter::once(Emptiness::Rare)
            .chain(std::iter::repeat(supplied))
            .zip(self.streams())
            .map(|(emptiness, stream)| Listing {
                capacity: stream.capacity,
                emptiness,
            })
            .collect()
    }
}

struct SavedRoom<'a> {
    room: &'a Room,
    saved: CubeTensor,
}

impl<'a> SavedRoom<'a> {
    fn all(device: &Device, bazaars: &[Bazaar<'a>]) -> Vec<Self> {
        bazaars
            .iter()
            .filter_map(|bazaar| bazaar.pool)
            .map(|pool| Self {
                room: pool.room,
                saved: pool.room.saved(device),
            })
            .collect()
    }

    fn restore(&self, device: &Device) {
        self.room.restore(device, &self.saved);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    Held,
    Crowded,
}

type Marks = Vec<Vec<Vec<usize>>>;

struct Trial<'a> {
    opened: Vec<Opened<'a>>,
    lists: Vec<Listed>,
    counts: Vec<usize>,
    marks: Vec<Marks>,
}

impl<'a> Trial<'a> {
    fn counted(
        device: &'a Device,
        bazaars: &[Bazaar<'a>],
        listed: &[Ordering],
        counts: Vec<usize>,
        allowance: Allowance,
    ) -> Result<Self> {
        let lists = counts
            .iter()
            .copied()
            .map(Listed::exactly)
            .collect::<Vec<_>>();
        let opened = Self::open(device, bazaars, listed, &lists, allowance);
        let states = device.read_batch(Opened::tracked(&opened))?;
        Ok(Self {
            marks: Opened::marked(&opened, states),
            counts,
            opened,
            lists,
        })
    }

    fn open(
        device: &'a Device,
        bazaars: &[Bazaar<'a>],
        listed: &[Ordering],
        lists: &[Listed],
        allowance: Allowance,
    ) -> Vec<Opened<'a>> {
        let opened = bazaars
            .iter()
            .scan(0, |next, bazaar| {
                let first = *next;
                *next += bazaar.lists();
                Some(bazaar.open(device, first, listed, lists, allowance))
            })
            .collect::<Vec<_>>();
        Opened::visit_all(device, &opened, Opened::trial);
        opened
    }

    fn forecast(
        device: &'a Device,
        bazaars: &[Bazaar<'a>],
        listed: &[Ordering],
        lists: Vec<Listed>,
        allowance: Allowance,
    ) -> Result<Self> {
        let opened = Self::open(device, bazaars, listed, &lists, allowance);
        let counted = listed.iter().map(Ordering::counted);
        let mut counts = device.read_batch(counted.chain(Opened::tracked(&opened)))?;
        let states = counts.split_off(listed.len());
        Ok(Self {
            marks: Opened::marked(&opened, states),
            counts: counts.iter().map(|count| count[0] as usize).collect(),
            opened,
            lists,
        })
    }

    fn fit(&self) -> Fit {
        let mut rows = self.lists.iter().zip(&self.counts);
        let mut opened = self.opened.iter();
        match rows.all(|(listed, &count)| listed.holds(count))
            && opened.all(|opened| opened.expects(&self.lists, &self.counts))
        {
            true => Fit::Held,
            false => Fit::Crowded,
        }
    }

    fn finish(self, device: &Device) -> Result<Finished<'a>> {
        let outlooks = self
            .opened
            .iter()
            .zip(&self.marks)
            .map(|(opened, marks)| opened.outlook(marks))
            .collect::<Vec<_>>();
        let marks = match outlooks.contains(&Outlook::Trading) {
            true => {
                Opened::visit_all(device, &self.opened, Opened::rest);
                let states = device.read_batch(Opened::tracked(&self.opened))?;
                Opened::marked(&self.opened, states)
            }
            false => self.marks,
        };
        Ok(Finished {
            opened: self.opened,
            counts: self.counts,
            marks,
            outlooks,
        })
    }
}

struct Finished<'a> {
    opened: Vec<Opened<'a>>,
    counts: Vec<usize>,
    marks: Vec<Marks>,
    outlooks: Vec<Outlook>,
}

impl Finished<'_> {
    fn fit(&self) -> Fit {
        let mut opened = self.opened.iter().zip(&self.marks);
        match opened.all(|(opened, marks)| opened.holds(marks)) {
            true => Fit::Held,
            false => Fit::Crowded,
        }
    }

    fn close(self) -> Vec<Vec<Cleared>> {
        self.opened
            .into_iter()
            .zip(self.marks)
            .zip(self.outlooks)
            .map(|((opened, marks), outlook)| opened.close(&self.counts, &marks, outlook))
            .collect()
    }
}

struct Tour {
    level: usize,
    round: usize,
    rung: usize,
}

struct Fair {
    routes: Vec<Route>,
    counted: usize,
    stocked: Vec<usize>,
    wants: Queue,
    supplies: Vec<Queue>,
    sellers: Vec<(usize, Sellers)>,
    grounds: Vec<Grounds>,
}

impl Fair {
    fn trader(&self) -> Option<Trader<'_>> {
        self.wants
            .rows
            .as_ref()
            .filter(|_| !self.sellers.is_empty())
            .map(|wants| Trader {
                first: wants.first,
                buyers: wants.listed,
                counted: self.counted,
                sellers: self.sellers.iter().map(|(_, sellers)| sellers).collect(),
                routes: &self.routes,
                grounds: &self.grounds,
            })
    }

    fn contribution(
        &self,
        stand: usize,
        base: usize,
        running: Service,
    ) -> Option<ContributionHost> {
        self.wants.rows.as_ref().map(|wants| ContributionHost {
            wants: (base + wants.first) as u32,
            rows: wants.store.capacity as u32,
            stand: stand as u32,
            seeks: match (self.trader(), running) {
                (Some(_), Service::Open) => 1,
                _ => 0,
            },
            counted: self.counted as u32,
            stocked: self.stocked.first().copied().unwrap_or(0) as u32,
            classes: self.stocked.len() as u32,
        })
    }

    fn outstanding(&self, base: usize) -> Outstanding {
        self.wants.rows.as_ref().map_or(
            Outstanding {
                first: base,
                stride: 0,
                rows: 0,
            },
            |rows| Outstanding {
                first: base + rows.first,
                stride: rows.store.capacity,
                rows: self.wants.count,
            },
        )
    }

    fn counted(self, counts: &[usize]) -> Self {
        Self {
            wants: Queue {
                count: counts[0],
                ..self.wants
            },
            supplies: self
                .supplies
                .into_iter()
                .zip(&counts[1..])
                .map(|(supplies, &count)| Queue { count, ..supplies })
                .collect(),
            ..self
        }
    }

    fn close(
        self,
        tours: &[Tour],
        marks: &[usize],
        book: Option<StreamStore>,
        place: usize,
        leftovers: Rc<Leftovers>,
    ) -> Cleared {
        let count = marks.last().copied().unwrap_or(0);
        let classes = self
            .sellers
            .iter()
            .map(|&(class, _)| class)
            .collect::<Vec<_>>();
        let rungs = tours
            .iter()
            .flat_map(|tour| {
                classes.iter().map(|&class| Turn {
                    level: tour.level,
                    round: tour.round,
                    class,
                })
            })
            .zip(std::iter::once(0).chain(marks.iter().copied()).zip(marks))
            .map(|(turn, (first, &past))| Rung {
                turn,
                trades: first..past,
            })
            .collect();
        Cleared {
            trades: book
                .filter(|_| count > 0)
                .map(|rows| Booked { rows, count }),
            rungs,
            wants: self.wants,
            supplies: self.supplies,
            place,
            leftovers,
        }
    }
}

pub struct Bazaar<'a> {
    pub ladder: &'a Ladder<'a>,
    pub stands: &'a [Stand<'a>],
    pub pool: Option<&'a Pool<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Outlook {
    Settled,
    Trading,
}

struct Opened<'a> {
    ladder: &'a Ladder<'a>,
    pool: Option<&'a Pool<'a>>,
    lists: Vec<Range<usize>>,
    tours: Vec<Tour>,
    rows: Vec<Row<'a>>,
    goods: Shelving,
}

struct Shelving {
    wanted: Strip,
    stocked: Strip,
    arranged: Strip,
    tallies: Tallies,
}

impl Shelving {
    fn span(&self, stands: Range<usize>, stocks: Range<usize>) -> Self {
        Self {
            wanted: self.wanted.span(stands.clone()),
            stocked: self.stocked.span(stocks.clone()),
            arranged: self.arranged.span(stocks.clone()),
            tallies: self.tallies.span(stands, stocks),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RowBase {
    wants: usize,
    supplies: usize,
}

struct Kind {
    tier: u32,
    routes: Vec<Route>,
    stands: Vec<usize>,
}

impl Kind {
    fn takes(&self, other: &Self) -> bool {
        let mut routes = self.routes.iter().zip(&other.routes);
        self.tier == other.tier
            && self.routes.len() == other.routes.len()
            && routes.all(|(known, route)| known.joins(*route))
    }

    fn join(&mut self, other: Self) {
        self.routes
            .iter_mut()
            .zip(other.routes)
            .for_each(|(known, route)| *known = known.widest(route));
        self.stands.extend(other.stands);
    }

    fn sort_all(kinds: impl Iterator<Item = Self>) -> Vec<Self> {
        kinds.fold(Vec::new(), |mut known, kind| {
            match known
                .iter_mut()
                .find(|known: &&mut Self| known.takes(&kind))
            {
                Some(known) => known.join(kind),
                None => known.push(kind),
            }
            known
        })
    }
}

struct Row<'a> {
    start: usize,
    base: RowBase,
    places: Vec<usize>,
    fairs: Vec<Fair>,
    classes: usize,
    square: Option<Square<'a>>,
}

impl<'a> Bazaar<'a> {
    #[track_caller]
    pub fn clear_all(device: &Device, bazaars: &[Self]) -> Result<Vec<Vec<Cleared>>> {
        Self::clear_within(device, bazaars, Allowance::LIKELY)
    }

    #[track_caller]
    fn clear_within(
        device: &Device,
        bazaars: &[Self],
        allowance: Allowance,
    ) -> Result<Vec<Vec<Cleared>>> {
        let stands = || bazaars.iter().flat_map(|bazaar| bazaar.stands);
        let listings = stands().flat_map(Stand::listings).collect::<Vec<_>>();
        let site = Site::here(listings.len());
        let listed = Ordering::emitted(device, stands().flat_map(Stand::streams));
        let rooms = SavedRoom::all(device, bazaars);
        let restore = || rooms.iter().for_each(|saved| saved.restore(device));
        let forecast = match bazaars {
            [_, _, ..] => Forecast::Unknown,
            _ => Forecast::of(&device.sightings.recent(site), &listings),
        };
        let trial = match forecast {
            Forecast::Unknown => Trial::counted(
                device,
                bazaars,
                &listed,
                Ordering::counts(device, &listed)?,
                allowance,
            )?,
            Forecast::Expected(lists) => {
                let trial = Trial::forecast(device, bazaars, &listed, lists, allowance)?;
                match trial.fit() {
                    Fit::Held => trial,
                    Fit::Crowded => {
                        restore();
                        Trial::counted(device, bazaars, &listed, trial.counts, allowance)?
                    }
                }
            }
        };
        device.sightings.note(site, trial.counts.clone());
        let finished = trial.finish(device)?;
        let finished = match finished.fit() {
            Fit::Held => finished,
            Fit::Crowded => {
                let Finished { counts, .. } = finished;
                restore();
                Trial::counted(device, bazaars, &listed, counts, Allowance::EVERY)?
                    .finish(device)?
            }
        };
        Ok(finished.close())
    }

    fn lists(&self) -> usize {
        self.stands
            .iter()
            .map(|stand| 1 + stand.supplies.len())
            .sum()
    }

    fn open<'d>(
        &self,
        device: &'d Device,
        first: usize,
        listed: &[Ordering],
        lists: &[Listed],
        allowance: Allowance,
    ) -> Opened<'d>
    where
        'a: 'd,
    {
        let tours = self.ladder.tours();
        let places = self
            .stands
            .iter()
            .scan(first, |next, stand| {
                let first = *next;
                *next += 1 + stand.supplies.len();
                Some(first..*next)
            })
            .collect::<Vec<_>>();
        let room = |list: usize| lists[list].room;
        let kinds = Kind::sort_all(places.iter().enumerate().map(|(place, list)| Kind {
            tier: self.pool.map_or(0, |pool| pool.tiers[place]),
            routes: Route::all(lists[list.start], &lists[list.start + 1..list.end]),
            stands: vec![place],
        }));
        let seated = || kinds.iter().flat_map(|kind| &kind.stands);
        let stocks = || seated().flat_map(|&place| places[place].clone().skip(1));
        let levels = tours.last().map_or(0, |tour| tour.level + 1);
        let wanted = Strip::new(
            device,
            seated().map(|&place| stored::<Want>(room(places[place].start))),
        );
        let stocked = Strip::new(device, stocks().map(|list| stored::<Supply>(room(list))));
        let arranged = Strip::new(
            device,
            kinds.iter().flat_map(|kind| {
                kind.stands.iter().flat_map(|&place| {
                    let stocks = places[place].clone().skip(1).map(|list| lists[list]);
                    arranged(device, stocks, &kind.routes, levels)
                })
            }),
        );
        let emitted = |stream: &'a StreamStore, list: usize| Emitted {
            stream,
            ordering: &listed[list],
            listed: lists[list],
        };
        let wants_tallied = Emitted::rank_all::<Want>(
            device,
            seated().map(|&place| emitted(self.stands[place].wants, places[place].start)),
            &wanted,
            FieldSpan::of::<want::rank>(),
            self.ladder.want_bits,
        );
        let stock_tallied = Emitted::rank_all::<Supply>(
            device,
            seated().flat_map(|&place| {
                self.stands[place]
                    .supplies
                    .iter()
                    .zip(places[place].clone().skip(1))
                    .map(|(stream, list)| emitted(stream, list))
            }),
            &stocked,
            FieldSpan::of::<supply::rank>(),
            self.ladder.supply_bits,
        );
        let goods = Shelving {
            wanted,
            stocked,
            arranged,
            tallies: Tallies {
                wanted: wants_tallied,
                stocked: stock_tallied,
            },
        };
        let rows = kinds
            .into_iter()
            .scan((0, 0), |(stand, stock), kind| {
                let Kind {
                    tier,
                    routes,
                    stands,
                } = kind;
                let lists = stands
                    .iter()
                    .flat_map(|&place| places[place].clone())
                    .map(|list| lists[list])
                    .collect::<Vec<_>>();
                let first = (*stand, *stock);
                *stand += stands.len();
                *stock += lists.len() - stands.len();
                let shelves = goods.span(first.0..*stand, first.1..*stock);
                Some(Row {
                    start: tier as usize * self.ladder.patience(),
                    base: RowBase {
                        wants: goods.wanted.start(first.0),
                        supplies: goods.stocked.start(first.1),
                    },
                    ..self.row(
                        device,
                        stands,
                        &lists,
                        shelves,
                        &routes,
                        Booking {
                            rungs: tours.len(),
                            allowance,
                        },
                    )
                })
            })
            .collect();
        Opened {
            ladder: self.ladder,
            pool: self.pool,
            lists: places,
            tours,
            rows,
            goods,
        }
    }

    fn row<'d>(
        &self,
        device: &'d Device,
        places: Vec<usize>,
        lists: &[Listed],
        shelves: Shelving,
        routes: &[Route],
        booking: Booking,
    ) -> Row<'d> {
        let ladder = self.ladder;
        let stands = places
            .iter()
            .map(|&place| &self.stands[place])
            .collect::<Vec<_>>();
        let (fairs, goods) = ladder.open(device, &stands, lists, routes, shelves);
        let traders = fairs.iter().filter_map(Fair::trader).collect::<Vec<_>>();
        let square = (!traders.is_empty()).then(|| {
            Square::new(
                device,
                goods,
                &traders,
                booking,
                Terms {
                    wants: ladder.wants,
                    supplies: ladder.supplies,
                    prices: ladder.prices,
                    fare: ladder.fare,
                },
            )
        });
        Row {
            start: 0,
            base: RowBase::default(),
            places,
            fairs,
            classes: routes.len(),
            square,
        }
    }
}

impl Opened<'_> {
    fn tried(&self) -> usize {
        match self.pool.map_or(1, Pool::turns) {
            1 => self.ladder.trial(&self.tours),
            _ => self.tours.len(),
        }
    }

    fn last_start(&self) -> usize {
        self.rows.iter().map(|row| row.start).max().unwrap_or(0)
    }

    fn trial(&self) -> Range<usize> {
        0..self.last_start() + self.tried()
    }

    fn rest(&self) -> Range<usize> {
        self.last_start() + self.tried()..self.last_start() + self.tours.len()
    }

    fn visit_all(device: &Device, opened: &[Self], planned: impl Fn(&Self) -> Range<usize>) {
        let longest = opened
            .iter()
            .map(|opened| planned(opened).end)
            .max()
            .unwrap_or(0);
        (0..longest).for_each(|stop| {
            let visited = opened
                .iter()
                .filter(|opened| planned(opened).contains(&stop))
                .collect::<Vec<_>>();
            device.within(
                Scope::Round,
                || Self::round(&visited, stop),
                || visited.iter().for_each(|opened| opened.visit(device, stop)),
            );
        });
    }

    fn round(visited: &[&Self], stop: usize) -> String {
        let levels = visited
            .iter()
            .flat_map(|opened| opened.climbing(stop))
            .map(|(_, tour)| tour.level + 1)
            .collect::<BTreeSet<_>>();
        let levels = levels.iter().map(usize::to_string).collect::<Vec<_>>();
        format!("round {} at level {}", stop + 1, levels.join(", "))
    }

    fn climbing(&self, stop: usize) -> impl Iterator<Item = (&Row<'_>, &Tour)> {
        self.rows
            .iter()
            .filter_map(move |row| Some((row, self.tours.get(stop.checked_sub(row.start)?)?)))
    }

    fn visit(&self, device: &Device, stop: usize) {
        self.share_again(device, stop);
        self.climbing(stop).for_each(|(row, tour)| row.climb(tour));
    }

    fn share_again(&self, device: &Device, stop: usize) {
        self.pool
            .filter(|_| self.rows.iter().any(|row| row.square.is_some()))
            .filter(|pool| self.shares_at(pool).contains(&stop))
            .iter()
            .for_each(|pool| {
                let turn = (stop / self.ladder.patience()).min(pool.turns() - 1);
                let opened = pool.opened(turn + 1);
                self.share_purses(device, pool, opened, stop);
                self.share_room(device, pool, opened);
            });
    }

    fn shares_at(&self, pool: &Pool<'_>) -> Vec<usize> {
        let patience = self.ladder.patience();
        (1..pool.turns())
            .map(|turn| turn * patience)
            .chain([self.ladder.encore() + (pool.turns() - 1) * patience])
            .collect()
    }

    fn share_purses(&self, device: &Device, pool: &Pool<'_>, opened: usize, stop: usize) {
        let contributions = self
            .rows
            .iter()
            .flat_map(|row| {
                let running = match pool.unspent {
                    Unspent::Kept => Service::Open,
                    Unspent::PassedOn => row.service(stop, self.tours.len()),
                };
                row.places
                    .iter()
                    .zip(&row.fairs)
                    .filter_map(move |(&stand, fair)| {
                        fair.contribution(stand, row.base.wants, running)
                    })
            })
            .collect::<Vec<_>>();
        pool.share_again(
            device,
            opened,
            &self.goods.wanted.words,
            self.goods.tallies.census(),
            &contributions,
        );
    }

    fn share_room(&self, device: &Device, pool: &Pool<'_>, opened: usize) {
        let shelves = self
            .rows
            .iter()
            .flat_map(|row| {
                row.places
                    .iter()
                    .zip(&row.fairs)
                    .map(move |(&stand, fair)| (row.base.supplies, stand, fair))
            })
            .filter_map(|(base, stand, fair)| {
                let rows = fair.supplies[0].rows.as_ref()?;
                let counted = *fair.stocked.first()?;
                Some(
                    pool.room
                        .stocking(stand, base + rows.first, rows.store.capacity, counted),
                )
            })
            .collect::<Vec<_>>();
        pool.room.share_again(
            device,
            opened,
            &self.goods.stocked.words,
            self.goods.tallies.census(),
            &shelves,
        );
    }

    fn tracked(opened: &[Self]) -> impl Iterator<Item = WordRange<'_>> {
        opened
            .iter()
            .flat_map(|opened| &opened.rows)
            .filter_map(|row| row.square.as_ref())
            .map(Square::tracked)
    }

    fn marked(opened: &[Self], states: Vec<Vec<u32>>) -> Vec<Marks> {
        let mut states = states.into_iter();
        opened
            .iter()
            .map(|opened| {
                opened
                    .rows
                    .iter()
                    .map(|row| {
                        row.square.as_ref().map_or_else(Vec::new, |square| {
                            square.marks(&states.next().unwrap_or_default())
                        })
                    })
                    .collect()
            })
            .collect()
    }

    fn expects(&self, lists: &[Listed], counts: &[usize]) -> bool {
        self.lists.iter().all(|list| {
            let supplies = list.start + 1..list.end;
            let expected = lists[supplies.clone()].iter().map(|listed| listed.expected);
            self.ladder.circles(expected.sum())
                == self.ladder.circles(counts[supplies].iter().sum())
        })
    }

    fn holds(&self, marks: &[Vec<Vec<usize>>]) -> bool {
        let mut squares = self
            .rows
            .iter()
            .zip(marks)
            .filter_map(|(row, marks)| row.square.as_ref().map(|square| (square, marks)));
        squares.all(|(square, marks)| square.holds(marks))
    }

    fn outlook(&self, marks: &[Vec<Vec<usize>>]) -> Outlook {
        let tried = self.tried();
        let lasting = tried < self.tours.len()
            && marks.iter().zip(&self.rows).any(|(marks, row)| {
                marks.iter().any(|marks| {
                    marks[tried * row.classes - 1] > marks[(tried - 1) * row.classes - 1]
                })
            });
        match lasting {
            true => Outlook::Trading,
            false => Outlook::Settled,
        }
    }

    fn leftovers(&self) -> Leftovers {
        let mut outstanding = self
            .rows
            .iter()
            .flat_map(|row| {
                row.places
                    .iter()
                    .zip(&row.fairs)
                    .map(|(&place, fair)| (place, fair.outstanding(row.base.wants)))
            })
            .collect::<Vec<_>>();
        outstanding.sort_unstable_by_key(|&(place, _)| place);
        Leftovers {
            wants: self.goods.wanted.words.clone(),
            outstanding: outstanding.into_iter().map(|(_, left)| left).collect(),
            unmet: OnceCell::new(),
        }
    }

    fn counted(self, counts: &[usize]) -> Self {
        let lists = &self.lists;
        Self {
            rows: self
                .rows
                .into_iter()
                .map(|row| row.counted(lists, counts))
                .collect(),
            ..self
        }
    }

    fn close(self, counts: &[usize], marks: &[Vec<Vec<usize>>], outlook: Outlook) -> Vec<Cleared> {
        let toured = match outlook {
            Outlook::Trading => self.tours.len(),
            Outlook::Settled => self.tried(),
        };
        let opened = self.counted(counts);
        let leftovers = Rc::new(opened.leftovers());
        let tours = &opened.tours;
        let mut cleared = opened
            .rows
            .into_iter()
            .zip(marks)
            .flat_map(|(row, marks)| row.close(tours, marks, toured, &leftovers))
            .collect::<Vec<_>>();
        cleared.sort_by_key(|cleared| cleared.place);
        cleared
    }
}

impl Row<'_> {
    fn counted(self, lists: &[Range<usize>], counts: &[usize]) -> Self {
        Self {
            fairs: self
                .places
                .iter()
                .zip(self.fairs)
                .map(|(&place, fair)| fair.counted(&counts[lists[place].clone()]))
                .collect(),
            ..self
        }
    }

    fn service(&self, stop: usize, tours: usize) -> Service {
        match stop < self.start + tours {
            true => Service::Open,
            false => Service::Closed,
        }
    }

    fn climb(&self, tour: &Tour) {
        let leader = self.fairs.iter().find_map(Fair::trader);
        self.square.iter().zip(leader).for_each(|(square, leader)| {
            (0..self.classes).for_each(|class| {
                square.climb(
                    &leader.grounds[tour.level],
                    Standing {
                        level: tour.level,
                        class,
                        round: tour.round,
                        rung: tour.rung,
                    },
                );
            });
        });
    }

    fn close(
        self,
        tours: &[Tour],
        marks: &[Vec<usize>],
        toured: usize,
        leftovers: &Rc<Leftovers>,
    ) -> Vec<Cleared> {
        let mut marks = marks.iter().map(|marks| &marks[..toured * self.classes]);
        let mut books = self.square.map_or_else(Vec::new, Square::books).into_iter();
        self.places
            .into_iter()
            .zip(self.fairs)
            .map(|(place, fair)| match fair.trader() {
                Some(_) => fair.close(
                    tours,
                    marks.next().unwrap_or_default(),
                    books.next(),
                    place,
                    leftovers.clone(),
                ),
                None => fair.close(&[], &[], None, place, leftovers.clone()),
            })
            .collect()
    }
}

impl<'a> Ladder<'a> {
    #[track_caller]
    pub fn run(
        self,
        device: &Device,
        wants: &'a StreamStore,
        supplies: &[&'a StreamStore],
    ) -> Result<Cleared> {
        let stand = Stand {
            wants,
            supplies: supplies.to_vec(),
        };
        self.clear_together(device, &[stand], None)?
            .pop()
            .context("the only stand clears")
    }

    #[track_caller]
    pub fn clear_together(
        &self,
        device: &Device,
        stands: &[Stand<'_>],
        pool: Option<&Pool<'_>>,
    ) -> Result<Vec<Cleared>> {
        let bazaar = Bazaar {
            ladder: self,
            stands,
            pool,
        };
        Bazaar::clear_all(device, &[bazaar])?
            .pop()
            .context("the only bazaar clears")
    }

    fn open(
        &self,
        device: &Device,
        stands: &[&Stand<'_>],
        lists: &[Listed],
        routes: &[Route],
        shelves: Shelving,
    ) -> (Vec<Fair>, Goods) {
        let rows = stands
            .iter()
            .scan(0, |next, stand| {
                let first = *next;
                *next += 1 + stand.supplies.len();
                Some(first..*next)
            })
            .collect::<Vec<_>>();
        let Shelving {
            wanted,
            stocked,
            arranged: orders,
            tallies: tallied,
        } = shelves;
        let selling = rows.iter().map(|rows| rows.len() - 1).sum::<usize>();
        let mut stalls = 0..selling;
        let areas = device.blank();
        let laid = RefCell::new(Vec::new());
        let fairs = stands
            .iter()
            .enumerate()
            .map(|(place, stand)| {
                let row = rows[place].start;
                let wants = Queue::new::<Want>(
                    stand.wants,
                    lists[row],
                    (&wanted, place),
                    FieldSpan::of::<want::owner>(),
                );
                let places = stalls
                    .by_ref()
                    .take(stand.supplies.len())
                    .collect::<Vec<_>>();
                let supplies = stand
                    .supplies
                    .iter()
                    .zip(row + 1..)
                    .zip(&places)
                    .map(|((emitted, row), &place)| {
                        Queue::new::<Supply>(
                            emitted,
                            lists[row],
                            (&stocked, place),
                            FieldSpan::of::<supply::owner>(),
                        )
                    })
                    .collect::<Vec<_>>();
                let expected = rows[place].clone().skip(1).map(|row| lists[row].expected);
                let levels = self.resolved(expected.sum());
                let sellers = supplies
                    .iter()
                    .zip(&places)
                    .enumerate()
                    .filter_map(|(class, (queue, &place))| {
                        let rows = queue.rows.as_ref()?;
                        let held = tallied.stocked.counts(place)?;
                        let counted = tallied.stocked.word(place)?;
                        Some((class, place, rows, held, counted))
                    })
                    .zip(routes)
                    .map(|((class, place, rows, held, counted), route)| {
                        (
                            class,
                            Self::sellers(rows, counted, &levels, route.selling, |slot, order| {
                                let laying = Laying {
                                    rows: &rows.store,
                                    held: &held,
                                    strip: &orders,
                                    place,
                                    slot,
                                };
                                let keying = laying.keying(device, &areas, order);
                                let start = laying.start(device) + keying.order().start();
                                laid.borrow_mut().push(keying);
                                start
                            }),
                        )
                    })
                    .collect();
                Fair {
                    routes: routes.to_vec(),
                    counted: tallied.wanted.word(place).unwrap_or_default(),
                    stocked: places
                        .iter()
                        .filter_map(|&place| tallied.stocked.word(place))
                        .collect(),
                    wants,
                    supplies,
                    sellers,
                    grounds: levels
                        .iter()
                        .map(|level| level.places.grounds(level.shortest_trip))
                        .collect(),
                }
            })
            .collect();
        Keying::sort_all(device, &laid.into_inner());
        (
            fairs,
            Goods {
                wants: wanted.words,
                supplies: stocked.words,
                arranged: orders.words,
                wanted: tallied.wanted.strip.words,
                stocked: tallied.stocked.strip.words,
            },
        )
    }

    fn resolved(&self, stocked: usize) -> Vec<Level> {
        self.levels
            .iter()
            .flat_map(|level| level.resolved(stocked))
            .collect()
    }

    fn circles(&self, sellers: usize) -> Vec<u32> {
        self.levels
            .iter()
            .filter_map(|level| level.places.circle_bits(sellers))
            .collect()
    }

    fn tours(&self) -> Vec<Tour> {
        self.resolved(0)
            .iter()
            .enumerate()
            .flat_map(|(level, rules)| (0..rules.places.rounds()).map(move |round| (level, round)))
            .enumerate()
            .map(|(rung, (level, round))| Tour { level, round, rung })
            .collect()
    }

    fn encore(&self) -> usize {
        let levels = self.resolved(0);
        let tours = self.tours();
        tours
            .iter()
            .position(|tour| matches!(levels[tour.level].places, Places::Shelves { .. }))
            .unwrap_or(tours.len())
    }

    fn patience(&self) -> usize {
        let levels = self.resolved(0);
        let tours = self.tours();
        tours
            .iter()
            .position(|tour| {
                matches!(levels[tour.level].places, Places::Stalls { .. })
                    && tour.round == PATIENT_ROUNDS
            })
            .unwrap_or(tours.len())
            .max(1)
    }

    fn trial(&self, tours: &[Tour]) -> usize {
        match self.levels.last().map(|level| &level.places) {
            Some(Places::Stalls { rounds, .. }) if *rounds > 2 * TRIAL_ROUNDS => {
                tours.len() - rounds + TRIAL_ROUNDS
            }
            _ => tours.len(),
        }
    }

    fn sellers(
        rows: &Placed,
        counted: usize,
        levels: &[Level],
        selling: Breadth,
        arrange: impl Fn(usize, PlaceOrder) -> usize,
    ) -> Sellers {
        Sellers {
            first: rows.first,
            listed: rows.listed,
            counted,
            spots: levels
                .iter()
                .find_map(|level| level.places.side())
                .map_or(0, |side| arrange(0, Places::spots(side))),
            places: levels
                .iter()
                .enumerate()
                .map(|(slot, level)| match selling {
                    Breadth::Narrow => None,
                    Breadth::Wide => level.places.order().map(|order| arrange(slot + 1, order)),
                })
                .collect(),
        }
    }
}

struct Laying<'a> {
    rows: &'a StreamStore,
    held: &'a Counts,
    strip: &'a Strip,
    place: usize,
    slot: usize,
}

impl Laying<'_> {
    fn first(&self, device: &Device) -> usize {
        self.slot * KeyGroups::words(device, self.rows.capacity)
    }

    fn start(&self, device: &Device) -> usize {
        self.strip.start(self.place) + self.first(device)
    }

    fn keying(&self, device: &Device, areas: &CubeTensor, order: PlaceOrder) -> Keying {
        let count = self.rows.capacity;
        let words = KeyGroups::words(device, count);
        let part = self.strip.part(self.place);
        Keying {
            counts: self.held.clone(),
            stream: self.rows.clone(),
            areas: order.areas.unwrap_or_else(|| areas.clone()),
            key: order.key,
            key_bits: order.bits,
            groups: KeyGroups::over(word_slice(&part, self.first(device), words), count),
        }
    }
}

fn stored<R: Record>(count: usize) -> usize {
    match count {
        0 => 0,
        _ => StreamStore::raw_words(R::WORDS, count),
    }
}

fn arranged(
    device: &Device,
    stocks: impl Iterator<Item = Listed>,
    routes: &[Route],
    levels: usize,
) -> Vec<usize> {
    let mut routes = routes.iter();
    stocks
        .map(|listed| match listed.room {
            0 => 0,
            room => routes.next().map_or(0, |route| match route.selling {
                Breadth::Narrow => KeyGroups::words(device, room),
                Breadth::Wide => KeyGroups::words(device, room) * (1 + levels),
            }),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::harvest;
    use super::super::pool::Purse;
    use super::super::room::Room;
    use super::super::terms::{Trade, TradeHost, Welcome};
    use super::super::testing::raw_stream;
    use super::*;
    use crate::{
        list::{List, Listed, Listing as Listings},
        play::Play,
        system::RowId,
        world::World,
    };
    use bad_econ_compute::{gpu::profiling::Metering, testing::device};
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

    fn booked(device: &Device, cleared: &Cleared) -> Result<Vec<TradeHost>> {
        cleared
            .trades
            .as_ref()
            .map_or(Ok(Vec::new()), |trades| trades.download(device))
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
    const FARE: Fare = Fare::new(100, 1_500);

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
        let booked = booked(device, &cleared)?;
        let trades = cleared
            .rungs
            .iter()
            .flat_map(|rung| {
                booked[rung.trades.clone()]
                    .iter()
                    .map(|&trade| (rung.turn.level, trade))
            })
            .collect();
        let amounts = |words: Vec<u32>| {
            words
                .chunks_exact(TICK_WORDS)
                .map(|pair| u64::from(pair[0]) | u64::from(pair[1]) << 32)
                .collect::<Vec<_>>()
        };
        Ok(Climbed {
            trades,
            wants_left: amounts(device.read(&cleared.wants_left(device))?),
            supplies_left: amounts(device.read(&cleared.supplies_left(device, 0))?),
        })
    }

    #[test]
    fn leftovers_climb_from_town_to_region_to_map_on_gpu() -> Result<()> {
        let device = device(64)?;
        let levels = hierarchy(TOWN);
        let key = |&(level, trade): &(usize, TradeHost)| (level, trade.claim, trade.offer);
        for (wants, supplies) in [(1, 1), (900, 120), (50, 700), (12_000, 64), (50, 12_000)] {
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
        for (wants, supplies) in [(20_000, 300), (20_000, 12_000)] {
            let (wants, supplies) = market(wants, supplies);
            let climbed = climbed(&device, &levels, &wants, &supplies, Sharing::ProRata)?;
            let trades = &climbed.trades;
            (0..levels.len())
                .for_each(|level| assert!(trades.iter().any(|trade| trade.0 == level)));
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
        }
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
        let left = device.read(&cleared.wants_left(&device))?;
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
        let left = device.read(&cleared.wants_left(&device))?;
        assert!(left.iter().all(|&word| word == 0));
        Ok(())
    }

    struct Remainders;
    struct Noted;

    impl List for Remainders {
        type Row = Unmet;
    }

    impl List for Noted {
        type Row = Unmet;
    }

    #[system(over = Listed<Remainders>)]
    fn note_left(id: RowId, left: Listed<Remainders>, mut noted: Listings<Noted>) {
        let unmet = left.at(id.row);
        if !equal(unmet.amount, zero()) {
            noted.list(unmet);
        }
    }

    #[test]
    fn rules_read_what_every_market_left_unmet_in_one_launch_on_gpu() -> Result<()> {
        const BUYERS: usize = 3_000;
        let device = device(64)?;
        let streams = [64, 40].map(|sellers| {
            let (wants, supplies) = market(BUYERS, sellers);
            (
                stream::<Want>(&device, &wants, 0),
                stream::<Supply>(&device, &supplies, 1),
            )
        });
        let stands = streams
            .each_ref()
            .map(|(wants, supplies)| stand(wants, supplies));
        let cleared = browsing(&encore()).clear_together(&device, &stands, None)?;
        let cleared = <[Cleared; 2]>::try_from(cleared)
            .ok()
            .context("two markets")?;
        let world = World::holding(&device, []);
        let plays = cleared.each_ref().map(|cleared| {
            let play = Play::new(&world);
            play.hand_over::<Remainders>(cleared.unmet(&device));
            play
        });
        device.meter.start(Metering::Launches);
        Play::together(&plays).run(note_left);
        assert_eq!(device.meter.costs()["note_left"].launches, 1);
        cleared.iter().zip(&plays).try_for_each(|(cleared, play)| {
            let mut noted = harvest::<Unmet>(&device, &play.list::<Noted>())?
                .into_iter()
                .map(|placed| {
                    let UnmetHost {
                        owner,
                        amount,
                        budget,
                    } = placed.record;
                    (owner, amount, budget)
                })
                .collect::<Vec<_>>();
            noted.sort_unstable();
            let wanted = amounts(&device, &cleared.wants_left(&device))?;
            let budgets = amounts(&device, &cleared.budgets_left(&device))?;
            let expected = wanted
                .into_iter()
                .zip(budgets)
                .enumerate()
                .filter(|(_, (wanted, _))| *wanted > 0)
                .map(|(row, (wanted, budget))| (row as u32, wanted, budget))
                .collect::<Vec<_>>();
            assert!(!expected.is_empty() && expected.len() < BUYERS);
            assert_eq!(noted, expected);
            Ok(())
        })
    }

    #[test]
    fn nearest_rounds_leave_no_affordable_trade_on_gpu() -> Result<()> {
        let device = device(64)?;
        for (buyers, sellers) in [
            (1, 1),
            (40, 900),
            (700, 60),
            (500, 500),
            (12_000, 60),
            (40, 12_000),
        ] {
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
            let wants_left = device.read(&cleared.wants_left(&device))?;
            let supplies_left = device.read(&cleared.supplies_left(&device, 0))?;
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
        let booked = booked(&device, &cleared)?;
        cleared.rungs.iter().for_each(|rung| {
            booked[rung.trades.clone()].iter().for_each(|trade| {
                assert_eq!(wants[trade.claim as usize].access >> rung.turn.class & 1, 1);
                classes[rung.turn.class] += trade.amount;
            });
        });
        assert!(classes.into_iter().all(|traded| traded > 0));
        Ok(())
    }

    #[test]
    fn buyers_left_over_by_their_circle_see_every_seller_on_gpu() -> Result<()> {
        let device = device(64)?;
        let lot = |row: u32| row.wrapping_mul(2_654_435_761) >> (u32::BITS - LOT_BITS);
        let wants = (0..40)
            .map(|row| WantHost {
                home: lot(row + 900),
                ..buyer(row, 0, 100, 1_000)
            })
            .collect::<Vec<_>>();
        for (sellers, amount, per_mille) in [
            (500, 10, 0),
            (500, 10, 100),
            (500, 10, 1_000),
            (12_000, 1, 0),
            (12_000, 1, 10),
        ] {
            let supplies = (0..sellers)
                .map(|row| SupplyHost {
                    home: lot(row + 7),
                    amount,
                    ..seller(row, 0)
                })
                .collect::<Vec<_>>();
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
            let left = device.read(&cleared.supplies_left(&device, 0))?;
            assert!(
                left.iter().all(|&word| word == 0),
                "{sellers} sellers, {per_mille}"
            );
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
        let left = device.read(&cleared.supplies_left(&device, 0))?;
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
        let left = device.read(&cleared.supplies_left(&device, 0))?;
        assert_eq!([1 - left[0], 100_000 - left[2]], [1, 4_999]);
        Ok(())
    }

    fn crowded(homes: u32) -> Vec<Level> {
        vec![Level {
            places: Places::Lots {
                bits: homes.ilog2(),
            },
            shortest_trip: 0,
        }]
    }

    #[test]
    fn shipments_share_the_capacity_of_each_rail_line_on_gpu() -> Result<()> {
        let device = device(64)?;
        let lines = 32u32;
        let home = |line: u32| line << (LOT_BITS - lines.ilog2());
        let capacity = |line: u32| u64::from(line * 97 % 1_000);
        let line_of = |shipment: u32| mixed(shipment as usize, lines as usize) as u32;
        let shipments = (0..9_000)
            .map(|shipment| WantHost {
                home: home(line_of(shipment)),
                ..buyer(
                    shipment,
                    0,
                    100,
                    1 + mixed(shipment as usize + 9, 30) as u64,
                )
            })
            .collect::<Vec<_>>();
        let trains = (0..lines)
            .map(|line| SupplyHost {
                home: home(line),
                amount: capacity(line),
                ..seller(line, 0)
            })
            .collect::<Vec<_>>();
        let cleared = Ladder {
            levels: &crowded(lines),
            want_bits: 8,
            supply_bits: 8,
            wants: Sharing::InTurn,
            supplies: Sharing::InTurn,
            prices: PriceOrder::CheapestFirst,
            fare: FARE,
        }
        .run(
            &device,
            &stream::<Want>(&device, &shipments, 0),
            &[&stream::<Supply>(&device, &trains, 1)],
        )?;
        let totals = |rows: &mut dyn Iterator<Item = (u32, u64)>| {
            rows.fold(vec![0; lines as usize], |mut totals, (line, amount)| {
                totals[line as usize] += amount;
                totals
            })
        };
        let booked = totals(
            &mut booked(&device, &cleared)?
                .iter()
                .map(|trade| (trade.offer, trade.amount)),
        );
        let wanted = totals(
            &mut shipments
                .iter()
                .map(|shipment| (line_of(shipment.owner), shipment.amount)),
        );
        (0..lines).for_each(|line| {
            assert_eq!(
                booked[line as usize],
                capacity(line).min(wanted[line as usize]),
                "line {line}"
            );
        });
        Ok(())
    }

    #[test]
    fn a_crowd_of_claims_on_one_spot_clears_at_once_on_gpu() -> Result<()> {
        let device = device(64)?;
        let wants = (0..100_000)
            .map(|row| buyer(row, 0, 100, mixed(row as usize + 7, 12) as u64))
            .collect::<Vec<_>>();
        let supplies = (0..200)
            .map(|row| SupplyHost {
                amount: mixed(row as usize + 11, 40) as u64 * 125,
                ..seller(row, 0)
            })
            .collect::<Vec<_>>();
        let cleared = Ladder {
            levels: &crowded(1),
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
        let trades = booked(&device, &cleared)?;
        let wanted = wants.iter().map(|want| want.amount).sum::<u64>();
        let stocked = supplies.iter().map(|supply| supply.amount).sum::<u64>();
        assert_eq!(
            trades.iter().map(|trade| trade.amount).sum::<u64>(),
            wanted.min(stocked)
        );
        assert!(trades.len() <= wants.len() + supplies.len());
        Ok(())
    }

    #[test]
    fn buyers_find_sellers_who_are_only_far_away_to_the_north_on_gpu() -> Result<()> {
        let device = device(64)?;
        for sellers in [3, 300] {
            let supplies = (0..sellers)
                .map(|row| SupplyHost {
                    y: 900 + row,
                    amount: 1,
                    ..seller(row, 0)
                })
                .collect::<Vec<_>>();
            let wants = (0..sellers)
                .map(|row| buyer(row, 0, 100, 1))
                .collect::<Vec<_>>();
            let cleared = Ladder {
                levels: &[Level {
                    places: Places::Stalls {
                        side: 4_000,
                        rounds: 40,
                    },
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
            let trades = booked(&device, &cleared)?;
            assert!(trades.len() * 10 >= sellers as usize * 9, "{sellers}");
        }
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
            Ok(5 - u64::from(device.read(&cleared.supplies_left(&device, 0))?[0]))
        };
        assert_eq!([sold(0, 0)?, sold(0, 20)?], [0, 0]);
        assert_eq!([sold(1, 0)?, sold(1, 20)?], [5, 5]);
        Ok(())
    }

    fn amounts(device: &Device, tensor: &CubeTensor) -> Result<Vec<u64>> {
        Ok(device
            .read(tensor)?
            .chunks_exact(TICK_WORDS)
            .map(|pair| u64::from(pair[0]) | u64::from(pair[1]) << 32)
            .collect())
    }

    fn browsing(levels: &[Level]) -> Ladder<'_> {
        Ladder {
            levels,
            want_bits: 8,
            supply_bits: 8,
            wants: Sharing::ProRata,
            supplies: Sharing::CheapestFirst,
            prices: PriceOrder::CheapestFirst,
            fare: FARE,
        }
    }

    fn stand<'a>(wants: &'a StreamStore, supplies: &'a StreamStore) -> Stand<'a> {
        Stand {
            wants,
            supplies: vec![supplies],
        }
    }

    fn encore() -> [Level; 2] {
        [
            Places::Spots { side: 1_000 },
            Places::Shelves {
                side: 1_000,
                rounds: 2,
            },
        ]
        .map(|places| Level {
            places,
            shortest_trip: 0,
        })
    }

    const TIGHT: Allowance = Allowance { each: 0, spare: 1 };

    fn pooled_purchases(capacity: u64, allowance: Allowance) -> Result<(Vec<u64>, u64)> {
        let device = device(64)?;
        let wants = [4, 50].map(|amount| {
            let want = WantHost {
                budget: 100,
                ..buyer(0, 0, 100, amount)
            };
            stream::<Want>(&device, &[want], 0)
        });
        let shelf = SupplyHost {
            amount: 6,
            ..seller(0, 0)
        };
        let supplies = stream::<Supply>(&device, &[shelf], 1);
        let levels = encore();
        let stands = wants.each_ref().map(|wants| stand(wants, &supplies));
        let room = Room::stocked(&device, &[capacity], &[vec![[6, 40]], vec![[6, 40]]]);
        let pool = Pool {
            purse: Purse {
                cells: &device.tensor(&[1, 2]),
                stride: 1,
                buyers: 1,
                count: 2,
            },
            shares: &device.tensor(&[500_000, 500_000]),
            floors: &device.tensor(&[0; 4]),
            reserves: &device.tensor(&[0; 4]),
            gates: &device.tensor(&[u32::MAX; 2]),
            room: &room,
            tiers: &[0, 0],
            unspent: Unspent::Kept,
        };
        let bazaar = Bazaar {
            ladder: &browsing(&levels),
            stands: &stands,
            pool: Some(&pool),
        };
        let cleared = Bazaar::clear_within(&device, &[bazaar], allowance)?.remove(0);
        let bought = cleared
            .iter()
            .map(|cleared| {
                let trades = booked(&device, cleared)?;
                Ok(trades.iter().map(|trade| trade.amount).sum())
            })
            .collect::<Result<_>>()?;
        let unspent = cleared
            .iter()
            .map(|cleared| Ok(amounts(&device, &cleared.budgets_left(&device))?[0]))
            .sum::<Result<u64>>()?;
        Ok((bought, unspent))
    }

    #[test]
    fn unspent_cash_and_room_reach_the_goods_still_wanted_on_gpu() -> Result<()> {
        assert_eq!(pooled_purchases(40, Allowance::LIKELY)?, (vec![4, 16], 0));
        Ok(())
    }

    #[test]
    fn a_pooled_seller_never_handles_more_than_its_day_allows_on_gpu() -> Result<()> {
        let (bought, unspent) = pooled_purchases(12, Allowance::LIKELY)?;
        let units = bought.iter().sum::<u64>();
        assert!((10..=12).contains(&units));
        assert_eq!(unspent, 200 - 10 * units);
        Ok(())
    }

    #[test]
    fn cash_nobody_can_take_stays_with_its_buyer_on_gpu() -> Result<()> {
        let device = device(64)?;
        let wants = stream::<Want>(&device, &[buyer(0, 0, 100, 5)], 0);
        let closed = StreamStore::over(
            device.tensor(&vec![0; 64 + Supply::WORDS]),
            "emitted",
            Supply::WORDS,
            1,
            1,
        );
        let open = stream::<Supply>(&device, &[seller(0, 0)], 1);
        let content = stream::<Want>(&device, &[buyer(1, 0, 100, 1)], 0);
        let levels = encore();
        let stands = [stand(&wants, &closed), stand(&content, &open)];
        let room = Room::stocked(&device, &[5], &[vec![[0, 0]], vec![[5, 5]]]);
        let pool = Pool {
            purse: Purse {
                cells: &device.tensor(&[1, 0, u32::MAX, 0, 2, u32::MAX]),
                stride: 3,
                buyers: 2,
                count: 2,
            },
            shares: &device.tensor(&[1_000_000; 2]),
            floors: &device.tensor(&[0; 4]),
            reserves: &device.tensor(&[0; 4]),
            gates: &device.tensor(&[u32::MAX; 2]),
            room: &room,
            tiers: &[0, 0],
            unspent: Unspent::Kept,
        };
        let cleared = browsing(&levels).clear_together(&device, &stands, Some(&pool))?;
        assert_eq!(amounts(&device, &cleared[0].wants_left(&device))?[0], 5);
        assert_eq!(amounts(&device, &cleared[0].budgets_left(&device))?[0], 500);
        Ok(())
    }

    fn second_need(unspent: Unspent, gate: u32) -> Result<Vec<u64>> {
        let device = device(64)?;
        let [bread, fuel] = [(10, 100), (50, 0)].map(|(amount, budget)| {
            let want = WantHost {
                budget,
                ..buyer(0, 0, 100, amount)
            };
            stream::<Want>(&device, &[want], 0)
        });
        let [loaves, logs] = [4, 6].map(|amount| {
            let shelf = SupplyHost {
                amount,
                ..seller(0, 0)
            };
            stream::<Supply>(&device, &[shelf], 1)
        });
        let levels = encore();
        let stands = [stand(&bread, &loaves), stand(&fuel, &logs)];
        let room = Room::stocked(&device, &[40], &[vec![[4, 4]], vec![[6, 6]]]);
        let pool = Pool {
            purse: Purse {
                cells: &device.tensor(&[2, 1]),
                stride: 1,
                buyers: 1,
                count: 2,
            },
            shares: &device.tensor(&[1_000_000, 1_000_000]),
            floors: &device.tensor(&[0; 4]),
            reserves: &device.tensor(&[300, 0, 300, 0]),
            gates: &device.tensor(&[u32::MAX, gate]),
            room: &room,
            tiers: &[0, 1],
            unspent,
        };
        browsing(&levels)
            .clear_together(&device, &stands, Some(&pool))?
            .iter()
            .map(|cleared| {
                let trades = booked(&device, cleared)?;
                Ok(trades.iter().map(|trade| trade.amount).sum())
            })
            .collect()
    }

    #[test]
    fn a_later_need_is_paid_from_what_an_earlier_one_leaves_on_gpu() -> Result<()> {
        assert_eq!(second_need(Unspent::PassedOn, u32::MAX)?, [4, 6]);
        assert_eq!(second_need(Unspent::Kept, u32::MAX)?, [4, 0]);
        Ok(())
    }

    #[test]
    fn a_later_need_waits_until_enough_of_an_earlier_one_is_bought_on_gpu() -> Result<()> {
        assert_eq!(second_need(Unspent::PassedOn, 6)?, [4, 6]);
        assert_eq!(second_need(Unspent::PassedOn, 5)?, [4, 0]);
        Ok(())
    }

    #[test]
    fn a_market_that_outgrows_its_forecast_clears_as_a_counted_one_on_gpu() -> Result<()> {
        const ROWS: usize = 2_000;
        let (wants, supplies) = market(ROWS, ROWS);
        let levels = encore();
        let clear = |device: &Device, active: usize| -> Result<(Vec<TradeHost>, Vec<u64>)> {
            let wants = raw_stream::<Want>(device, &wants, |row| row < active, 0);
            let supplies = raw_stream::<Supply>(device, &supplies, |row| row < active, 1);
            let cleared = browsing(&levels).run(device, &wants, &[&supplies])?;
            let left = amounts(device, &cleared.wants_left(device))?;
            Ok((booked(device, &cleared)?, left))
        };
        let fresh = device(64)?;
        let expected = clear(&fresh, ROWS)?;
        let surprised = device(64)?;
        clear(&surprised, 10)?;
        assert!(!expected.0.is_empty());
        assert!(clear(&surprised, ROWS)? == expected);
        assert!(clear(&surprised, 10)? == clear(&device(64)?, 10)?);
        Ok(())
    }

    #[test]
    fn a_market_with_more_trades_than_its_book_holds_clears_again_in_full_on_gpu() -> Result<()> {
        for capacity in [12, 40] {
            assert_eq!(
                pooled_purchases(capacity, TIGHT)?,
                pooled_purchases(capacity, Allowance::EVERY)?
            );
        }
        let device = device(64)?;
        let (wants, supplies) = market(20_000, 300);
        let wants = stream::<Want>(&device, &wants, 0);
        let supplies = stream::<Supply>(&device, &supplies, 1);
        let levels = encore();
        let clear = |allowance: Allowance| -> Result<(Vec<TradeHost>, usize)> {
            let bazaar = Bazaar {
                ladder: &browsing(&levels),
                stands: &[stand(&wants, &supplies)],
                pool: None,
            };
            let cleared = Bazaar::clear_within(&device, &[bazaar], allowance)?
                .remove(0)
                .remove(0);
            let room = cleared.trades.as_ref().map_or(0, |book| book.rows.capacity);
            Ok((booked(&device, &cleared)?, room))
        };
        let twice = Allowance { each: 2, spare: 0 };
        let [every, held, tight] = [Allowance::EVERY, twice, TIGHT].map(clear);
        let (every, held, tight) = (every?, held?, tight?);
        assert!(!every.0.is_empty());
        assert!(held.0 == every.0 && tight.0 == every.0);
        assert!(held.1 < every.1);
        assert_eq!(tight.1, every.1);
        Ok(())
    }

    #[test]
    fn bazaars_with_different_rules_clear_side_by_side_as_they_do_alone_on_gpu() -> Result<()> {
        let device = device(64)?;
        let (wants, supplies) = market(300, 40);
        let listed = || {
            (
                stream::<Want>(&device, &wants, 0),
                stream::<Supply>(&device, &supplies, 1),
            )
        };
        let near = [
            Places::Spots { side: 4_096 },
            Places::Shelves {
                side: 4_096,
                rounds: 2,
            },
        ]
        .map(|places| Level {
            places,
            shortest_trip: 0,
        });
        let far = [Level {
            places: Places::Stalls {
                side: 4_096,
                rounds: 3,
            },
            shortest_trip: 0,
        }];
        let ladders = [
            browsing(&near),
            Ladder {
                wants: Sharing::InTurn,
                ..browsing(&far)
            },
        ];
        let alone = ladders
            .iter()
            .map(|ladder| {
                let (wants, supplies) = listed();
                let cleared = ladder.clear_together(&device, &[stand(&wants, &supplies)], None)?;
                booked(&device, &cleared[0])
            })
            .collect::<Result<Vec<_>>>()?;
        let streams = [listed(), listed()];
        let stands = streams
            .each_ref()
            .map(|(wants, supplies)| [stand(wants, supplies)]);
        let bazaars = ladders
            .iter()
            .zip(&stands)
            .map(|(ladder, stands)| Bazaar {
                ladder,
                stands,
                pool: None,
            })
            .collect::<Vec<_>>();
        let together = Bazaar::clear_all(&device, &bazaars)?
            .iter()
            .map(|cleared| booked(&device, &cleared[0]))
            .collect::<Result<Vec<_>>>()?;
        assert!(alone.iter().all(|trades| !trades.is_empty()));
        assert_eq!(together, alone);
        Ok(())
    }

    #[test]
    fn markets_of_every_size_clear_together_as_they_do_alone_on_gpu() -> Result<()> {
        let device = device(64)?;
        let levels = [
            Places::Spots { side: 4_096 },
            Places::Lots { bits: 4 },
            Places::Stalls {
                side: 4_096,
                rounds: 3,
            },
        ]
        .map(|places| Level {
            places,
            shortest_trip: 0,
        });
        let ladder = browsing(&levels);
        let markets = [
            (300, 40),
            (300, 400),
            (20_000, 40),
            (20_000, 9_000),
            (2_000, 300),
            (65_536, 300),
            (65_537, 300),
        ]
        .map(|(buyers, sellers)| market(buyers, sellers));
        let listed = || {
            markets.each_ref().map(|(wants, supplies)| {
                (
                    stream::<Want>(&device, wants, 0),
                    stream::<Supply>(&device, supplies, 1),
                )
            })
        };
        let clear = |streams: &[(StreamStore, StreamStore)]| {
            let stands = streams
                .iter()
                .map(|(wants, supplies)| stand(wants, supplies))
                .collect::<Vec<_>>();
            ladder
                .clear_together(&device, &stands, None)?
                .iter()
                .map(|cleared| booked(&device, cleared))
                .collect::<Result<Vec<_>>>()
        };
        let alone = listed()
            .chunks(1)
            .map(clear)
            .collect::<Result<Vec<_>>>()?
            .concat();
        assert!(alone.iter().all(|trades| !trades.is_empty()));
        assert_eq!(clear(&listed())?, alone);
        Ok(())
    }
}
