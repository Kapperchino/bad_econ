use super::ladder::{supply, want};
use super::square::{Plot, SquareBuffers};
use super::terms::{Fare, PriceOrder, Sharing, Trade, Welcome, gap, trade};
use crate::model::prelude::*;
use crate::system::mix;
use crate::{Ticks, stream::FieldSpan, system};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::{
    Device,
    parallel::{
        Reduction, ScanMode,
        crew::{Chunk, DIGIT_BITS, RowPass, RowSorter, Tally, hand_over},
        scan_minimum,
        search::{SortedProbe, SortedProbeExpand, partition_point},
        workgroup,
    },
    storage::{
        codes::max_word,
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        tiles::Words,
        words::{
            bounded_product_ratio, ceildiv, divide, equal, lt, minimum, minus, narrowed, native,
            plus, positive, quotient, ticks, times, zero,
        },
    },
    system::{CallInput, Config, Members},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub(super) enum Tracked {
    Open,
    RoundTrades,
    Trades,
    Shown,
    Stands,
    Queued,
    Line,
    Keenest,
    Resigned,
    Seekers,
    Marks,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub(super) enum Shelf {
    Listed = 0,
    Place = 2,
    Stand = 3,
    First = 4,
    LeadPlace = 5,
    LeadX = 6,
    LeadY = 7,
    LeadPrice = 8,
    LeadKind = 9,
    LineFirst = 10,
    LinePast = 11,
    Slot = 12,
    Offered = 13,
    Cut = 15,
    Aisle = 17,
    End = 18,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub(super) enum Line {
    Queued = 0,
    Stand = 2,
    GivenUp = 3,
    Slot = 4,
    Admitted = 5,
    Claimed = 7,
    Cut = 9,
    Seeking = 11,
    Mustered = 13,
    End = 14,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Audience {
    Everyone = 0,
    Queued = 1,
}

impl Audience {
    pub fn of(round: usize, classes: usize) -> Self {
        match (round, classes) {
            (1.., 1) => Self::Queued,
            _ => Self::Everyone,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Call {
    Seek = 0,
    Trade = 1,
    End = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub(super) enum Meeting {
    Claim = 0,
    Offer = 1,
    Amount = 2,
    Cost = 4,
    End = 6,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PlaceRule {
    Spots,
    Areas,
    Lots,
    Stalls,
}

const BROWSED_STALLS: u32 = 128;
const SCANNED_STALLS: u32 = 16;
pub(super) const AISLE_STALLS: u32 = 16;
const SHARED_STALLS: usize = 128;
const SHARED_BUYERS: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Choosing {
    Nearest,
    Browsing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum StallSearch {
    Scanning,
    Alone,
    Together(ScanMode),
    Browsing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Seeking {
    Either,
    Alone,
    Together,
}

impl Seeking {
    pub fn among(buyers: usize, stalls: usize) -> Self {
        match (buyers, stalls) {
            (..=SHARED_BUYERS, SHARED_STALLS..) => Self::Together,
            (..=SHARED_BUYERS, _) => Self::Either,
            _ => Self::Alone,
        }
    }

    pub fn joins(self, other: Self) -> bool {
        self == other || self.min(other) == Self::Either
    }

    pub fn search(self, device: &Device, grounds: &Grounds) -> StallSearch {
        match (grounds.choosing, grounds.place, self) {
            (Choosing::Browsing, ..) => StallSearch::Browsing,
            (_, PlaceRule::Stalls, Self::Together) => StallSearch::Together(ScanMode::new(device)),
            (_, PlaceRule::Stalls, Self::Alone) => StallSearch::Alone,
            _ => StallSearch::Scanning,
        }
    }
}

#[value(settings)]
#[derive(Clone, Copy)]
pub(super) struct ShelfRules {
    #[fixed]
    pub place: PlaceRule,
    #[fixed]
    pub prices: PriceOrder,
}

#[value(settings)]
#[derive(Clone, Copy)]
pub(super) struct SearchRules {
    #[fixed]
    pub place: PlaceRule,
    #[fixed]
    pub search: StallSearch,
}

#[value(settings)]
#[derive(Clone, Copy)]
pub(super) struct SharingRules {
    #[fixed]
    pub wants: Sharing,
    #[fixed]
    pub supplies: Sharing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CutEnd {
    Start,
    Finish,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TierEnd {
    First,
    Past,
}

#[value]
struct PlaceProbe {
    board: Words,
    first: u32,
    place: u32,
}

#[calculation]
impl SortedProbe for PlaceProbe {
    fn precedes(&self, index: u32) -> bool {
        self.board.get(self.first + index) < self.place
    }
}

#[value]
struct CutProbe {
    board: Words,
    cuts: u32,
    first: u32,
    point: Ticks,
    #[fixed]
    end: CutEnd,
}

#[calculation]
impl SortedProbe for CutProbe {
    fn precedes(&self, index: u32) -> bool {
        match const { self.end } {
            CutEnd::Start => lt(
                cut_before(&self.board, self.cuts, self.first, index),
                self.point,
            ),
            CutEnd::Finish => !lt(self.point, cut(&self.board, self.cuts, index)),
        }
    }
}

#[calculation]
fn cut(board: &Words, cuts: u32, at: u32) -> Ticks {
    board.amount(cuts + at * const { TICK_WORDS as u32 })
}

#[calculation]
fn cut_before(board: &Words, cuts: u32, first: u32, at: u32) -> Ticks {
    let mut before = zero();
    if at > first {
        before = cut(board, cuts, at - 1);
    }
    before
}

#[calculation]
fn share(part: Ticks, served: Ticks, offered: Ticks) -> Ticks {
    let mut shared = part;
    if !equal(served, offered) {
        if offered.extract(HIGH_WORD) == 0 {
            shared = narrowed(quotient(native(part) * native(served), native(offered)));
        } else {
            shared = bounded_product_ratio(part, served, offered);
        }
    }
    shared
}

#[value]
struct TierProbe {
    input: ClimbView,
    price: u32,
    #[fixed]
    end: TierEnd,
}

#[calculation]
impl SortedProbe for TierProbe {
    fn precedes(&self, index: u32) -> bool {
        let price = self.input.supply(
            self.input.listed(index),
            const { FieldSpan::of::<supply::price>() },
        );
        match const { self.end } {
            TierEnd::First => price < self.price,
            TierEnd::Past => price <= self.price,
        }
    }
}

#[value]
#[derive(Clone, Copy)]
struct Bases {
    wants: u32,
    supplies: u32,
    board: u32,
    state: u32,
}

#[value]
#[derive(Clone, Copy)]
struct Strides {
    wants: u32,
    supplies: u32,
    shelf: u32,
    line: u32,
}

#[value]
#[derive(Clone, Copy)]
pub(super) struct Stretch {
    first: u32,
    past: u32,
}

#[value]
#[derive(Clone, Copy)]
pub(super) struct Part {
    pub start: u32,
    pub count: u32,
}

#[calculation]
impl Part {
    pub fn of(rows: u32, crews: u32, crew: u32) -> Part {
        let span = ceildiv(rows, crews);
        let start = min(crew * span, rows);
        Part {
            start,
            count: min(span, rows - start),
        }
    }
}

#[value]
#[derive(Clone, Copy)]
pub(super) struct Edges {
    pub listed: u32,
    pub stands: u32,
    pub opens: bool,
    pub closes: bool,
}

#[calculation]
impl Edges {
    fn whole() -> Edges {
        Edges {
            listed: 0u32,
            stands: 0u32,
            opens: true,
            closes: true,
        }
    }
}

#[value]
#[derive(Clone, Copy)]
pub(super) struct Joined {
    pub count: u32,
    pub keenest: u32,
    pub resigned: u32,
}

#[value]
pub(super) struct Dealt {
    pub trades: u32,
    pub served: u64,
    pub spent: u64,
}

#[calculation]
impl Dealt {
    fn nothing() -> Dealt {
        Dealt {
            trades: 0u32,
            served: 0u64,
            spent: 0u64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Listing {
    Arranged,
    Ranked,
}

#[value]
#[derive(Clone)]
pub(super) struct ClimbView {
    wants: Words,
    supplies: Words,
    pub board: Words,
    state: Words,
    bases: Bases,
    strides: Strides,
    pub buyers: u32,
    pub sellers: u32,
    passes: u32,
    shortest_trip: u32,
    fare: Fare,
}

#[calculation]
impl ClimbView {
    pub(super) fn tracked(&self, #[fixed] word: Tracked) -> u32 {
        self.state.get(self.bases.state + const { word as u32 })
    }

    pub(super) fn track(&mut self, #[fixed] word: Tracked, value: u32) {
        self.state
            .set(self.bases.state + const { word as u32 }, value);
    }

    fn mark(&mut self, mark: u32, trades: u32) {
        self.state.set(
            self.bases.state + const { Tracked::Marks as u32 } + mark,
            trades,
        );
    }

    fn want(&self, row: u32, #[fixed] field: FieldSpan) -> u32 {
        self.wants
            .get(self.bases.wants + const { field.start } * self.strides.wants + row)
    }

    fn supply(&self, row: u32, #[fixed] field: FieldSpan) -> u32 {
        self.supplies
            .get(self.bases.supplies + const { field.start } * self.strides.supplies + row)
    }

    fn want_at(&self, row: u32, #[fixed] field: FieldSpan) -> u32 {
        self.bases.wants
            + const { field.start } * self.strides.wants
            + row * const { TICK_WORDS as u32 }
    }

    fn stock_at(&self, row: u32) -> u32 {
        self.bases.supplies
            + const { FieldSpan::of::<supply::amount>().start } * self.strides.supplies
            + row * const { TICK_WORDS as u32 }
    }

    pub(super) fn shelf(&self, #[fixed] column: Shelf) -> u32 {
        self.bases.board + const { column as u32 } * self.strides.shelf
    }

    pub(super) fn line(&self, #[fixed] column: Line) -> u32 {
        self.shelf(const { Shelf::End }) + const { column as u32 } * self.strides.line
    }

    fn meeting(&self, #[fixed] column: Meeting) -> u32 {
        self.line(const { Line::End })
            + const { column as u32 } * (self.strides.shelf + self.strides.line)
    }

    pub(super) fn listing(&self, side: u32) -> u32 {
        self.shelf(const { Shelf::Listed }) + (side % 2) * self.strides.shelf
    }

    pub(super) fn queue(&self, side: u32) -> u32 {
        self.line(const { Line::Queued }) + (side % 2) * self.strides.line
    }

    fn listed(&self, at: u32) -> u32 {
        self.board.get(self.listing(self.passes) + at)
    }

    fn queued(&self, at: u32) -> u32 {
        self.board
            .get(self.queue(self.tracked(const { Tracked::Line })) + at)
    }

    fn stand_of_offer(&self, at: u32) -> u32 {
        self.board.get(self.shelf(const { Shelf::Stand }) + at)
    }

    pub(super) fn stand_of_want(&self, row: u32) -> u32 {
        self.board.get(self.line(const { Line::Stand }) + row)
    }

    fn stall(&self, stand: u32) -> Stretch {
        let first = self.shelf(const { Shelf::First }) + stand;
        Stretch {
            first: self.board.get(first),
            past: self.board.get(first + 1),
        }
    }

    fn crowd(&self, stand: u32) -> Stretch {
        Stretch {
            first: self
                .board
                .get(self.shelf(const { Shelf::LineFirst }) + stand),
            past: self
                .board
                .get(self.shelf(const { Shelf::LinePast }) + stand),
        }
    }

    fn welcome(&self, row: u32) -> Welcome {
        Welcome {
            access: self.want(row, const { FieldSpan::of::<want::access>() }),
            limit: self.want(row, const { FieldSpan::of::<want::limit>() }),
        }
    }

    fn distance(&self, row: u32, x: u32, y: u32) -> u32 {
        gap(self.want(row, const { FieldSpan::of::<want::x>() }), x)
            + gap(self.want(row, const { FieldSpan::of::<want::y>() }), y)
    }

    fn cost(&self, row: u32, x: u32, y: u32, price: u32, #[fixed] place: PlaceRule) -> u32 {
        let trips = match const { place } {
            PlaceRule::Stalls => self.fare.trips(self.distance(row, x, y)),
            _ => self.shortest_trip,
        };
        price + trips * self.want(row, const { FieldSpan::of::<want::rate>() })
    }

    fn tier(&self, stall: &Stretch, price: u32, #[fixed] end: TierEnd) -> u32 {
        let probe = TierProbe {
            input: self.clone(),
            price,
            end,
        };
        partition_point::<TierProbe>(&probe, stall.first, stall.past)
    }

    fn offer_point(&self, stall: &Stretch, point: Ticks, #[fixed] end: CutEnd) -> u32 {
        let probe = CutProbe {
            board: self.board.clone(),
            cuts: self.shelf(const { Shelf::Cut }),
            first: stall.first,
            point,
            end,
        };
        partition_point::<CutProbe>(&probe, stall.first, stall.past)
    }

    fn claim_point(&self, crowd: &Stretch, point: Ticks, #[fixed] end: CutEnd) -> u32 {
        let probe = CutProbe {
            board: self.board.clone(),
            cuts: self.line(const { Line::Cut }),
            first: crowd.first,
            point,
            end,
        };
        partition_point::<CutProbe>(&probe, crowd.first, crowd.past)
    }
}

#[value]
pub(super) struct ClimbInput {
    pub view: ClimbView,
    book: Words,
    first_booked: u32,
    node_of: Words,
    arranged: Words,
    first_arranged: u32,
    room: u32,
    scale: u32,
    class: u32,
    pub round: u32,
    audience: u32,
    mark: u32,
}

#[value(settings)]
pub(super) struct SquareInput {
    pub square: SquareBuffers,
    pub tallies: Words,
}

#[calculation]
impl ClimbInput {
    pub(super) fn at(square: &SquareBuffers, stand: u32) -> ClimbInput {
        ClimbInput {
            view: ClimbView {
                wants: square.wants.clone(),
                supplies: square.supplies.clone(),
                board: square.board.clone(),
                state: square.state.clone(),
                bases: Bases {
                    wants: square.plot(stand, const { Plot::Wants }),
                    supplies: square.plot(stand, const { Plot::Supplies }),
                    board: square.plot(stand, const { Plot::Board }),
                    state: square.plot(stand, const { Plot::State }),
                },
                strides: Strides {
                    wants: square.plot(stand, const { Plot::WantRows }),
                    supplies: square.plot(stand, const { Plot::SupplyRows }),
                    shelf: square.plot(stand, const { Plot::Shelf }),
                    line: square.plot(stand, const { Plot::Line }),
                },
                buyers: square.plot(stand, const { Plot::Buyers }),
                sellers: square.plot(stand, const { Plot::Sellers }),
                passes: square.plot(stand, const { Plot::Passes }),
                shortest_trip: square.shortest_trip,
                fare: square.fare,
            },
            book: square.book.clone(),
            first_booked: square.plot(stand, const { Plot::Book }),
            node_of: square.node_of.clone(),
            arranged: square.arranged.clone(),
            first_arranged: square.plot(stand, const { Plot::Arranged }),
            room: square.plot(stand, const { Plot::Room }),
            scale: square.plot(stand, const { Plot::Scale }),
            class: square.class,
            round: square.round,
            audience: square.audience,
            mark: square.rung * square.plot(stand, const { Plot::Classes }) + square.class,
        }
    }

    pub(super) fn opening(&self) -> u32 {
        let mut open = self.view.tracked(const { Tracked::Open });
        let traded = self.view.tracked(const { Tracked::RoundTrades });
        if self.class == 0 {
            open = (self.round == 0 || (open == 1 && traded > 0)) as u32;
        }
        open
    }

    pub(super) fn track_opening(&mut self, open: u32) {
        if self.class == 0 {
            self.view.track(const { Tracked::Open }, open);
            self.view.track(const { Tracked::RoundTrades }, 0);
        }
    }

    fn open(&mut self, members: &Members) -> u32 {
        let open = self.opening();
        hand_over();
        if members.unit == 0 {
            self.track_opening(open);
        }
        select(open == 1, self.view.sellers, 0)
    }

    fn candidate(&self, at: u32, #[fixed] listing: Listing) -> u32 {
        match const { listing } {
            Listing::Arranged => self.arranged.get(self.first_arranged + at),
            Listing::Ranked => at,
        }
    }

    fn place(&self, x: u32, y: u32, home: u32, #[fixed] place: PlaceRule) -> u32 {
        match const { place } {
            PlaceRule::Spots | PlaceRule::Stalls => x * self.scale + y,
            PlaceRule::Areas => self.node_of.get(home),
            PlaceRule::Lots => home >> self.scale,
        }
    }

    fn supply_place(&self, row: u32, #[fixed] place: PlaceRule) -> u32 {
        self.place(
            self.view
                .supply(row, const { FieldSpan::of::<supply::x>() }),
            self.view
                .supply(row, const { FieldSpan::of::<supply::y>() }),
            self.view
                .supply(row, const { FieldSpan::of::<supply::home>() }),
            place,
        )
    }

    pub(super) fn parted(&self, left: u32, right: u32, #[fixed] place: PlaceRule) -> bool {
        let places = self.view.shelf(const { Shelf::Place });
        let mut parted = self.view.board.get(places + left) != self.view.board.get(places + right);
        if const { place == PlaceRule::Stalls } {
            let price = const { FieldSpan::of::<supply::price>() };
            let kind = const { FieldSpan::of::<supply::kind>() };
            parted = parted
                || self.view.supply(left, price) != self.view.supply(right, price)
                || self.view.supply(left, kind) != self.view.supply(right, kind);
        }
        parted
    }

    fn opens(&self, rows: u32, at: u32, edges: &Edges, #[fixed] place: PlaceRule) -> bool {
        let mut opens = edges.opens;
        if at > 0 {
            opens = self.parted(
                self.view.board.get(rows + at - 1),
                self.view.board.get(rows + at),
                place,
            );
        }
        opens
    }

    fn lead(&mut self, stand: u32, row: u32) {
        let place = self
            .view
            .board
            .get(self.view.shelf(const { Shelf::Place }) + row);
        let x = self
            .view
            .supply(row, const { FieldSpan::of::<supply::x>() });
        let y = self
            .view
            .supply(row, const { FieldSpan::of::<supply::y>() });
        let price = self
            .view
            .supply(row, const { FieldSpan::of::<supply::price>() });
        let kind = self
            .view
            .supply(row, const { FieldSpan::of::<supply::kind>() });
        let lead_place = self.view.shelf(const { Shelf::LeadPlace }) + stand;
        let lead_x = self.view.shelf(const { Shelf::LeadX }) + stand;
        let lead_y = self.view.shelf(const { Shelf::LeadY }) + stand;
        let lead_price = self.view.shelf(const { Shelf::LeadPrice }) + stand;
        let lead_kind = self.view.shelf(const { Shelf::LeadKind }) + stand;
        self.view.board.set(lead_place, place);
        self.view.board.set(lead_x, x);
        self.view.board.set(lead_y, y);
        self.view.board.set(lead_price, price);
        self.view.board.set(lead_kind, kind);
    }

    fn interests(&self, row: u32, keenest: u32) -> bool {
        let mut interests = !equal(self.view.supplies.amount(self.view.stock_at(row)), zero());
        if interests {
            interests = self
                .view
                .supply(row, const { FieldSpan::of::<supply::price>() })
                <= keenest;
        }
        interests
    }

    pub(super) fn gather(
        &mut self,
        tally: &mut Tally<u32>,
        part: &Part,
        target: u32,
        members: &Members,
        #[fixed] place: PlaceRule,
        #[fixed] listing: Listing,
    ) -> u32 {
        let candidates = Chunk::of(part.count, members);
        let keenest = self.view.tracked(const { Tracked::Keenest });
        let stocked = (candidates.start..candidates.end).fold(0u32, |count, at| {
            let row = self.candidate(part.start + at, listing);
            count + self.interests(row, keenest) as u32
        });
        let listed = tally.prefix(stocked, members);
        let mut next = target + listed.inclusive - stocked;
        for at in candidates.start..candidates.end {
            let row = self.candidate(part.start + at, listing);
            if self.interests(row, keenest) {
                let node = self.supply_place(row, place);
                let key = self.view.shelf(const { Shelf::Place }) + row;
                self.view.board.set(next, row);
                self.view.board.set(key, node);
                next += 1;
            }
        }
        hand_over();
        listed.total
    }

    pub(super) fn shelve(
        &mut self,
        tally: &mut Tally<u32>,
        rows: &Part,
        edges: &Edges,
        members: &Members,
        #[fixed] place: PlaceRule,
        #[fixed] prices: PriceOrder,
    ) -> u32 {
        let chunk = Chunk::of(rows.count, members);
        let opened = (chunk.start..chunk.end).fold(0u32, |count, at| {
            count + self.opens(rows.start, at, edges, place) as u32
        });
        let stands = tally.prefix(opened, members);
        let mut past = edges.stands + stands.inclusive - opened;
        for at in chunk.start..chunk.end {
            let opens = self.opens(rows.start, at, edges, place);
            past += opens as u32;
            let stand = past - 1;
            let row = self.view.board.get(rows.start + at);
            let stand_of = self.view.shelf(const { Shelf::Stand }) + edges.listed + at;
            self.view.board.set(stand_of, stand);
            if opens {
                let first = self.view.shelf(const { Shelf::First }) + stand;
                let line_first = self.view.shelf(const { Shelf::LineFirst }) + stand;
                let line_past = self.view.shelf(const { Shelf::LinePast }) + stand;
                self.view.board.set(first, edges.listed + at);
                self.view.board.set(line_first, 0);
                self.view.board.set(line_past, 0);
            }
            let leads = match const { prices } {
                PriceOrder::CheapestFirst => opens,
                PriceOrder::DearestFirst => {
                    let mut last = edges.closes;
                    if at + 1 < rows.count {
                        last = self.opens(rows.start, at + 1, edges, place);
                    }
                    last
                }
            };
            if leads {
                self.lead(stand, row);
            }
        }
        stands.total
    }

    pub(super) fn close_shelf(&mut self, listed: u32, stands: u32) -> u32 {
        let end = self.view.shelf(const { Shelf::First }) + stands;
        let mut seekers = 0u32;
        if listed > 0 {
            seekers = select(
                self.everyone_seeks(),
                self.view.buyers,
                self.view.tracked(const { Tracked::Queued }),
            );
        }
        self.view.board.set(end, listed);
        self.view.track(const { Tracked::Shown }, listed);
        self.view.track(const { Tracked::Stands }, stands);
        self.view.track(const { Tracked::Seekers }, seekers);
        seekers
    }

    fn everyone_seeks(&self) -> bool {
        self.audience == const { Audience::Everyone as u32 }
    }

    pub(super) fn seekers(&self) -> u32 {
        self.view.tracked(const { Tracked::Seekers })
    }

    pub(super) fn seeking(&self, round: u32) -> u32 {
        self.view.line(const { Line::Seeking }) + (round % 2) * self.view.strides.line
    }

    fn seeker(&self, at: u32) -> u32 {
        let mut row = at;
        if !self.everyone_seeks() {
            row = self.view.board.get(self.seeking(self.round) + at);
        }
        row
    }

    fn raise(
        &mut self,
        calls: &CallInput,
        members: &Members,
        #[fixed] place: PlaceRule,
        #[fixed] prices: PriceOrder,
    ) {
        let mut sorter = RowSorter::idle();
        let everyone = Part {
            start: 0,
            count: self.open(members),
        };
        let listed = self.gather(
            &mut sorter.tally,
            &everyone,
            self.view.listing(0),
            members,
            place,
            const {
                match place {
                    PlaceRule::Spots | PlaceRule::Stalls => Listing::Arranged,
                    PlaceRule::Areas | PlaceRule::Lots => Listing::Ranked,
                }
            },
        );
        for pass in 0..self.view.passes {
            let row_pass = RowPass {
                source: self.view.listing(pass),
                target: self.view.listing(pass + 1),
                count: listed,
                shift: pass * DIGIT_BITS,
            };
            let keys = self.view.shelf(const { Shelf::Place });
            sorter.pass(
                &mut self.view.board,
                keys,
                const { 0u32 },
                row_pass,
                members,
            );
        }
        let rows = Part {
            start: self.view.listing(self.view.passes),
            count: listed,
        };
        let stands = self.shelve(
            &mut sorter.tally,
            &rows,
            &Edges::whole(),
            members,
            place,
            prices,
        );
        if members.unit == 0 {
            let seekers = self.close_shelf(listed, stands);
            calls.call(members.part, seekers, const { Call::Seek as usize });
        }
    }

    fn stand_at(&self, row: u32, #[fixed] place: PlaceRule) -> u32 {
        let node = self.place(
            self.view.want(row, const { FieldSpan::of::<want::x>() }),
            self.view.want(row, const { FieldSpan::of::<want::y>() }),
            self.view.want(row, const { FieldSpan::of::<want::home>() }),
            place,
        );
        let first = self.view.shelf(const { Shelf::LeadPlace });
        let stands = self.view.tracked(const { Tracked::Stands });
        let probe = PlaceProbe {
            board: self.view.board.clone(),
            first,
            place: node,
        };
        let stand = partition_point::<PlaceProbe>(&probe, 0u32, stands);
        let mut found = max_word();
        if stand < stands && self.view.board.get(first + stand) == node {
            found = stand;
        }
        found
    }

    fn consider(&self, seeker: &Seeker, best: &mut Found, stall: u32) {
        let distance = gap(seeker.x, self.led(stall, const { Shelf::LeadX }))
            + gap(seeker.y, self.led(stall, const { Shelf::LeadY }));
        if distance <= best.bound {
            let trips = self.view.fare.trips(distance);
            let lot = mix(seeker.owner ^ mix(stall ^ self.round));
            if trips < best.trips || lot < best.lot {
                let cost = self.led(stall, const { Shelf::LeadPrice }) + trips * seeker.rate;
                if seeker
                    .welcome
                    .accepts(self.led(stall, const { Shelf::LeadKind }), cost)
                    && !lt(seeker.budget, ticks(cost, 0))
                {
                    best.stall = stall;
                    best.trips = trips;
                    best.lot = lot;
                    best.bound = min(best.bound, trips * self.view.fare.speed);
                }
            }
        }
    }

    fn price_aisle(&mut self, aisle: u32) {
        let stalls = self.view.tracked(const { Tracked::Stands });
        let first = aisle * const { AISLE_STALLS };
        if first < stalls {
            let mut cheapest = max_word();
            for stall in first..min(first + const { AISLE_STALLS }, stalls) {
                cheapest = min(cheapest, self.led(stall, const { Shelf::LeadPrice }));
            }
            let priced = self.view.shelf(const { Shelf::Aisle }) + aisle;
            self.view.board.set(priced, cheapest);
        }
    }

    fn beckons(&self, seeker: &Seeker, bound: u32, aisle: u32, stalls: u32) -> bool {
        let first = aisle * const { AISLE_STALLS };
        let last = min(first + const { AISLE_STALLS }, stalls) - 1;
        let west = self.led(first, const { Shelf::LeadX });
        let east = self.led(last, const { Shelf::LeadX });
        let distance = (max(seeker.x, west) - seeker.x) + (seeker.x - min(seeker.x, east));
        let least = self.led(aisle, const { Shelf::Aisle });
        distance <= bound && least + self.view.fare.trips(distance) * seeker.rate <= seeker.means
    }

    fn walk(&self, seeker: &Seeker, best: &mut Found, nearby: &Stretch, first: u32, step: u32) {
        let stalls = self.view.tracked(const { Tracked::Stands });
        let mut aisle = nearby.first / const { AISLE_STALLS } + first;
        let past = ceildiv(nearby.past, const { AISLE_STALLS });
        while aisle < past {
            if self.beckons(seeker, best.bound, aisle, stalls) {
                let opens = aisle * const { AISLE_STALLS };
                let from = max(opens, nearby.first);
                let to = min(opens + const { AISLE_STALLS }, nearby.past);
                for stall in from..to {
                    self.consider(seeker, best, stall);
                }
            }
            aisle += step;
        }
    }

    fn look_around(
        &self,
        seeker: &Seeker,
        best: &mut Found,
        nearby: &Stretch,
        members: &Members,
        #[fixed] search: StallSearch,
    ) {
        match const { search } {
            StallSearch::Scanning => {
                for stall in nearby.first..nearby.past {
                    self.consider(seeker, best, stall);
                }
            }
            StallSearch::Alone => self.walk(seeker, best, nearby, 0u32, 1u32),
            StallSearch::Together(mode) => {
                self.walk(seeker, best, nearby, members.unit, members.width);
                best.agree(members, mode);
            }
            StallSearch::Browsing => {}
        }
    }

    fn bargain(&self, seeker: &Seeker, best: &mut Found, stall: u32) {
        let distance = gap(seeker.x, self.led(stall, const { Shelf::LeadX }))
            + gap(seeker.y, self.led(stall, const { Shelf::LeadY }));
        let cost = self.led(stall, const { Shelf::LeadPrice })
            + self.view.fare.trips(distance) * seeker.rate;
        if distance <= self.view.fare.reach
            && cost < best.bound
            && seeker
                .welcome
                .accepts(self.led(stall, const { Shelf::LeadKind }), cost)
            && !lt(seeker.budget, ticks(cost, 0))
        {
            best.stall = stall;
            best.bound = cost;
        }
    }

    fn stalls_west_of(&self, x: u32, stalls: u32) -> u32 {
        let probe = PlaceProbe {
            board: self.view.board.clone(),
            first: self.view.shelf(const { Shelf::LeadX }),
            place: x,
        };
        partition_point::<PlaceProbe>(&probe, 0u32, stalls)
    }

    fn stalls_around(&self, x: u32, radius: u32, stalls: u32) -> Stretch {
        Stretch {
            first: self.stalls_west_of(x - min(x, radius), stalls),
            past: self.stalls_west_of(x + min(radius, max_word() - 1 - x) + 1, stalls),
        }
    }

    fn first_radius(&self, stalls: u32) -> u32 {
        select(
            stalls <= const { SCANNED_STALLS },
            self.view.fare.reach,
            min(self.view.fare.speed, self.view.fare.reach),
        )
    }

    fn wider(&self, radius: u32) -> u32 {
        min(
            select(radius > max_word() / 4, max_word(), radius * 4),
            self.view.fare.reach,
        )
    }

    fn nearest_stall(&self, row: u32, members: &Members, #[fixed] search: StallSearch) -> u32 {
        let welcome = self.view.welcome(row);
        let budget = self.view.wants.amount(
            self.view
                .want_at(row, const { FieldSpan::of::<want::budget>() }),
        );
        let cash = select(
            budget.extract(HIGH_WORD) == 0,
            budget.extract(LOW_WORD),
            max_word(),
        );
        let seeker = Seeker {
            means: min(cash, welcome.dearest()),
            owner: self
                .view
                .want(row, const { FieldSpan::of::<want::owner>() }),
            x: self.view.want(row, const { FieldSpan::of::<want::x>() }),
            y: self.view.want(row, const { FieldSpan::of::<want::y>() }),
            rate: self.view.want(row, const { FieldSpan::of::<want::rate>() }),
            welcome,
            budget,
        };
        let mut best = Found {
            stall: max_word(),
            trips: max_word(),
            lot: max_word(),
            bound: self.view.fare.reach,
        };
        let stalls = self.view.tracked(const { Tracked::Stands });
        match const { search } {
            StallSearch::Browsing => {
                let start = mix(seeker.owner ^ mix(self.round + 1)) % max(stalls, 1);
                best.bound = max_word();
                for step in 0..min(stalls, const { BROWSED_STALLS }) {
                    let stall = start + step;
                    self.bargain(
                        &seeker,
                        &mut best,
                        stall - select(stall < stalls, 0, stalls),
                    );
                }
            }
            _ => {
                let mut radius = self.first_radius(stalls);
                let mut seeking = true;
                while seeking {
                    let nearby = self.stalls_around(seeker.x, radius, stalls);
                    best.bound = radius;
                    self.look_around(&seeker, &mut best, &nearby, members, search);
                    seeking = best.stall == max_word() && radius < self.view.fare.reach;
                    radius = self.wider(radius);
                }
            }
        }
        best.stall
    }

    fn reachable_stall(
        &mut self,
        row: u32,
        members: &Members,
        #[fixed] search: StallSearch,
    ) -> u32 {
        let record = self.view.line(const { Line::GivenUp }) + row;
        let class = 1u32 << self.class;
        let given_up = self.view.board.get(record);
        let mut chosen = max_word();
        if self.round == 0 || given_up & class == 0 {
            chosen = self.nearest_stall(row, members, search);
            let others = given_up & (u32::MAX ^ class);
            if self.speaks(members, search) {
                self.view
                    .board
                    .set(record, select(chosen == max_word(), others | class, others));
            }
        }
        chosen
    }

    fn speaks(&self, members: &Members, #[fixed] search: StallSearch) -> bool {
        match const { search } {
            StallSearch::Together(_) => members.unit == 0,
            _ => true,
        }
    }

    fn led(&self, stand: u32, #[fixed] column: Shelf) -> u32 {
        self.view.board.get(self.view.shelf(column) + stand)
    }

    fn seek_at(
        &mut self,
        at: u32,
        members: &Members,
        #[fixed] place: PlaceRule,
        #[fixed] search: StallSearch,
    ) {
        if at < self.seekers() {
            self.seek(self.seeker(at), members, place, search);
        }
    }

    fn seek(
        &mut self,
        row: u32,
        members: &Members,
        #[fixed] place: PlaceRule,
        #[fixed] search: StallSearch,
    ) {
        let wanted = self.view.wants.amount(
            self.view
                .want_at(row, const { FieldSpan::of::<want::amount>() }),
        );
        let mut stand = max_word();
        let mut admitted = zero();
        if !equal(wanted, zero()) {
            stand = match const { place } {
                PlaceRule::Stalls => self.reachable_stall(row, members, search),
                _ => self.stand_at(row, place),
            };
            if stand != max_word() {
                let x = self.led(stand, const { Shelf::LeadX });
                let y = self.led(stand, const { Shelf::LeadY });
                let price = self.led(stand, const { Shelf::LeadPrice });
                let kind = self.led(stand, const { Shelf::LeadKind });
                let cost = self.view.cost(row, x, y, price, place);
                if self.view.welcome(row).accepts(kind, cost) {
                    let budget = self.view.wants.amount(
                        self.view
                            .want_at(row, const { FieldSpan::of::<want::budget>() }),
                    );
                    admitted = minimum(wanted, divide(budget, max(cost, 1)));
                }
            }
        }
        let chosen = self.view.line(const { Line::Stand }) + row;
        let allowed = self.view.line(const { Line::Admitted }) + row * const { TICK_WORDS as u32 };
        if self.speaks(members, search) {
            self.view.board.set(chosen, stand);
            self.view.board.set_amount(allowed, admitted);
        }
    }

    fn keenest(&self, stand: u32, #[fixed] prices: PriceOrder, line: u32) -> u32 {
        let crowd = self.view.crowd(stand);
        let mut keenest = max_word();
        if crowd.past > 0 {
            let at = match const { prices } {
                PriceOrder::CheapestFirst => crowd.past - 1,
                PriceOrder::DearestFirst => crowd.first,
            };
            keenest = self.view.board.get(self.view.queue(line) + at);
        }
        keenest
    }

    fn on_offer(
        &self,
        at: u32,
        line: u32,
        #[fixed] place: PlaceRule,
        #[fixed] prices: PriceOrder,
    ) -> Ticks {
        let row = self.view.listed(at);
        let keenest = self.keenest(self.view.stand_of_offer(at), prices, line);
        let mut offered = zero();
        if keenest != max_word() {
            let cost = self.view.cost(
                keenest,
                self.view
                    .supply(row, const { FieldSpan::of::<supply::x>() }),
                self.view
                    .supply(row, const { FieldSpan::of::<supply::y>() }),
                self.view
                    .supply(row, const { FieldSpan::of::<supply::price>() }),
                place,
            );
            let kind = self
                .view
                .supply(row, const { FieldSpan::of::<supply::kind>() });
            if self.view.welcome(keenest).tolerates(kind, cost) {
                offered = self.view.supplies.amount(self.view.stock_at(row));
            }
        }
        offered
    }

    fn keenness(&self, row: u32) -> u32 {
        let wanted = self.view.wants.amount(
            self.view
                .want_at(row, const { FieldSpan::of::<want::amount>() }),
        );
        let mut keenness = 0u32;
        if !equal(wanted, zero()) {
            keenness = self.view.welcome(row).dearest();
        }
        keenness
    }

    pub(super) fn join(
        &mut self,
        tally: &mut Tally<u32>,
        part: &Part,
        target: u32,
        kept: u32,
        members: &Members,
    ) -> Joined {
        let waiting = Chunk::of(part.count, members);
        let mut joining = 0u32;
        let mut keenest = 0u32;
        let mut resigned = 0u32;
        for at in waiting.start..waiting.end {
            let row = self.seeker(part.start + at);
            let keenness = self.keenness(row);
            if self.view.stand_of_want(row) != max_word() {
                joining += 1;
                keenest = max(keenest, keenness);
            } else {
                resigned = max(resigned, keenness);
            }
        }
        let keenest = workgroup::reduce::<u32>(keenest, Reduction::Maximum, members);
        let resigned = workgroup::reduce::<u32>(resigned, Reduction::Maximum, members);
        let joined = tally.prefix(joining, members);
        let mut next = joined.inclusive - joining;
        for at in waiting.start..waiting.end {
            let row = self.seeker(part.start + at);
            if self.view.stand_of_want(row) != max_word() {
                self.view.board.set(target + next, row);
                self.view.board.set(kept + next, row);
                next += 1;
            }
        }
        hand_over();
        Joined {
            count: joined.total,
            keenest,
            resigned,
        }
    }

    pub(super) fn line_passes(&self) -> u32 {
        let stands = self.view.tracked(const { Tracked::Stands });
        ceildiv(32 - (max(stands, 1) - 1).leading_zeros(), DIGIT_BITS)
    }

    pub(super) fn sort_line(
        &mut self,
        sorter: &mut RowSorter,
        line: &Part,
        passes: u32,
        members: &Members,
    ) {
        for pass in 0..passes {
            let row_pass = RowPass {
                source: self.view.queue(pass) + line.start,
                target: self.view.queue(pass + 1) + line.start,
                count: line.count,
                shift: pass * DIGIT_BITS,
            };
            let keys = self.view.line(const { Line::Stand });
            sorter.pass(
                &mut self.view.board,
                keys,
                const { 0u32 },
                row_pass,
                members,
            );
        }
    }

    pub(super) fn close_line(&mut self, joined: &Joined, side: u32, calls: &CallInput, stand: u32) {
        if self.view.tracked(const { Tracked::Shown }) > 0 {
            let before = select(
                self.everyone_seeks(),
                0,
                self.view.tracked(const { Tracked::Resigned }),
            );
            let resigned = max(before, joined.resigned);
            self.view.track(const { Tracked::Resigned }, resigned);
            self.view
                .track(const { Tracked::Keenest }, max(resigned, joined.keenest));
        }
        self.view.track(const { Tracked::Queued }, joined.count);
        self.view.track(const { Tracked::Line }, side % 2);
        calls.call(stand, self.slots(), const { Call::Trade as usize });
    }

    fn line_up(&mut self, calls: &CallInput, members: &Members) {
        let mut sorter = RowSorter::idle();
        let mut totals = Tally::<u64>::idle();
        let everyone = Part {
            start: 0,
            count: self.seekers(),
        };
        let joined = self.join(
            &mut sorter.tally,
            &everyone,
            self.view.queue(0),
            self.seeking(self.round + 1),
            members,
        );
        let passes = self.line_passes();
        let line = Part {
            start: 0,
            count: joined.count,
        };
        self.sort_line(&mut sorter, &line, passes, members);
        let queue = self.view.queue(passes);
        let crowd = Chunk::of(joined.count, members);
        let mut claimed = 0u64;
        for at in crowd.start..crowd.end {
            let row = self.view.board.get(queue + at);
            let stand = self.view.stand_of_want(row);
            if self.leads_line(queue, at) {
                let first = self.view.shelf(const { Shelf::LineFirst }) + stand;
                self.view.board.set(first, at);
            }
            if self.ends_line(queue, at, joined.count) {
                let past = self.view.shelf(const { Shelf::LinePast }) + stand;
                self.view.board.set(past, at + 1);
            }
            claimed += self.admitted(row);
        }
        let mut through = totals.prefix(claimed, members).inclusive - claimed;
        for at in crowd.start..crowd.end {
            through += self.admitted(self.view.board.get(queue + at));
            let claims = self.view.line(const { Line::Claimed }) + at * const { TICK_WORDS as u32 };
            self.view.board.set_amount(claims, wide(through));
        }
        hand_over();
        if members.unit == 0 {
            self.close_line(&joined, passes, calls, members.part);
        }
    }

    pub(super) fn leads_line(&self, queue: u32, at: u32) -> bool {
        let mut leads = at == 0;
        if at > 0 {
            leads = self.view.stand_of_want(self.view.board.get(queue + at - 1))
                != self.view.stand_of_want(self.view.board.get(queue + at));
        }
        leads
    }

    pub(super) fn ends_line(&self, queue: u32, at: u32, count: u32) -> bool {
        let mut ends = at + 1 == count;
        if !ends {
            ends = self.view.stand_of_want(self.view.board.get(queue + at + 1))
                != self.view.stand_of_want(self.view.board.get(queue + at));
        }
        ends
    }

    pub(super) fn stock_shelf(
        &mut self,
        part: &Part,
        members: &Members,
        #[fixed] place: PlaceRule,
        #[fixed] prices: PriceOrder,
    ) -> u64 {
        let line = self.view.tracked(const { Tracked::Line });
        let shelf = Chunk::of(part.count, members);
        let mut offered = 0u64;
        for at in part.start + shelf.start..part.start + shelf.end {
            let stock = self.on_offer(at, line, place, prices);
            let offers =
                self.view.shelf(const { Shelf::Offered }) + at * const { TICK_WORDS as u32 };
            self.view.board.set_amount(offers, stock);
            offered += native(stock);
        }
        offered
    }

    pub(super) fn offered(&self, part: &Part, members: &Members) -> u64 {
        let offers = self.view.shelf(const { Shelf::Offered });
        let shelf = Chunk::of(part.count, members);
        (shelf.start..shelf.end).fold(0u64, |total, at| {
            total
                + self
                    .view
                    .board
                    .wide(offers + (part.start + at) * const { TICK_WORDS as u32 })
        })
    }

    pub(super) fn total_shelf(&mut self, part: &Part, before: u64, members: &Members) {
        let shelf = Chunk::of(part.count, members);
        let mut through = before;
        for at in part.start + shelf.start..part.start + shelf.end {
            let offers =
                self.view.shelf(const { Shelf::Offered }) + at * const { TICK_WORDS as u32 };
            through += self.view.board.wide(offers);
            self.view.board.set_amount(offers, wide(through));
        }
    }

    fn offer(&mut self, members: &Members, #[fixed] place: PlaceRule, #[fixed] prices: PriceOrder) {
        let mut totals = Tally::<u64>::idle();
        let shelf = Part {
            start: 0,
            count: self.facing(),
        };
        let offered = self.stock_shelf(&shelf, members, place, prices);
        let before = totals.prefix(offered, members).inclusive - offered;
        self.total_shelf(&shelf, before, members);
    }

    pub(super) fn admitted(&self, row: u32) -> u64 {
        self.view
            .board
            .wide(self.view.line(const { Line::Admitted }) + row * const { TICK_WORDS as u32 })
    }

    fn claimed_before(&self, at: u32) -> Ticks {
        cut_before(
            &self.view.board,
            self.view.line(const { Line::Claimed }),
            0u32,
            at,
        )
    }

    fn offered_before(&self, at: u32) -> Ticks {
        cut_before(
            &self.view.board,
            self.view.shelf(const { Shelf::Offered }),
            0u32,
            at,
        )
    }

    fn ration_claim(&mut self, at: u32, #[fixed] wants: Sharing) {
        let stand = self.view.stand_of_want(self.view.queued(at));
        let crowd = self.view.crowd(stand);
        let before = self.claimed_before(crowd.first);
        let mut through = minus(self.claimed_before(at + 1), before);
        match const { wants } {
            Sharing::InTurn => (),
            Sharing::ProRata | Sharing::CheapestFirst => {
                let stall = self.view.stall(stand);
                let wanted = minus(self.claimed_before(crowd.past), before);
                let offered = minus(
                    self.offered_before(stall.past),
                    self.offered_before(stall.first),
                );
                through = share(through, minimum(offered, wanted), wanted);
            }
        }
        let cuts = self.view.line(const { Line::Cut }) + at * const { TICK_WORDS as u32 };
        self.view.board.set_amount(cuts, through);
    }

    fn demand(&self, stand: u32, offered: Ticks, #[fixed] wants: Sharing) -> Ticks {
        let crowd = self.view.crowd(stand);
        let wanted = minus(
            self.claimed_before(crowd.past),
            self.claimed_before(crowd.first),
        );
        match const { wants } {
            Sharing::InTurn => wanted,
            Sharing::ProRata | Sharing::CheapestFirst => minimum(offered, wanted),
        }
    }

    fn ration_offer(&mut self, at: u32, #[fixed] wants: Sharing, #[fixed] supplies: Sharing) {
        let stand = self.view.stand_of_offer(at);
        let stall = self.view.stall(stand);
        let opening = self.offered_before(stall.first);
        let mut through = minus(self.offered_before(at + 1), opening);
        match const { supplies } {
            Sharing::InTurn => (),
            Sharing::ProRata | Sharing::CheapestFirst => {
                let all = minus(self.offered_before(stall.past), opening);
                let demand = self.demand(stand, all, wants);
                let mut before = zero();
                let mut offered = all;
                if const { supplies == Sharing::CheapestFirst } {
                    let price = self.view.supply(
                        self.view.listed(at),
                        const { FieldSpan::of::<supply::price>() },
                    );
                    let first = self.view.tier(&stall, price, const { TierEnd::First });
                    let past = self.view.tier(&stall, price, const { TierEnd::Past });
                    before = minus(self.offered_before(first), opening);
                    offered = minus(minus(self.offered_before(past), opening), before);
                }
                let served = minimum(positive(demand, before), offered);
                through = plus(
                    minimum(demand, before),
                    share(minus(through, before), served, offered),
                )
                .value;
            }
        }
        let cuts = self.view.shelf(const { Shelf::Cut }) + at * const { TICK_WORDS as u32 };
        self.view.board.set_amount(cuts, through);
    }

    fn asking(&self, want: u32, offer: u32) -> u32 {
        let distance = self.view.distance(
            want,
            self.view
                .supply(offer, const { FieldSpan::of::<supply::x>() }),
            self.view
                .supply(offer, const { FieldSpan::of::<supply::y>() }),
        );
        let delivered = self
            .view
            .supply(offer, const { FieldSpan::of::<supply::price>() })
            + self.view.fare.trips(distance)
                * self
                    .view
                    .want(want, const { FieldSpan::of::<want::rate>() });
        let kind = self
            .view
            .supply(offer, const { FieldSpan::of::<supply::kind>() });
        let agreed =
            distance <= self.view.fare.reach && self.view.welcome(want).accepts(kind, delivered);
        select(agreed, delivered, max_word())
    }

    fn afforded(&self, want: u32, units: Ticks, price: u32, amount: Ticks) -> Ticks {
        let mut afforded = amount;
        let share = divide(
            self.view.wants.amount(
                self.view
                    .want_at(want, const { FieldSpan::of::<want::budget>() }),
            ),
            units.extract(LOW_WORD),
        );
        let bounded = units.extract(HIGH_WORD) == 0 && share.extract(HIGH_WORD) == 0;
        if bounded && share.extract(LOW_WORD) < price {
            afforded = bounded_product_ratio(share, amount, ticks(price, 0));
        }
        afforded
    }

    fn agreed(&self, claim: u32, offer: u32, from: Ticks) -> Agreement {
        let want = self.view.queued(claim);
        let price = self.asking(want, self.view.listed(offer));
        let mut agreement = Agreement {
            amount: zero(),
            cost: zero(),
        };
        if price != max_word() {
            let cuts = self.view.line(const { Line::Cut });
            let crowd = self.view.crowd(self.view.stand_of_want(want));
            let claimed = cut(&self.view.board, cuts, claim);
            let units = minus(
                claimed,
                cut_before(&self.view.board, cuts, crowd.first, claim),
            );
            let stocked = cut(
                &self.view.board,
                self.view.shelf(const { Shelf::Cut }),
                offer,
            );
            let until = minimum(claimed, stocked);
            agreement.amount = self.afforded(want, units, price, minus(until, from));
            agreement.cost = times(agreement.amount, price).value;
        }
        agreement
    }

    fn fill_slot(&mut self, slot: u32, agreement: &Agreement) {
        let amounts =
            self.view.meeting(const { Meeting::Amount }) + slot * const { TICK_WORDS as u32 };
        let costs = self.view.meeting(const { Meeting::Cost }) + slot * const { TICK_WORDS as u32 };
        self.view.board.set_amount(amounts, agreement.amount);
        self.view.board.set_amount(costs, agreement.cost);
    }

    fn meet(&mut self, slot: u32, claim: u32, offer: u32, from: Ticks) {
        let claims = self.view.meeting(const { Meeting::Claim }) + slot;
        let offers = self.view.meeting(const { Meeting::Offer }) + slot;
        self.view.board.set(claims, claim);
        self.view.board.set(offers, offer);
        let agreement = self.agreed(claim, offer, from);
        self.fill_slot(slot, &agreement);
    }

    fn leave_empty(&mut self, slot: u32) {
        let nothing = Agreement {
            amount: zero(),
            cost: zero(),
        };
        self.fill_slot(slot, &nothing);
    }

    fn meet_claim(&mut self, at: u32) {
        let stand = self.view.stand_of_want(self.view.queued(at));
        let crowd = self.view.crowd(stand);
        let stall = self.view.stall(stand);
        let claims = self.view.line(const { Line::Cut });
        let from = cut_before(&self.view.board, claims, crowd.first, at);
        let slot = at + self.view.offer_point(&stall, from, const { CutEnd::Start });
        let offer = self
            .view
            .offer_point(&stall, from, const { CutEnd::Finish });
        let mut meets = !equal(from, cut(&self.view.board, claims, at)) && offer < stall.past;
        if meets {
            meets = lt(
                cut_before(
                    &self.view.board,
                    self.view.shelf(const { Shelf::Cut }),
                    stall.first,
                    offer,
                ),
                from,
            );
        }
        let slots = self.view.line(const { Line::Slot }) + at;
        self.view.board.set(slots, slot);
        if meets {
            self.meet(slot, at, offer, from);
        } else {
            self.leave_empty(slot);
        }
    }

    fn claims_started(&self, stand: u32, crowd: &Stretch, point: Ticks) -> u32 {
        if crowd.past > 0 {
            self.view.claim_point(
                crowd,
                plus(point, ticks(1u32, 0u32)).value,
                const { CutEnd::Start },
            )
        } else {
            let probe = QueueProbe {
                view: self.view.clone(),
                stand,
            };
            partition_point::<QueueProbe>(
                &probe,
                0u32,
                self.view.tracked(const { Tracked::Queued }),
            )
        }
    }

    fn meet_offer(&mut self, at: u32) {
        let stand = self.view.stand_of_offer(at);
        let crowd = self.view.crowd(stand);
        let stall = self.view.stall(stand);
        let offers = self.view.shelf(const { Shelf::Cut });
        let from = cut_before(&self.view.board, offers, stall.first, at);
        let claim = self
            .view
            .claim_point(&crowd, from, const { CutEnd::Finish });
        let meets = !equal(from, cut(&self.view.board, offers, at)) && claim < crowd.past;
        let slot = at + self.claims_started(stand, &crowd, from);
        let slots = self.view.shelf(const { Shelf::Slot }) + at;
        self.view.board.set(slots, slot);
        if meets {
            self.meet(slot, claim, at, from);
        } else {
            self.leave_empty(slot);
        }
    }

    pub(super) fn facing(&self) -> u32 {
        select(
            self.view.tracked(const { Tracked::Queued }) > 0,
            self.view.tracked(const { Tracked::Shown }),
            0,
        )
    }

    pub(super) fn slots(&self) -> u32 {
        self.view.tracked(const { Tracked::Queued }) + self.facing()
    }

    pub(super) fn count_trades(&self, part: &Part, members: &Members) -> Dealt {
        let amounts = self.view.meeting(const { Meeting::Amount });
        let costs = self.view.meeting(const { Meeting::Cost });
        let chunk = Chunk::of(part.count, members);
        let mut dealt = Dealt::nothing();
        for slot in part.start + chunk.start..part.start + chunk.end {
            let amount = self
                .view
                .board
                .amount(amounts + slot * const { TICK_WORDS as u32 });
            dealt.served += native(amount);
            dealt.spent += self
                .view
                .board
                .wide(costs + slot * const { TICK_WORDS as u32 });
            dealt.trades += (!equal(amount, zero())) as u32;
        }
        dealt
    }

    pub(super) fn book_trades(&mut self, part: &Part, before: &Dealt, members: &Members) {
        let amounts = self.view.meeting(const { Meeting::Amount });
        let costs = self.view.meeting(const { Meeting::Cost });
        let chunk = Chunk::of(part.count, members);
        let mut served_through = before.served;
        let mut spent_through = before.spent;
        let mut next = before.trades;
        for slot in part.start + chunk.start..part.start + chunk.end {
            let amount_at = amounts + slot * const { TICK_WORDS as u32 };
            let cost_at = costs + slot * const { TICK_WORDS as u32 };
            let amount = self.view.board.amount(amount_at);
            if !equal(amount, zero()) {
                let claim = self
                    .view
                    .board
                    .get(self.view.meeting(const { Meeting::Claim }) + slot);
                let offer = self
                    .view
                    .board
                    .get(self.view.meeting(const { Meeting::Offer }) + slot);
                let trade = Trade {
                    claim: self.view.want(
                        self.view.queued(claim),
                        const { FieldSpan::of::<want::owner>() },
                    ),
                    offer: self.view.supply(
                        self.view.listed(offer),
                        const { FieldSpan::of::<supply::owner>() },
                    ),
                    amount,
                };
                self.enter(next, trade);
                next += 1;
            }
            served_through += native(amount);
            spent_through += self.view.board.wide(cost_at);
            self.view.board.set_amount(amount_at, wide(served_through));
            self.view.board.set_amount(cost_at, wide(spent_through));
        }
    }

    fn enter(&mut self, row: u32, trade: Trade) {
        let claim = self.first_booked + const { FieldSpan::of::<trade::claim>().start } * self.room;
        let offer = self.first_booked + const { FieldSpan::of::<trade::offer>().start } * self.room;
        let amount =
            self.first_booked + const { FieldSpan::of::<trade::amount>().start } * self.room;
        if row < self.room {
            self.book.set(claim + row, trade.claim);
            self.book.set(offer + row, trade.offer);
            self.book
                .set_amount(amount + row * const { TICK_WORDS as u32 }, trade.amount);
        }
    }

    pub(super) fn close_book(&mut self, booked: u32, trades: u32) {
        let round = self.view.tracked(const { Tracked::RoundTrades });
        self.view.track(const { Tracked::Trades }, booked + trades);
        self.view
            .track(const { Tracked::RoundTrades }, round + trades);
        self.view.mark(self.mark, booked + trades);
    }

    fn record(&mut self, members: &Members) {
        let mut totals = Tally::<u64>::idle();
        let mut counts = Tally::<u32>::idle();
        let booked = self.view.tracked(const { Tracked::Trades });
        let slots = Part {
            start: 0,
            count: self.slots(),
        };
        let mine = self.count_trades(&slots, members);
        let served = totals.prefix(mine.served, members).inclusive;
        let spent = totals.prefix(mine.spent, members).inclusive;
        let met = counts.prefix(mine.trades, members);
        self.book_trades(
            &slots,
            &Dealt {
                trades: booked + met.inclusive - mine.trades,
                served: served - mine.served,
                spent: spent - mine.spent,
            },
            members,
        );
        hand_over();
        if members.unit == 0 {
            self.close_book(booked, met.total);
        }
    }

    fn between(&self, totals: u32, slots: u32, at: u32, rows: u32) -> Ticks {
        let mut past = self.view.tracked(const { Tracked::Queued })
            + self.view.tracked(const { Tracked::Shown });
        if at + 1 < rows {
            past = self.view.board.get(slots + at + 1);
        }
        let first = self.view.board.get(slots + at);
        minus(
            cut_before(&self.view.board, totals, 0u32, past),
            cut_before(&self.view.board, totals, 0u32, first),
        )
    }

    fn settle_claim(&mut self, at: u32) {
        let row = self.view.queued(at);
        let slots = self.view.line(const { Line::Slot });
        let rows = self.view.tracked(const { Tracked::Queued });
        let served = self.between(
            self.view.meeting(const { Meeting::Amount }),
            slots,
            at,
            rows,
        );
        let spent = self.between(self.view.meeting(const { Meeting::Cost }), slots, at, rows);
        let wanted = self
            .view
            .want_at(row, const { FieldSpan::of::<want::amount>() });
        let budget = self
            .view
            .want_at(row, const { FieldSpan::of::<want::budget>() });
        let open = minus(self.view.wants.amount(wanted), served);
        let kept = minus(self.view.wants.amount(budget), spent);
        self.view.wants.set_amount(wanted, open);
        self.view.wants.set_amount(budget, kept);
    }

    fn settle_offer(&mut self, at: u32) {
        let row = self.view.listed(at);
        let sold = self.between(
            self.view.meeting(const { Meeting::Amount }),
            self.view.shelf(const { Shelf::Slot }),
            at,
            self.view.tracked(const { Tracked::Shown }),
        );
        let stock = self.view.stock_at(row);
        let left = minus(self.view.supplies.amount(stock), sold);
        self.view.supplies.set_amount(stock, left);
    }
}

#[value]
struct Agreement {
    amount: Ticks,
    cost: Ticks,
}

#[value]
struct Seeker {
    owner: u32,
    x: u32,
    y: u32,
    rate: u32,
    welcome: Welcome,
    budget: Ticks,
    means: u32,
}

#[value]
struct Found {
    stall: u32,
    trips: u32,
    lot: u32,
    bound: u32,
}

#[calculation]
impl Found {
    fn agree(&mut self, members: &Members, #[fixed] mode: ScanMode) {
        let trips = scan_minimum(self.trips, mode, members);
        let lot = scan_minimum(
            select(self.trips == trips, self.lot, max_word()),
            mode,
            members,
        );
        let leads = self.trips == trips && self.lot == lot;
        self.stall = scan_minimum(select(leads, self.stall, max_word()), mode, members);
        self.trips = trips;
        self.lot = lot;
    }
}

#[value]
struct QueueProbe {
    view: ClimbView,
    stand: u32,
}

#[calculation]
impl SortedProbe for QueueProbe {
    fn precedes(&self, index: u32) -> bool {
        self.view.stand_of_want(self.view.queued(index)) < self.stand
    }
}

#[calculation]
pub(super) fn wide(value: u64) -> Ticks {
    ticks(value as u32, (value >> 32) as u32)
}

#[system(threads)]
pub(super) fn raise_stalls(
    input: Config<SquareInput>,
    calls: Config<CallInput>,
    rules: Config<ShelfRules>,
    members: Members,
) {
    let rules = rules.value;
    ClimbInput::at(&input.value.square, members.part).raise(
        &calls.value,
        &members,
        const { rules.place },
        const { rules.prices },
    );
}

#[system(threads)]
pub(super) fn price_aisles(input: Config<SquareInput>, members: Members) {
    ClimbInput::at(&input.value.square, members.part).price_aisle(members.item);
}

#[system(threads)]
pub(super) fn seek_stall(input: Config<SquareInput>, rules: Config<SearchRules>, members: Members) {
    let rules = rules.value;
    let at = match const { rules.search } {
        StallSearch::Together(_) => members.group,
        _ => members.item,
    };
    ClimbInput::at(&input.value.square, members.part).seek_at(
        at,
        &members,
        const { rules.place },
        const { rules.search },
    );
}

#[system(threads)]
pub(super) fn line_up(input: Config<SquareInput>, calls: Config<CallInput>, members: Members) {
    ClimbInput::at(&input.value.square, members.part).line_up(&calls.value, &members);
}

#[system(threads)]
pub(super) fn offer_stock(input: Config<SquareInput>, rules: Config<ShelfRules>, members: Members) {
    let rules = rules.value;
    ClimbInput::at(&input.value.square, members.part).offer(
        &members,
        const { rules.place },
        const { rules.prices },
    );
}

#[system(threads)]
pub(super) fn ration(input: Config<SquareInput>, rules: Config<SharingRules>, members: Members) {
    let rules = rules.value;
    let mut climb = ClimbInput::at(&input.value.square, members.part);
    let queued = climb.view.tracked(const { Tracked::Queued });
    let shown = climb.facing();
    let row = members.item;
    if row < queued {
        climb.ration_claim(row, const { rules.wants });
    } else if row < queued + shown {
        climb.ration_offer(
            row - queued,
            const { rules.wants },
            const { rules.supplies },
        );
    }
}

#[system(threads)]
pub(super) fn meet(input: Config<SquareInput>, members: Members) {
    let mut climb = ClimbInput::at(&input.value.square, members.part);
    let queued = climb.view.tracked(const { Tracked::Queued });
    let shown = climb.facing();
    let row = members.item;
    if row < queued {
        climb.meet_claim(row);
    } else if row < queued + shown {
        climb.meet_offer(row - queued);
    }
}

#[system(threads)]
pub(super) fn record_trades(input: Config<SquareInput>, members: Members) {
    ClimbInput::at(&input.value.square, members.part).record(&members);
}

#[system(threads)]
pub(super) fn settle(input: Config<SquareInput>, members: Members) {
    let mut climb = ClimbInput::at(&input.value.square, members.part);
    let queued = climb.view.tracked(const { Tracked::Queued });
    let shown = climb.facing();
    let row = members.item;
    if row < queued {
        climb.settle_claim(row);
    } else if row < queued + shown {
        climb.settle_offer(row - queued);
    }
}

pub(super) struct Grounds {
    pub place: PlaceRule,
    pub choosing: Choosing,
    pub node_of: Option<GpuBuffer>,
    pub scale: u32,
    pub bits: u32,
    pub shortest_trip: u32,
}
