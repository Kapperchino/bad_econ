use super::climb::{
    AISLE_STALLS, Audience, Call, Grounds, Line, Meeting, SearchRules, SearchRulesLaunch, Seeking,
    SharingRules, SharingRulesLaunch, Shelf, ShelfRules, ShelfRulesLaunch, SquareInput,
    SquareInputLaunch, StallSearch, Tracked, line_up, meet, offer_stock, price_aisles,
    raise_stalls, ration, record_trades, seek_stall, settle,
};
use super::crews::{
    Hands, book_trades, count_trades, merge_lines, muster_buyers, offer_shelves, seat_buyers,
    shelve_stalls, stock_stalls, total_offers,
};
use super::forecast::Listed;
use super::terms::{Fare, PriceOrder, Sharing, Trade};
use crate::stream::{Record, StreamStore, starts};
use crate::system;
use bad_econ_compute::{
    Device,
    gpu::{device::WordRange, tensor::word_slice},
    parallel::crew::DIGIT_BITS,
    storage::tiles::Words,
    system::{
        AsBufferArg, Binding, CallInput, Calls, Config, Members, Program, Rows, Tiling, dispatch,
    },
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub(super) enum Plot {
    Wants = 0,
    Buyers = 1,
    Supplies = 2,
    Sellers = 3,
    Arranged = 4,
    Board = 5,
    Shelf = 6,
    Line = 7,
    State = 8,
    Book = 9,
    Room = 10,
    Passes = 11,
    Scale = 12,
    Classes = 13,
    Tallies = 14,
    Selling = 15,
    Buying = 16,
    Booking = 17,
    WantRows = 18,
    SupplyRows = 19,
    End = 20,
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SquareView {
    pub wants: Words,
    pub supplies: Words,
    pub board: Words,
    pub state: Words,
    pub book: Words,
    pub arranged: Words,
    pub node_of: Words,
    table: Words,
    plots: u32,
    pub shortest_trip: u32,
    pub fare: Fare,
    pub class: u32,
    pub round: u32,
    pub audience: u32,
    pub rung: u32,
}

#[cube]
impl SquareView {
    pub fn plot(&self, stand: u32, #[comptime] plot: Plot) -> u32 {
        self.table
            .get(self.plots + stand * comptime!(Plot::End as u32) + comptime!(plot as u32))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Terms {
    pub wants: Sharing,
    pub supplies: Sharing,
    pub prices: PriceOrder,
    pub fare: Fare,
}

#[derive(Clone, Copy)]
pub(super) struct Standing {
    pub level: usize,
    pub class: usize,
    pub round: usize,
    pub rung: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Allowance {
    pub each: usize,
    pub spare: usize,
}

impl Allowance {
    pub const LIKELY: Self = Self {
        each: 4,
        spare: 1 << 12,
    };
    pub const EVERY: Self = Self {
        each: usize::MAX,
        spare: 0,
    };

    fn trades(self, traders: usize) -> usize {
        self.each.saturating_mul(traders).saturating_add(self.spare)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Booking {
    pub rungs: usize,
    pub allowance: Allowance,
}

pub(super) struct Sellers {
    pub first: usize,
    pub listed: Listed,
    pub counted: usize,
    pub spots: usize,
    pub places: Vec<Option<usize>>,
}

pub(super) struct Trader<'a> {
    pub first: usize,
    pub buyers: Listed,
    pub counted: usize,
    pub sellers: Vec<&'a Sellers>,
    pub routes: &'a [Route],
    pub grounds: &'a [Grounds],
}

impl Trader<'_> {
    fn stalls(&self) -> usize {
        self.sellers
            .iter()
            .map(|sellers| sellers.listed.room)
            .max()
            .unwrap_or(0)
    }

    fn buying(&self) -> Hands {
        Hands::at_stalls(self.buyers.expected, self.stalls()).within(self.routes[0].buying)
    }

    fn selling(&self, class: usize) -> Hands {
        Hands::over(self.sellers[class].listed.expected).within(self.routes[class].selling)
    }

    fn booking(&self, class: usize) -> Hands {
        Hands::over(self.everyone(class).expected).within(self.routes[class].booking)
    }

    fn everyone(&self, class: usize) -> Listed {
        let sellers = self.sellers[class].listed;
        Listed {
            expected: self.buyers.expected + sellers.expected,
            room: self.buyers.room + sellers.room,
        }
    }

    fn board_words(&self) -> usize {
        let (shelf, line) = (self.stalls() + 1, self.buyers.room + 1);
        Shelf::End as usize * shelf
            + Line::End as usize * line
            + Meeting::End as usize * (shelf + line)
    }

    fn climbs(&self, rungs: usize) -> usize {
        rungs * self.sellers.len()
    }

    fn room(&self, booking: Booking) -> usize {
        let traders = self.buyers.room + self.stalls();
        let most = self.climbs(booking.rungs) * traders;
        booking.allowance.trades(traders).min(most)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Breadth {
    Narrow,
    Wide,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Route {
    pub selling: Breadth,
    buying: Breadth,
    booking: Breadth,
    splitting: Breadth,
    seeking: Seeking,
}

impl Route {
    pub fn all(buyers: Listed, sellers: &[Listed]) -> Vec<Self> {
        let stalls = sellers.iter().map(|sellers| sellers.room).max();
        sellers
            .iter()
            .filter(|sellers| buyers.room > 0 && sellers.room > 0)
            .map(|sellers| Self::among(buyers.expected, stalls.unwrap_or(0), sellers.expected))
            .collect()
    }

    fn among(buyers: usize, stalls: usize, sellers: usize) -> Self {
        Self {
            selling: Hands::over(sellers).breadth(),
            buying: Hands::at_stalls(buyers, stalls).breadth(),
            booking: Hands::over(buyers + sellers).breadth(),
            splitting: Hands::at_stalls(usize::MAX, stalls).breadth(),
            seeking: Seeking::among(buyers, sellers),
        }
    }

    pub fn joins(self, other: Self) -> bool {
        self.splitting == other.splitting && self.seeking.joins(other.seeking)
    }

    pub fn widest(self, other: Self) -> Self {
        Self {
            selling: self.selling.max(other.selling),
            buying: self.buying.max(other.buying),
            booking: self.booking.max(other.booking),
            seeking: self.seeking.max(other.seeking),
            ..self
        }
    }
}

struct Lane {
    searches: Vec<StallSearch>,
    programs: Vec<SearchProgram>,
}

struct SearchProgram {
    search: StallSearch,
    program: Program,
}

impl Lane {
    fn at(&self, level: usize) -> &SearchProgram {
        self.programs
            .iter()
            .find(|program| program.search == self.searches[level])
            .expect("every level has a program")
    }
}

pub(super) struct Goods {
    pub wants: CubeTensor,
    pub supplies: CubeTensor,
    pub arranged: CubeTensor,
    pub wanted: CubeTensor,
    pub stocked: CubeTensor,
}

const NOBODY: u32 = u32::MAX;

#[derive(CubeType, CubeLaunch)]
struct SeatInput {
    table: Words,
    wanted: Words,
    stocked: Words,
    plots: u32,
}

#[cube]
fn counted(counts: &Words, at: u32) -> u32 {
    let mut count = 0u32;
    if at != comptime!(NOBODY) {
        count = counts.get(at);
    }
    count
}

#[system(threads)]
fn seat_traders(input: Config<SeatInput>, members: Members) {
    let mut input = input.value;
    let plot = members.item;
    if plot < input.plots {
        let buyers = plot * comptime!(Plot::End as u32) + comptime!(Plot::Buyers as u32);
        let sellers = plot * comptime!(Plot::End as u32) + comptime!(Plot::Sellers as u32);
        let wanting = counted(&input.wanted, input.table.get(buyers));
        let stocking = counted(&input.stocked, input.table.get(sellers));
        input.table.set(buyers, wanting);
        input.table.set(sellers, stocking);
    }
}

pub(super) struct Square<'a> {
    device: &'a Device,
    goods: Goods,
    board: CubeTensor,
    state: CubeTensor,
    book: CubeTensor,
    tallies: CubeTensor,
    unmapped: CubeTensor,
    table: CubeTensor,
    calls: CubeTensor,
    lanes: Vec<Lane>,
    stands: usize,
    levels: usize,
    marks: Vec<std::ops::Range<usize>>,
    books: Vec<StreamStore>,
    terms: Terms,
}

impl<'a> Square<'a> {
    pub fn new(
        device: &'a Device,
        goods: Goods,
        traders: &[Trader<'_>],
        booking: Booking,
        terms: Terms,
    ) -> Self {
        let rungs = booking.rungs;
        let classes = traders
            .iter()
            .map(|trader| trader.sellers.len())
            .max()
            .unwrap_or(0);
        let levels = traders.first().map_or(0, |trader| trader.grounds.len());
        let boards = starts(traders.iter().map(Trader::board_words));
        let states = starts(
            traders
                .iter()
                .map(|trader| Tracked::Marks as usize + trader.climbs(rungs)),
        );
        let books = starts(
            traders
                .iter()
                .map(|trader| StreamStore::raw_words(Trade::WORDS, trader.room(booking))),
        );
        let tallies = starts(
            traders
                .iter()
                .map(|trader| trader.buying().tally_words(trader.stalls())),
        );
        let book = device.empty(books[traders.len()].max(1));
        let stores = traders
            .iter()
            .zip(&books)
            .map(|(trader, &first)| {
                let room = trader.room(booking);
                let words = StreamStore::raw_words(Trade::WORDS, room);
                StreamStore::over(
                    word_slice(&book, first, words),
                    "trades",
                    Trade::WORDS,
                    room,
                    0,
                )
            })
            .collect::<Vec<_>>();
        let mut plots = Vec::new();
        (0..classes).for_each(|class| {
            (0..levels).for_each(|level| {
                traders.iter().enumerate().for_each(|(stand, trader)| {
                    let mut plot = [0; Plot::End as usize];
                    plot[Plot::Buyers as usize] = NOBODY;
                    plot[Plot::Sellers as usize] = NOBODY;
                    trader.sellers.get(class).iter().for_each(|sellers| {
                        let grounds = &trader.grounds[level];
                        let selling = trader.selling(class);
                        [
                            (Plot::Wants, trader.first),
                            (Plot::Buyers, trader.counted),
                            (Plot::WantRows, trader.buyers.room),
                            (Plot::Supplies, sellers.first),
                            (Plot::Sellers, sellers.counted),
                            (Plot::SupplyRows, sellers.listed.room),
                            (
                                Plot::Arranged,
                                sellers.places[level].unwrap_or(sellers.spots),
                            ),
                            (Plot::Board, boards[stand]),
                            (Plot::Shelf, trader.stalls() + 1),
                            (Plot::Line, trader.buyers.room + 1),
                            (Plot::State, states[stand]),
                            (Plot::Book, books[stand] + stores[stand].records_start()),
                            (Plot::Room, trader.room(booking)),
                            (
                                Plot::Passes,
                                match selling {
                                    Hands::One => grounds.bits.div_ceil(DIGIT_BITS) as usize,
                                    Hands::Crews(_) => 0,
                                },
                            ),
                            (Plot::Scale, grounds.scale as usize),
                            (Plot::Classes, trader.sellers.len()),
                            (Plot::Tallies, tallies[stand]),
                            (Plot::Selling, selling.count()),
                            (Plot::Buying, trader.buying().count()),
                            (Plot::Booking, trader.booking(class).count()),
                        ]
                        .into_iter()
                        .for_each(|(field, value)| plot[field as usize] = value as u32);
                    });
                    plots.extend(plot);
                });
            });
        });
        let table = device.tensor(&plots);
        dispatch(
            device,
            seat_traders,
            Tiling::items(plots.len() / Plot::End as usize),
            SeatInputLaunch {
                table: table.buffer_arg(),
                wanted: goods.wanted.buffer_arg(),
                stocked: goods.stocked.buffer_arg(),
                plots: (plots.len() / Plot::End as usize) as u32,
            },
        );
        let lanes = (0..classes)
            .map(|class| Self::lane(device, traders, class))
            .collect();
        let state = traders
            .iter()
            .flat_map(|trader| {
                (0..Tracked::Marks as usize + trader.climbs(rungs)).map(|word| {
                    match word == Tracked::Keenest as usize {
                        true => u32::MAX,
                        false => 0,
                    }
                })
            })
            .collect::<Vec<_>>();
        Self {
            device,
            goods,
            board: device.empty(boards[traders.len()].max(1)),
            state: device.tensor(&state),
            book,
            tallies: device.empty(tallies[traders.len()].max(1)),
            unmapped: device.blank(),
            table,
            calls: device.tensor(&Calls::waiting(
                traders.len(),
                Call::End as usize,
                rungs * classes,
            )),
            lanes,
            stands: traders.len(),
            levels,
            marks: states
                .iter()
                .zip(&states[1..])
                .map(|(&first, &past)| first + Tracked::Marks as usize..past)
                .collect(),
            books: stores,
            terms,
        }
    }

    fn lane(device: &Device, traders: &[Trader<'_>], class: usize) -> Lane {
        let route = traders[0].routes[class];
        let searches = traders[0]
            .grounds
            .iter()
            .map(|grounds| route.seeking.search(device, grounds))
            .collect::<Vec<_>>();
        let programs = searches
            .iter()
            .enumerate()
            .filter(|&(level, search)| !searches[..level].contains(search))
            .map(|(_, &search)| SearchProgram {
                search,
                program: Self::program(device, traders, class, route, search),
            })
            .collect();
        Lane { searches, programs }
    }

    fn program(
        device: &Device,
        traders: &[Trader<'_>],
        class: usize,
        route: Route,
        search: StallSearch,
    ) -> Program {
        let buyers = |stand: usize| traders[stand].buyers.rows();
        let everyone = |stand: usize| traders[stand].everyone(class).rows();
        let sellers = |stand: usize| traders[stand].sellers[class].listed.expected;
        let seekers = |stand: usize| traders[stand].buyers.expected;
        let both = |stand: usize| traders[stand].everyone(class).expected;
        let selling =
            |stand: usize| Rows::shared_by(traders[stand].selling(class).count(), sellers(stand));
        let buying =
            |stand: usize| Rows::shared_by(traders[stand].buying().count(), seekers(stand));
        let booking =
            |stand: usize| Rows::shared_by(traders[stand].booking(class).count(), both(stand));
        let seller = |stand: usize| Rows::shared_by(1, sellers(stand));
        let buyer = |stand: usize| Rows::shared_by(1, seekers(stand));
        let booker = |stand: usize| Rows::shared_by(1, both(stand));
        let program = Program::over(device, traders.len());
        let program = match route.selling {
            Breadth::Narrow => program.crews(raise_stalls, seller),
            Breadth::Wide => program
                .crews(stock_stalls, selling)
                .crews(shelve_stalls, selling),
        };
        let aisles = |stand: usize| {
            traders[stand].sellers[class]
                .listed
                .in_runs_of(AISLE_STALLS as usize)
                .rows()
        };
        let program = match search {
            StallSearch::Together(_) => program
                .items(price_aisles, aisles)
                .teams(seek_stall, buyers),
            StallSearch::Alone => program
                .items(price_aisles, aisles)
                .items(seek_stall, buyers),
            StallSearch::Scanning | StallSearch::Browsing => program.items(seek_stall, buyers),
        }
        .called(Call::Seek as usize);
        let program = match route.buying {
            Breadth::Narrow => program.crews(line_up, buyer),
            Breadth::Wide => program
                .crews(muster_buyers, buying)
                .crew(merge_lines)
                .crews(seat_buyers, buying),
        };
        let program = match route.selling {
            Breadth::Narrow => program.crews(offer_stock, seller),
            Breadth::Wide => program
                .crews(offer_shelves, selling)
                .crews(total_offers, selling),
        };
        let program = program
            .items(ration, everyone)
            .called(Call::Trade as usize)
            .items(meet, everyone)
            .called(Call::Trade as usize);
        match route.booking {
            Breadth::Narrow => program.crews(record_trades, booker),
            Breadth::Wide => program
                .crews(count_trades, booking)
                .crews(book_trades, booking),
        }
        .items(settle, everyone)
        .called(Call::Trade as usize)
        .build()
    }

    pub fn tracked(&self) -> WordRange<'_> {
        WordRange::prefix(&self.state, self.marks.last().map_or(0, |marks| marks.end))
    }

    pub fn marks(&self, tracked: &[u32]) -> Vec<Vec<usize>> {
        self.marks
            .iter()
            .map(|marks| {
                tracked[marks.clone()]
                    .iter()
                    .map(|&mark| mark as usize)
                    .collect()
            })
            .collect()
    }

    pub fn holds(&self, marks: &[Vec<usize>]) -> bool {
        self.books
            .iter()
            .zip(marks)
            .all(|(book, marks)| marks.iter().all(|&trades| trades <= book.capacity))
    }

    pub fn books(self) -> Vec<StreamStore> {
        self.books
    }

    fn view(&self, grounds: &Grounds, standing: Standing) -> SquareViewLaunch {
        let plots =
            (standing.class * self.levels + standing.level) * self.stands * Plot::End as usize;
        SquareViewLaunch {
            wants: self.goods.wants.buffer_arg(),
            supplies: self.goods.supplies.buffer_arg(),
            board: self.board.buffer_arg(),
            state: self.state.buffer_arg(),
            book: self.book.buffer_arg(),
            arranged: self.goods.arranged.buffer_arg(),
            node_of: grounds
                .node_of
                .as_ref()
                .unwrap_or(&self.unmapped)
                .buffer_arg(),
            table: self.table.buffer_arg(),
            plots: plots as u32,
            shortest_trip: grounds.shortest_trip,
            fare: self.terms.fare.launch(),
            class: standing.class as u32,
            round: standing.round as u32,
            audience: Audience::of(standing.round, self.lanes.len()) as u32,
            rung: standing.rung as u32,
        }
    }

    pub fn climb(&self, grounds: &Grounds, standing: Standing) {
        let SearchProgram { search, program } = self.lanes[standing.class].at(standing.level);
        let Terms {
            wants,
            supplies,
            prices,
            ..
        } = self.terms;
        let place = grounds.place;
        let calls = Calls {
            words: &self.calls,
            run: standing.rung * self.lanes.len() + standing.class,
        };
        program.run_called(
            self.device,
            &[
                Binding::of::<CallInput>(|| program.call_input(calls)),
                Binding::of::<SquareInput>(|| SquareInputLaunch {
                    square: self.view(grounds, standing),
                    tallies: self.tallies.buffer_arg(),
                }),
                Binding::of::<ShelfRules>(|| ShelfRulesLaunch { place, prices }),
                Binding::of::<SearchRules>(|| SearchRulesLaunch {
                    place,
                    search: *search,
                }),
                Binding::of::<SharingRules>(|| SharingRulesLaunch { wants, supplies }),
            ],
            calls,
        );
    }
}
