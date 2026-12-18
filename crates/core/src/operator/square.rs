use super::climb::{
    Grounds, Line, Meeting, SearchRules, SearchRulesLaunch, Seeking, SharingRules,
    SharingRulesLaunch, Shelf, ShelfRules, ShelfRulesLaunch, SquareInput, SquareInputLaunch,
    StallSearch, Tracked, line_up, meet, offer_stock, raise_stalls, ration, record_trades,
    seek_stall, settle,
};
use super::crews::{
    Hands, book_trades, count_trades, merge_lines, muster_buyers, offer_shelves, seat_buyers,
    shelve_stalls, stock_stalls, total_offers,
};
use super::terms::{Fare, PriceOrder, Sharing, Trade};
use crate::stream::{Record, StreamStore};
use bad_econ_compute::{
    Device,
    gpu::{device::WordRange, tensor::word_slice},
    parallel::crew::DIGIT_BITS,
    storage::tiles::Words,
    system::{AsBufferArg, Program, Supply},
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
    End = 18,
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

pub(super) struct Sellers {
    pub first: usize,
    pub count: usize,
    pub spots: usize,
    pub places: Vec<Option<usize>>,
}

pub(super) struct Trader<'a> {
    pub first: usize,
    pub buyers: usize,
    pub sellers: Vec<&'a Sellers>,
    pub grounds: &'a [Grounds],
}

impl Trader<'_> {
    fn stalls(&self) -> usize {
        self.sellers
            .iter()
            .map(|sellers| sellers.count)
            .max()
            .unwrap_or(0)
    }

    fn buying(&self) -> Hands {
        Hands::at_stalls(self.buyers, self.stalls())
    }

    fn board_words(&self) -> usize {
        let (shelf, line) = (self.stalls() + 1, self.buyers + 1);
        Shelf::End as usize * shelf
            + Line::End as usize * line
            + Meeting::End as usize * (shelf + line)
    }

    fn climbs(&self, rungs: usize) -> usize {
        rungs * self.sellers.len()
    }

    fn room(&self, rungs: usize) -> usize {
        self.climbs(rungs) * (self.buyers + self.stalls())
    }

    fn route(&self, class: usize) -> Route {
        Route::among(self.buyers, self.stalls(), self.sellers[class].count)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Breadth {
    Narrow,
    Wide,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Route {
    selling: Breadth,
    buying: Breadth,
    booking: Breadth,
    seeking: Seeking,
}

impl Route {
    pub fn all(buyers: usize, sellers: &[usize]) -> Vec<Self> {
        let stalls = sellers.iter().copied().max().unwrap_or(0);
        sellers
            .iter()
            .filter(|&&sellers| buyers > 0 && sellers > 0)
            .map(|&sellers| Self::among(buyers, stalls, sellers))
            .collect()
    }

    fn among(buyers: usize, stalls: usize, sellers: usize) -> Self {
        Self {
            selling: Hands::over(sellers).breadth(),
            buying: Hands::at_stalls(buyers, stalls).breadth(),
            booking: Hands::over(buyers + sellers).breadth(),
            seeking: Seeking::among(buyers, sellers),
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

fn starts(words: impl Iterator<Item = usize>) -> Vec<usize> {
    std::iter::once(0)
        .chain(words.scan(0, |past, words| {
            *past += words;
            Some(*past)
        }))
        .collect()
}

pub(super) struct Strip {
    pub words: CubeTensor,
    starts: Vec<usize>,
}

impl Strip {
    pub fn new(device: &Device, parts: impl Iterator<Item = usize>) -> Self {
        let starts = starts(parts);
        Self {
            words: device.empty(starts.last().copied().unwrap_or(0).max(1)),
            starts,
        }
    }

    pub fn start(&self, part: usize) -> usize {
        self.starts[part]
    }

    pub fn part(&self, part: usize) -> CubeTensor {
        let first = self.starts[part];
        word_slice(&self.words, first, self.starts[part + 1] - first)
    }
}

pub(super) struct Goods {
    pub wants: CubeTensor,
    pub supplies: CubeTensor,
    pub arranged: CubeTensor,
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
        rungs: usize,
        terms: Terms,
    ) -> Self {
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
                .map(|trader| StreamStore::raw_words(Trade::WORDS, trader.room(rungs))),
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
                let room = trader.room(rungs);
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
                    trader.sellers.get(class).iter().for_each(|sellers| {
                        let grounds = &trader.grounds[level];
                        let selling = Hands::over(sellers.count);
                        [
                            (Plot::Wants, trader.first),
                            (Plot::Buyers, trader.buyers),
                            (Plot::Supplies, sellers.first),
                            (Plot::Sellers, sellers.count),
                            (
                                Plot::Arranged,
                                sellers.places[level].unwrap_or(sellers.spots),
                            ),
                            (Plot::Board, boards[stand]),
                            (Plot::Shelf, trader.stalls() + 1),
                            (Plot::Line, trader.buyers + 1),
                            (Plot::State, states[stand]),
                            (Plot::Book, books[stand] + stores[stand].records_start()),
                            (Plot::Room, trader.room(rungs)),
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
                            (
                                Plot::Booking,
                                Hands::over(trader.buyers + sellers.count).count(),
                            ),
                        ]
                        .into_iter()
                        .for_each(|(field, value)| plot[field as usize] = value as u32);
                    });
                    plots.extend(plot);
                });
            });
        });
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
            unmapped: device.empty(1),
            table: device.tensor(&plots),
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
        let route = traders[0].route(class);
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
        let sellers = |stand: usize| traders[stand].sellers[class].count;
        let buyers = |stand: usize| traders[stand].buyers;
        let everyone = |stand: usize| buyers(stand) + sellers(stand);
        let selling = |stand: usize| Hands::over(sellers(stand)).count();
        let buying = |stand: usize| traders[stand].buying().count();
        let booking = |stand: usize| Hands::over(everyone(stand)).count();
        let program = Program::over(device, traders.len());
        let program = match route.selling {
            Breadth::Narrow => program.crew(raise_stalls),
            Breadth::Wide => program
                .crews(stock_stalls, selling)
                .crews(shelve_stalls, selling),
        };
        let program = match search {
            StallSearch::Together(_) => program.teams(seek_stall, buyers),
            StallSearch::Alone | StallSearch::Browsing => program.items(seek_stall, buyers),
        };
        let program = match route.buying {
            Breadth::Narrow => program.crew(line_up),
            Breadth::Wide => program
                .crews(muster_buyers, buying)
                .crew(merge_lines)
                .crews(seat_buyers, buying),
        };
        let program = match route.selling {
            Breadth::Narrow => program.crew(offer_stock),
            Breadth::Wide => program
                .crews(offer_shelves, selling)
                .crews(total_offers, selling),
        };
        let program = program.items(ration, everyone).items(meet, everyone);
        match route.booking {
            Breadth::Narrow => program.crew(record_trades),
            Breadth::Wide => program
                .crews(count_trades, booking)
                .crews(book_trades, booking),
        }
        .items(settle, everyone)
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
        program.run(
            self.device,
            &[
                Supply::of::<SquareInput>(|| SquareInputLaunch {
                    square: self.view(grounds, standing),
                    tallies: self.tallies.buffer_arg(),
                }),
                Supply::of::<ShelfRules>(|| ShelfRulesLaunch { place, prices }),
                Supply::of::<SearchRules>(|| SearchRulesLaunch {
                    place,
                    search: *search,
                }),
                Supply::of::<SharingRules>(|| SharingRulesLaunch { wants, supplies }),
            ],
        );
    }
}
