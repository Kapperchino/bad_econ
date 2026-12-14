use super::climb::{
    Grounds, Line, Meeting, Seeking, Shelf, StallSearch, Step, StepInput, StepInputLaunch, Team,
    Tracked, climb_step,
};
use super::crews::{CrewInput, CrewInputLaunch, CrewStep, Hands, crew_step};
use super::terms::{Fare, PriceOrder, Sharing, Trade};
use crate::stream::{Record, StreamStore};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::tensor::word_slice,
    parallel::{
        crew::{CREW, DIGIT_BITS},
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::tiles::Words,
    system::{AsBufferArg, ITEMS, Members, Tiling, dispatch},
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

#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct CrowdView {
    first: u32,
    stands: u32,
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
    crowd: CrowdView,
    pub shortest_trip: u32,
    pub fare: Fare,
    pub class: u32,
    pub round: u32,
    pub rung: u32,
}

#[derive(CubeType)]
struct CrowdProbe {
    table: Words,
    pasts: u32,
    group: u32,
}

#[cube]
impl SortedProbe for CrowdProbe {
    fn precedes(&self, index: u32) -> bool {
        self.table.get(self.pasts + index) <= self.group
    }
}

#[derive(CubeType)]
pub(super) struct Seat {
    pub stand: u32,
    pub members: Members,
}

#[cube]
impl SquareView {
    pub fn plot(&self, stand: u32, #[comptime] plot: Plot) -> u32 {
        self.table
            .get(self.plots + stand * comptime!(Plot::End as u32) + comptime!(plot as u32))
    }

    pub fn seat(&self, members: &Members) -> Seat {
        let pasts = self.crowd.first + self.crowd.stands;
        let probe = CrowdProbe {
            table: self.table.clone(),
            pasts,
            group: members.group,
        };
        let entry = partition_point::<CrowdProbe>(&probe, 0u32, self.crowd.stands);
        let mut earlier = 0u32;
        if entry > 0 {
            earlier = self.table.get(pasts + entry - 1);
        }
        let group = members.group - earlier;
        Seat {
            stand: self.table.get(self.crowd.first + entry),
            members: Members {
                unit: members.unit,
                width: members.width,
                item: group * members.width + members.unit,
                group,
            },
        }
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
        let sellers = self.sellers[class].count;
        Route {
            selling: Hands::over(sellers).breadth(),
            buying: self.buying().breadth(),
            booking: Hands::over(self.buyers + sellers).breadth(),
            seeking: Seeking::among(self.buyers, sellers),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Breadth {
    Narrow,
    Wide,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Route {
    selling: Breadth,
    buying: Breadth,
    booking: Breadth,
    seeking: Seeking,
}

#[derive(Clone, Copy)]
struct Crowd {
    first: usize,
    stands: usize,
    groups: usize,
}

struct Lane {
    route: Route,
    each: Crowd,
    selling: Crowd,
    buying: Crowd,
    booking: Crowd,
    buyers: Crowd,
    seekers: Crowd,
    everyone: Crowd,
}

#[derive(Default)]
struct Table {
    words: Vec<u32>,
}

impl Table {
    fn crowd(&mut self, stands: &[usize], groups: impl Fn(usize) -> usize) -> Crowd {
        let first = self.words.len();
        self.words.extend(stands.iter().map(|&stand| stand as u32));
        let groups = stands.iter().fold(0, |past, &stand| {
            let past = past + groups(stand);
            self.words.push(past as u32);
            past
        });
        Crowd {
            first,
            stands: stands.len(),
            groups,
        }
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
    lanes: Vec<Vec<Lane>>,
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
        let mut table = Table::default();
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
                    table.words.extend(plot);
                });
            });
        });
        let lanes = (0..classes)
            .map(|class| Self::lanes(device, &mut table, traders, class))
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
            table: device.tensor(&table.words),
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

    fn lanes(
        device: &Device,
        table: &mut Table,
        traders: &[Trader<'_>],
        class: usize,
    ) -> Vec<Lane> {
        let width = device.workgroup() as usize;
        let lanes = Team::new(device).lanes();
        traders
            .iter()
            .enumerate()
            .filter(|(_, trader)| class < trader.sellers.len())
            .fold(
                Vec::<(Route, Vec<usize>)>::new(),
                |mut routes, (stand, trader)| {
                    let route = trader.route(class);
                    match routes.iter_mut().find(|(known, _)| *known == route) {
                        Some((_, stands)) => stands.push(stand),
                        None => routes.push((route, vec![stand])),
                    }
                    routes
                },
            )
            .into_iter()
            .map(|(route, stands)| {
                let sellers = |stand: usize| traders[stand].sellers[class].count;
                let everyone = |stand: usize| traders[stand].buyers + sellers(stand);
                Lane {
                    route,
                    each: table.crowd(&stands, |_| 1),
                    selling: table.crowd(&stands, |stand| Hands::over(sellers(stand)).count()),
                    buying: table.crowd(&stands, |stand| traders[stand].buying().count()),
                    booking: table.crowd(&stands, |stand| Hands::over(everyone(stand)).count()),
                    buyers: table.crowd(&stands, |stand| traders[stand].buyers.div_ceil(width)),
                    seekers: table.crowd(&stands, |stand| {
                        (traders[stand].buyers * lanes).div_ceil(width)
                    }),
                    everyone: table.crowd(&stands, |stand| everyone(stand).div_ceil(width)),
                }
            })
            .collect()
    }

    pub fn marks(&self) -> Result<Vec<Vec<usize>>> {
        let state = self.device.read(&self.state)?;
        Ok(self
            .marks
            .iter()
            .map(|marks| {
                state[marks.clone()]
                    .iter()
                    .map(|&mark| mark as usize)
                    .collect()
            })
            .collect())
    }

    pub fn books(self) -> Vec<StreamStore> {
        self.books
    }

    fn view(&self, crowd: Crowd, grounds: &Grounds, standing: Standing) -> SquareViewLaunch {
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
            crowd: CrowdViewLaunch {
                first: crowd.first as u32,
                stands: crowd.stands as u32,
            },
            shortest_trip: grounds.shortest_trip,
            fare: self.terms.fare.launch(),
            class: standing.class as u32,
            round: standing.round as u32,
            rung: standing.rung as u32,
        }
    }

    pub fn climb(&self, grounds: &Grounds, standing: Standing) {
        self.lanes[standing.class]
            .iter()
            .for_each(|lane| self.climb_lane(lane, grounds, standing));
    }

    fn climb_lane(&self, lane: &Lane, grounds: &Grounds, standing: Standing) {
        let width = self.device.workgroup();
        let launch = |crowd: Crowd, width: u32, step| {
            let tiling = Tiling::whole(ITEMS, crowd.groups * width as usize, width);
            dispatch::<_, StepInput>(self.device, climb_step, tiling, |_| StepInputLaunch {
                square: self.view(crowd, grounds, standing),
                step,
            });
        };
        let alone = |step| launch(lane.each, CREW, step);
        let together = |crowd: Crowd, crews, step| {
            let tiling = Tiling::whole(ITEMS, crowd.groups * CREW as usize, CREW);
            dispatch::<_, CrewInput>(self.device, crew_step, tiling, |_| CrewInputLaunch {
                square: self.view(crowd, grounds, standing),
                tallies: self.tallies.buffer_arg(),
                crews,
                step,
            });
        };
        let Route {
            selling,
            buying,
            booking,
            seeking,
        } = lane.route;
        let search = seeking.search(self.device, grounds);
        let place = grounds.place;
        let Terms {
            wants,
            supplies,
            prices,
            ..
        } = self.terms;
        match selling {
            Breadth::Narrow => alone(Step::Raise(place, prices)),
            Breadth::Wide => {
                together(lane.selling, Plot::Selling, CrewStep::Stock(place));
                together(lane.selling, Plot::Selling, CrewStep::Shelve(place, prices));
            }
        }
        launch(
            match search {
                StallSearch::Together(_) => lane.seekers,
                StallSearch::Alone | StallSearch::Browsing => lane.buyers,
            },
            width,
            Step::Seek(place, search),
        );
        match (buying, selling) {
            (Breadth::Narrow, Breadth::Narrow) => alone(Step::LineUp(place, prices)),
            (Breadth::Narrow, Breadth::Wide) => alone(Step::Queue),
            (Breadth::Wide, _) => {
                together(lane.buying, Plot::Buying, CrewStep::Muster);
                together(lane.each, Plot::Buying, CrewStep::Merge);
                together(lane.buying, Plot::Buying, CrewStep::Seat);
            }
        }
        match (buying, selling) {
            (Breadth::Narrow, Breadth::Narrow) => {}
            (Breadth::Wide, Breadth::Narrow) => alone(Step::Offer(place, prices)),
            (_, Breadth::Wide) => {
                together(lane.selling, Plot::Selling, CrewStep::Offer(place, prices));
                together(lane.selling, Plot::Selling, CrewStep::TotalOffers);
            }
        }
        launch(lane.everyone, width, Step::Ration(wants, supplies));
        launch(lane.everyone, width, Step::Meet);
        match booking {
            Breadth::Narrow => alone(Step::Record),
            Breadth::Wide => {
                together(lane.booking, Plot::Booking, CrewStep::CountTrades);
                together(lane.booking, Plot::Booking, CrewStep::BookTrades);
            }
        }
        launch(lane.everyone, width, Step::Settle);
    }
}
