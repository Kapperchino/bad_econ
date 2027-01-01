use super::climb::{
    Call, ClimbInput, Dealt, Edges, Joined, Line, Listing, Part, PlaceRule, Shelf, ShelfRules,
    SquareInput, Tracked, wide,
};
use super::square::{Breadth, Plot};
use super::terms::PriceOrder;
use crate::model::prelude::*;
use crate::system;
use bad_econ_compute::{
    parallel::crew::{Chunk, RowSorter, Tally, hand_over},
    storage::{layout::TICK_WORDS, tiles::Words},
    system::{CallInput, Config, Members},
};

const LONE_ROWS: usize = 1 << 13;
const CREW_ROWS: usize = 1 << 12;
const MOST_CREWS: usize = 32;
const MOST_RUNS: usize = 1 << 17;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Hands {
    One,
    Crews(usize),
}

impl Hands {
    pub fn over(rows: usize) -> Self {
        match rows {
            ..=LONE_ROWS => Self::One,
            _ => Self::Crews(rows.div_ceil(CREW_ROWS).min(MOST_CREWS)),
        }
    }

    pub fn at_stalls(buyers: usize, stalls: usize) -> Self {
        match Self::over(buyers) {
            Self::Crews(crews) if stalls <= MOST_RUNS / 2 => {
                Self::Crews(crews.min(MOST_RUNS / stalls.max(1)))
            }
            _ => Self::One,
        }
    }

    pub fn within(self, breadth: Breadth) -> Self {
        match (self, breadth) {
            (Self::One, Breadth::Wide) => Self::Crews(1),
            _ => self,
        }
    }

    pub fn count(self) -> usize {
        match self {
            Self::One => 1,
            Self::Crews(crews) => crews,
        }
    }

    pub fn breadth(self) -> Breadth {
        match self {
            Self::One => Breadth::Narrow,
            Self::Crews(_) => Breadth::Wide,
        }
    }

    pub fn tally_words(self, stalls: usize) -> usize {
        MOST_CREWS * Entry::End as usize
            + match self {
                Self::One => 0,
                Self::Crews(crews) => crews * stalls * Run::End as usize,
            }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Entry {
    Rows = 0,
    Opened = 1,
    First = 2,
    Last = 3,
    Keenest = 4,
    Booked = 5,
    Served = 6,
    Spent = 8,
    Resigned = 10,
    End = 11,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Run {
    First = 0,
    Past = 1,
    Before = 2,
    Through = 4,
    End = 6,
}

#[value]
struct Crew {
    climb: ClimbInput,
    tallies: Words,
    first: u32,
    crews: u32,
}

#[calculation]
impl Crew {
    fn of(input: &SquareInput, members: &Members, #[fixed] crews: Plot) -> Crew {
        Crew {
            climb: ClimbInput::at(&input.square, members.part),
            tallies: input.tallies.clone(),
            first: input.square.plot(members.part, const { Plot::Tallies }),
            crews: input.square.plot(members.part, crews),
        }
    }

    fn entry(&self, crew: u32, #[fixed] entry: Entry) -> u32 {
        self.first + crew * const { Entry::End as u32 } + const { entry as u32 }
    }

    fn run(&self, stand: u32, crew: u32, #[fixed] mark: Run) -> u32 {
        self.entry(const { MOST_CREWS as u32 }, const { Entry::Rows })
            + (stand * self.crews + crew) * const { Run::End as u32 }
            + const { mark as u32 }
    }

    fn told(&self, crew: u32, #[fixed] entry: Entry) -> u32 {
        self.tallies.get(self.entry(crew, entry))
    }

    fn tell(&mut self, crew: u32, #[fixed] entry: Entry, value: u32) {
        let at = self.entry(crew, entry);
        self.tallies.set(at, value);
    }

    fn told_before(&self, crew: u32, #[fixed] entry: Entry) -> u64 {
        (0u32..crew).fold(0u64, |total, earlier| {
            total + self.tallies.wide(self.entry(earlier, entry))
        })
    }

    fn part(&self, rows: u32, members: &Members) -> Part {
        Part::of(rows, self.crews, members.group)
    }

    fn stock(&mut self, members: &Members, #[fixed] place: PlaceRule) {
        let mut tally = Tally::<u32>::idle();
        let open = self.climb.opening();
        let part = self.part(select(open == 1, self.climb.view.sellers, 0), members);
        let rows = self.climb.view.listing(1) + part.start;
        let listed = self.climb.gather(
            &mut tally,
            &part,
            rows,
            members,
            place,
            const { Listing::Arranged },
        );
        let chunk = Chunk::of(listed, members);
        let mut opened = 0u32;
        for at in max(chunk.start, 1)..max(chunk.end, 1) {
            opened += self.climb.parted(
                self.climb.view.board.get(rows + at - 1),
                self.climb.view.board.get(rows + at),
                place,
            ) as u32;
        }
        let opened = tally.prefix(opened, members).total;
        if members.unit == 0 {
            self.tell(members.group, const { Entry::Rows }, listed);
            self.tell(members.group, const { Entry::Opened }, opened);
            if listed > 0 {
                let first = self.climb.view.board.get(rows);
                let last = self.climb.view.board.get(rows + listed - 1);
                self.tell(members.group, const { Entry::First }, first);
                self.tell(members.group, const { Entry::Last }, last);
            }
        }
    }

    fn shelve(
        &mut self,
        calls: &CallInput,
        members: &Members,
        #[fixed] place: PlaceRule,
        #[fixed] prices: PriceOrder,
    ) {
        let mut tally = Tally::<u32>::idle();
        let mut edges = Edges {
            listed: 0u32,
            stands: 0u32,
            opens: true,
            closes: true,
        };
        let mut listed = 0u32;
        let mut stands = 0u32;
        let mut last = 0u32;
        let mut closing = false;
        for crew in 0..self.crews {
            let rows = self.told(crew, const { Entry::Rows });
            if rows > 0 {
                let mut opens = listed == 0;
                if !opens {
                    opens = self
                        .climb
                        .parted(last, self.told(crew, const { Entry::First }), place);
                }
                if crew == members.group {
                    edges.listed = listed;
                    edges.stands = stands;
                    edges.opens = opens;
                    closing = true;
                } else if closing {
                    edges.closes = opens;
                    closing = false;
                }
                listed += rows;
                stands += self.told(crew, const { Entry::Opened }) + opens as u32;
                last = self.told(crew, const { Entry::Last });
            }
        }
        let part = self.part(self.climb.view.sellers, members);
        let rows = Part {
            start: self.climb.view.listing(1) + part.start,
            count: self.told(members.group, const { Entry::Rows }),
        };
        self.climb
            .shelve(&mut tally, &rows, &edges, members, place, prices);
        let chunk = Chunk::of(rows.count, members);
        let target = self.climb.view.listing(0) + edges.listed;
        for at in chunk.start..chunk.end {
            let row = self.climb.view.board.get(rows.start + at);
            self.climb.view.board.set(target + at, row);
        }
        if members.item == 0 {
            let open = self.climb.opening();
            self.climb.track_opening(open);
            let seekers = self.climb.close_shelf(listed, stands);
            calls.call(members.part, seekers, const { Call::Seek as usize });
        }
    }

    fn forget_runs(&mut self, members: &Members) {
        let crew = members.workgroup();
        let stands = self.climb.view.tracked(const { Tracked::Stands });
        for stand in crew.split(0u32, stands) {
            let run = self.run(stand, members.group, const { Run::First });
            for word in const { 0..const { Run::End as u32 } } {
                self.tallies.set(run + word, 0);
            }
        }
    }

    fn muster(&mut self, members: &Members) {
        let mut sorter = RowSorter::idle();
        let mut totals = Tally::<u64>::idle();
        let part = self.part(self.climb.seekers(), members);
        self.forget_runs(members);
        let joined = self.climb.join(
            &mut sorter.tally,
            &part,
            self.climb.view.queue(0) + part.start,
            self.climb.view.line(const { Line::Mustered }) + part.start,
            members,
        );
        let passes = self.climb.line_passes();
        let line = Part {
            start: part.start,
            count: joined.count,
        };
        self.climb.sort_line(&mut sorter, &line, passes, members);
        let queue = self.climb.view.queue(passes) + part.start;
        let crowd = Chunk::of(joined.count, members);
        let claimed = (crowd.start..crowd.end).fold(0u64, |total, at| {
            total + self.climb.admitted(self.climb.view.board.get(queue + at))
        });
        let mut through = totals.prefix(claimed, members).inclusive - claimed;
        for at in crowd.start..crowd.end {
            let row = self.climb.view.board.get(queue + at);
            let stand = self.climb.view.stand_of_want(row);
            if self.climb.leads_line(queue, at) {
                let first = self.run(stand, members.group, const { Run::First });
                let before = self.run(stand, members.group, const { Run::Before });
                self.tallies.set(first, at);
                self.tallies.set_amount(before, wide(through));
            }
            through += self.climb.admitted(row);
            if self.climb.ends_line(queue, at, joined.count) {
                let past = self.run(stand, members.group, const { Run::Past });
                let after = self.run(stand, members.group, const { Run::Through });
                self.tallies.set(past, at + 1);
                self.tallies.set_amount(after, wide(through));
            }
        }
        if members.unit == 0 {
            self.tell(members.group, const { Entry::Rows }, joined.count);
            self.tell(members.group, const { Entry::Keenest }, joined.keenest);
            self.tell(members.group, const { Entry::Resigned }, joined.resigned);
        }
    }

    fn waiting(&self, stand: u32, crew: u32) -> u32 {
        self.tallies.get(self.run(stand, crew, const { Run::Past }))
            - self
                .tallies
                .get(self.run(stand, crew, const { Run::First }))
    }

    fn claims(&self, stand: u32, crew: u32) -> u64 {
        self.tallies
            .wide(self.run(stand, crew, const { Run::Through }))
            - self
                .tallies
                .wide(self.run(stand, crew, const { Run::Before }))
    }

    fn merge(&mut self, calls: &CallInput, members: &Members) {
        let mut places = Tally::<u32>::idle();
        let mut totals = Tally::<u64>::idle();
        let chunk = Chunk::of(self.climb.view.tracked(const { Tracked::Stands }), members);
        let mut waiting = 0u32;
        let mut claimed = 0u64;
        for stand in chunk.start..chunk.end {
            for crew in 0..self.crews {
                waiting += self.waiting(stand, crew);
                claimed += self.claims(stand, crew);
            }
        }
        let joined = places.prefix(waiting, members);
        let mut place = joined.inclusive - waiting;
        let mut through = totals.prefix(claimed, members).inclusive - claimed;
        for stand in chunk.start..chunk.end {
            let first = place;
            for crew in 0..self.crews {
                let waiting = self.waiting(stand, crew);
                let claims = self.claims(stand, crew);
                let first = self.run(stand, crew, const { Run::First });
                let before = self.run(stand, crew, const { Run::Before });
                let shift = place - self.tallies.get(first);
                let lift = through - self.tallies.wide(before);
                self.tallies.set(first, shift);
                self.tallies.set_amount(before, wide(lift));
                place += waiting;
                through += claims;
            }
            if place > first {
                let line_first = self.climb.view.shelf(const { Shelf::LineFirst }) + stand;
                let line_past = self.climb.view.shelf(const { Shelf::LinePast }) + stand;
                self.climb.view.board.set(line_first, first);
                self.climb.view.board.set(line_past, place);
            }
        }
        hand_over();
        if members.unit == 0 {
            let mut keenest = 0u32;
            let mut resigned = 0u32;
            for crew in 0..self.crews {
                keenest = max(keenest, self.told(crew, const { Entry::Keenest }));
                resigned = max(resigned, self.told(crew, const { Entry::Resigned }));
            }
            let side = self.climb.line_passes() + 1;
            self.climb.close_line(
                &Joined {
                    count: joined.total,
                    keenest,
                    resigned,
                },
                side,
                calls,
                members.part,
            );
        }
    }

    fn seat(&mut self, members: &Members) {
        let mut totals = Tally::<u64>::idle();
        let part = self.part(self.climb.seekers(), members);
        let mustered = self.climb.view.line(const { Line::Mustered }) + part.start;
        let seeking = self.climb.seeking(self.climb.round + 1) + self.rows_before(members.group);
        let passes = self.climb.line_passes();
        let queue = self.climb.view.queue(passes) + part.start;
        let target = self.climb.view.queue(passes + 1);
        let claims = self.climb.view.line(const { Line::Claimed });
        let crowd = Chunk::of(self.told(members.group, const { Entry::Rows }), members);
        let claimed = (crowd.start..crowd.end).fold(0u64, |total, at| {
            total + self.climb.admitted(self.climb.view.board.get(queue + at))
        });
        let mut through = totals.prefix(claimed, members).inclusive - claimed;
        for at in crowd.start..crowd.end {
            let row = self.climb.view.board.get(queue + at);
            let stand = self.climb.view.stand_of_want(row);
            let shift = self
                .tallies
                .get(self.run(stand, members.group, const { Run::First }));
            let lift = self
                .tallies
                .wide(self.run(stand, members.group, const { Run::Before }));
            through += self.climb.admitted(row);
            let kept = self.climb.view.board.get(mustered + at);
            self.climb.view.board.set(seeking + at, kept);
            self.climb.view.board.set(target + shift + at, row);
            self.climb.view.board.set_amount(
                claims + (shift + at) * const { TICK_WORDS as u32 },
                wide(lift + through),
            );
        }
    }

    fn shown(&self, members: &Members) -> Part {
        self.part(self.climb.facing(), members)
    }

    fn offer(&mut self, members: &Members, #[fixed] place: PlaceRule, #[fixed] prices: PriceOrder) {
        let mut totals = Tally::<u64>::idle();
        let offered = self
            .climb
            .stock_shelf(&self.shown(members), members, place, prices);
        let offered = totals.prefix(offered, members).total;
        if members.unit == 0 {
            let served = self.entry(members.group, const { Entry::Served });
            self.tallies.set_amount(served, wide(offered));
        }
    }

    fn total_offers(&mut self, members: &Members) {
        let mut totals = Tally::<u64>::idle();
        let part = self.shown(members);
        let offered = self.climb.offered(&part, members);
        let before = self.told_before(members.group, const { Entry::Served });
        let inner = totals.prefix(offered, members).inclusive - offered;
        self.climb.total_shelf(&part, before + inner, members);
    }

    fn count_trades(&mut self, members: &Members) {
        let mut totals = Tally::<u64>::idle();
        let mut counts = Tally::<u32>::idle();
        let part = self.part(self.climb.slots(), members);
        let booked = self.climb.view.tracked(const { Tracked::Trades });
        let mine = self.climb.count_trades(&part, members);
        let served = totals.prefix(mine.served, members).total;
        let spent = totals.prefix(mine.spent, members).total;
        let trades = counts.prefix(mine.trades, members).total;
        if members.unit == 0 {
            let served_at = self.entry(members.group, const { Entry::Served });
            let spent_at = self.entry(members.group, const { Entry::Spent });
            self.tallies.set_amount(served_at, wide(served));
            self.tallies.set_amount(spent_at, wide(spent));
            self.tell(members.group, const { Entry::Rows }, trades);
            self.tell(members.group, const { Entry::Booked }, booked);
        }
    }

    fn rows_before(&self, crew: u32) -> u32 {
        (0u32..crew).fold(0u32, |total, earlier| {
            total + self.told(earlier, const { Entry::Rows })
        })
    }

    fn book_trades(&mut self, members: &Members) {
        let mut totals = Tally::<u64>::idle();
        let mut counts = Tally::<u32>::idle();
        let part = self.part(self.climb.slots(), members);
        let booked = self.told(members.group, const { Entry::Booked });
        let mine = self.climb.count_trades(&part, members);
        let served = totals.prefix(mine.served, members).inclusive - mine.served;
        let spent = totals.prefix(mine.spent, members).inclusive - mine.spent;
        let trades = counts.prefix(mine.trades, members).inclusive - mine.trades;
        self.climb.book_trades(
            &part,
            &Dealt {
                trades: booked + self.rows_before(members.group) + trades,
                served: self.told_before(members.group, const { Entry::Served }) + served,
                spent: self.told_before(members.group, const { Entry::Spent }) + spent,
            },
            members,
        );
        if members.item == 0 {
            self.climb.close_book(booked, self.rows_before(self.crews));
        }
    }
}

#[system(threads)]
pub(super) fn stock_stalls(
    input: Config<SquareInput>,
    rules: Config<ShelfRules>,
    members: Members,
) {
    let input = input.value;
    let rules = rules.value;
    Crew::of(&input, &members, const { Plot::Selling }).stock(&members, const { rules.place });
}

#[system(threads)]
pub(super) fn shelve_stalls(
    input: Config<SquareInput>,
    calls: Config<CallInput>,
    rules: Config<ShelfRules>,
    members: Members,
) {
    let input = input.value;
    let rules = rules.value;
    Crew::of(&input, &members, const { Plot::Selling }).shelve(
        &calls.value,
        &members,
        const { rules.place },
        const { rules.prices },
    );
}

#[system(threads)]
pub(super) fn muster_buyers(input: Config<SquareInput>, members: Members) {
    let input = input.value;
    Crew::of(&input, &members, const { Plot::Buying }).muster(&members);
}

#[system(threads)]
pub(super) fn merge_lines(input: Config<SquareInput>, calls: Config<CallInput>, members: Members) {
    let input = input.value;
    Crew::of(&input, &members, const { Plot::Buying }).merge(&calls.value, &members);
}

#[system(threads)]
pub(super) fn seat_buyers(input: Config<SquareInput>, members: Members) {
    let input = input.value;
    Crew::of(&input, &members, const { Plot::Buying }).seat(&members);
}

#[system(threads)]
pub(super) fn offer_shelves(
    input: Config<SquareInput>,
    rules: Config<ShelfRules>,
    members: Members,
) {
    let input = input.value;
    let rules = rules.value;
    Crew::of(&input, &members, const { Plot::Selling }).offer(
        &members,
        const { rules.place },
        const { rules.prices },
    );
}

#[system(threads)]
pub(super) fn total_offers(input: Config<SquareInput>, members: Members) {
    let input = input.value;
    Crew::of(&input, &members, const { Plot::Selling }).total_offers(&members);
}

#[system(threads)]
pub(super) fn count_trades(input: Config<SquareInput>, members: Members) {
    let input = input.value;
    Crew::of(&input, &members, const { Plot::Booking }).count_trades(&members);
}

#[system(threads)]
pub(super) fn book_trades(input: Config<SquareInput>, members: Members) {
    let input = input.value;
    Crew::of(&input, &members, const { Plot::Booking }).book_trades(&members);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crowd_at_many_stalls_shares_fewer_crews_instead_of_queueing_for_one() {
        let crowd = 1 << 20;
        let hands = [1, MOST_RUNS / MOST_CREWS, 1 << 14, MOST_RUNS]
            .map(|stalls| Hands::at_stalls(crowd, stalls));
        assert_eq!(
            hands,
            [
                Hands::Crews(MOST_CREWS),
                Hands::Crews(MOST_CREWS),
                Hands::Crews(8),
                Hands::One,
            ]
        );
        assert_eq!(Hands::at_stalls(LONE_ROWS, 1), Hands::One);
    }
}
