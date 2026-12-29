use super::{
    Field, State,
    groups::{
        CREW_DUTIES, CREW_SEATS, CREW_WORDS, HOME_SEATS, HOME_WORDS, MILL_SEATS, MILL_WORDS,
        SEAT_WORDS,
    },
    labor::UnionStanding,
};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Job {
    pub employer: u32,
    pub workers: u32,
    pub days: u32,
    pub members: u32,
    pub standing: u32,
    pub grievance: u32,
    pub earnings: u32,
    pub spent: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Household {
    pub place: u64,
    pub jobs: Vec<Job>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pool {
    place: u64,
    standing: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Staff {
    workers: u64,
    members: u64,
    days: u64,
    grievance: u64,
    earnings: u64,
}

impl Staff {
    fn joined(self, job: &Job) -> Self {
        let workers = u64::from(job.workers);
        Self {
            workers: self.workers + workers,
            members: self.members + u64::from(job.members),
            days: self.days + workers * u64::from(job.days),
            grievance: self.grievance + workers * u64::from(job.grievance),
            earnings: self.earnings + workers * u64::from(job.earnings),
        }
    }

    fn job(self, employer: u32, standing: u32) -> Job {
        Job {
            employer,
            workers: self.workers as u32,
            days: (self.days / self.workers) as u32,
            members: self.members as u32,
            standing,
            grievance: (self.grievance / self.workers) as u32,
            earnings: (self.earnings / self.workers) as u32,
            spent: 0,
        }
    }

    fn share(self, amount: u64, before: u64, workers: u64) -> u32 {
        let whole = self.workers.max(1);
        ((before + workers) * amount / whole - before * amount / whole) as u32
    }
}

#[derive(Default)]
struct Exchange {
    staffs: BTreeMap<u32, Staff>,
    households: BTreeMap<usize, u64>,
}

impl Exchange {
    fn placed(self, standing: u32) -> Vec<(usize, Job)> {
        let mut firms = self.staffs.into_iter().collect::<Vec<_>>();
        firms.sort_by_key(|&(employer, staff)| (staff.workers, employer));
        let mut homes = self
            .households
            .into_iter()
            .map(|(row, workers)| (Reverse(0), workers, Reverse(row)))
            .collect::<BinaryHeap<_>>();
        firms
            .into_iter()
            .flat_map(|(employer, staff)| {
                let shares = std::iter::successors(Some((0, None)), |&(placed, _)| {
                    (placed < staff.workers).then(|| {
                        let (Reverse(seats), room, Reverse(row)) =
                            homes.pop().expect("every worker has a household");
                        let workers = room.min(staff.workers - placed);
                        (room > workers).then(|| {
                            homes.push((Reverse(seats + 1), room - workers, Reverse(row)));
                        });
                        let job = Job {
                            workers: workers as u32,
                            members: staff.share(staff.members, placed, workers),
                            ..staff.job(employer, standing)
                        };
                        (placed + workers, Some((row, job)))
                    })
                });
                shares.filter_map(|(_, share)| share).collect::<Vec<_>>()
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Contract {
    employer: u32,
    standing: u32,
}

impl Household {
    fn contracts(&self) -> Vec<Job> {
        self.jobs
            .iter()
            .filter(|job| job.workers > 0)
            .fold(BTreeMap::<Contract, Staff>::new(), |mut staff, job| {
                let key = Contract {
                    employer: job.employer,
                    standing: job.standing,
                };
                let held = staff.entry(key).or_default();
                *held = held.joined(job);
                staff
            })
            .into_iter()
            .map(|(contract, staff)| staff.job(contract.employer, contract.standing))
            .collect()
    }
}

pub(super) fn seated(households: &[Household]) -> Vec<Vec<Job>> {
    let mut seats = households
        .iter()
        .map(Household::contracts)
        .collect::<Vec<_>>();
    let crowded = seats
        .iter()
        .zip(households)
        .filter_map(|(jobs, home)| (jobs.len() > CREW_SEATS).then_some(home.place))
        .collect::<std::collections::BTreeSet<_>>();
    let exchanges = households
        .iter()
        .enumerate()
        .filter(|(_, home)| crowded.contains(&home.place))
        .fold(
            BTreeMap::<Pool, Exchange>::new(),
            |mut exchanges, (row, household)| {
                seats[row].clear();
                household
                    .jobs
                    .iter()
                    .filter(|job| job.workers > 0)
                    .for_each(|job| {
                        let exchange = exchanges
                            .entry(Pool {
                                place: household.place,
                                standing: job.standing,
                            })
                            .or_default();
                        let staff = exchange.staffs.entry(job.employer).or_default();
                        *staff = staff.joined(job);
                        *exchange.households.entry(row).or_default() += u64::from(job.workers);
                    });
                exchanges
            },
        );
    exchanges
        .into_iter()
        .flat_map(|(pool, exchange)| exchange.placed(pool.standing))
        .for_each(|(row, job)| {
            let same = seats[row].iter().position(|held: &Job| {
                held.employer == job.employer && held.standing == job.standing
            });
            match same {
                Some(seat) => {
                    seats[row][seat].workers += job.workers;
                    seats[row][seat].members += job.members;
                }
                None => seats[row].push(job),
            }
        });
    seats.iter_mut().for_each(|jobs| {
        jobs.sort_by_key(|job| std::cmp::Reverse(job.workers));
        jobs.truncate(CREW_SEATS);
    });
    seats
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cell {
    Job { row: usize, seat: usize },
    Mill { row: usize, seat: usize },
    Value(Field, usize),
}

impl Cell {
    fn word(self) -> usize {
        match self {
            Self::Job { row, seat } => row * CREW_WORDS + seat * SEAT_WORDS,
            Self::Mill { row, seat } => (row + 1) * CREW_WORDS - (MILL_SEATS - seat) * MILL_WORDS,
            Self::Value(..) => unreachable!(),
        }
    }

    pub(super) fn assign(self, state: &mut State, firm: u32) {
        match self {
            Self::Value(field, row) => state.set(field, row, firm.into()),
            _ => state.crews[self.word()] = firm,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    pub cell: Cell,
    pub firm: u32,
    pub people: u64,
}

fn links(state: &State, seats: usize, cell: fn(usize, usize) -> Cell) -> Vec<Link> {
    (0..state.crews.len() / CREW_WORDS)
        .flat_map(|row| (0..seats).map(move |seat| cell(row, seat)))
        .map(|cell| Link {
            cell,
            firm: state.crews[cell.word()],
            people: state.crews[cell.word() + 1].into(),
        })
        .filter(|link| link.firm > 0)
        .collect()
}

pub(super) fn jobs(state: &State) -> Vec<Link> {
    links(state, CREW_SEATS, |row, seat| Cell::Job { row, seat })
}

pub(super) fn rounds(state: &State) -> Vec<Link> {
    links(state, MILL_SEATS, |row, seat| Cell::Mill { row, seat })
}

pub(super) fn report_links(state: &mut State, households: &[usize]) {
    let mains = households
        .iter()
        .filter_map(|&row| {
            Some((
                row,
                state.crews.get(row * CREW_WORDS..(row + 1) * CREW_WORDS)?,
            ))
        })
        .map(|(row, words)| {
            let main = words[..CREW_SEATS * SEAT_WORDS]
                .chunks_exact(SEAT_WORDS)
                .filter(|seat| seat[0] > 0 && seat[1] > 0)
                .rev()
                .max_by_key(|seat| seat[1]);
            let mill = words[CREW_WORDS - MILL_SEATS * MILL_WORDS..]
                .chunks_exact(MILL_WORDS)
                .filter(|round| round[0] > 0 && round[1] > 0)
                .rev()
                .max_by_key(|round| round[1]);
            [
                (Field::Job, main.map_or(0, |seat| seat[0])),
                (Field::JobDaysRemaining, main.map_or(0, |seat| seat[2])),
                (Field::Miller, mill.map_or(0, |round| round[0])),
            ]
            .map(|(field, word)| (field, row, word))
        })
        .collect::<Vec<_>>();
    mains
        .into_iter()
        .flatten()
        .for_each(|(field, row, word)| state.set(field, row, word.into()));
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Duties {
    pub railway: u64,
    pub crossing: u64,
    pub blacklisted: u64,
}

impl Duties {
    pub fn of(state: &State, row: usize) -> Option<Self> {
        let words = state.crews.get(row * CREW_WORDS..)?.get(..CREW_WORDS)?;
        let (seats, duties) = words.split_at(CREW_SEATS * SEAT_WORDS);
        Some(Self {
            railway: duties[0].into(),
            crossing: duties[1].into(),
            blacklisted: seats
                .chunks_exact(SEAT_WORDS)
                .filter(|seat| seat[4] == UnionStanding::Blacklisted as u32)
                .map(|seat| u64::from(seat[1]))
                .sum(),
        })
    }
}

pub(super) fn homes_held(state: &State, row: usize) -> Option<u64> {
    let words = state.crews.get(row * CREW_WORDS..)?.get(..CREW_WORDS)?;
    Some(
        words[CREW_SEATS * SEAT_WORDS + CREW_DUTIES..]
            .chunks_exact(HOME_WORDS)
            .take(HOME_SEATS)
            .map(|home| u64::from(home[1]))
            .sum(),
    )
}

pub(super) fn report(seats: &[Vec<Job>], state: &mut State) {
    let mains = seats
        .iter()
        .enumerate()
        .filter(|&(row, _)| state.actors.kind(row).is_household())
        .map(|(row, jobs)| {
            let main = jobs.iter().find(|job| job.employer > 0).copied();
            (row, main.unwrap_or_default())
        })
        .collect::<Vec<_>>();
    mains.into_iter().for_each(|(row, main)| {
        state.set(Field::Job, row, main.employer.into());
        state.set(Field::JobDaysRemaining, row, main.days.into());
    });
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Links<const SEATS: usize>(BTreeMap<u32, u32>);

pub(super) type Homes = Links<HOME_SEATS>;
pub(super) type Rounds = Links<MILL_SEATS>;

impl<const SEATS: usize> Links<SEATS> {
    pub fn of(links: impl IntoIterator<Item = (u32, u32)>) -> Self {
        let held = links
            .into_iter()
            .filter(|&(firm, people)| firm > 0 && people > 0)
            .fold(BTreeMap::new(), |mut held, (firm, people)| {
                *held.entry(firm).or_insert(0) += people;
                held
            });
        let mut largest = held.into_iter().collect::<Vec<_>>();
        largest.sort_by_key(|&(firm, people)| (Reverse(people), firm));
        largest.truncate(SEATS);
        Self(largest.into_iter().collect())
    }

    pub fn main(&self) -> u32 {
        self.0
            .iter()
            .max_by_key(|&(&firm, &people)| (people, Reverse(firm)))
            .map_or(0, |(&firm, _)| firm)
    }

    pub fn count(&self) -> u64 {
        self.0.values().copied().map(u64::from).sum()
    }

    fn words(&self) -> impl Iterator<Item = u32> + '_ {
        self.0
            .iter()
            .flat_map(|(&firm, &people)| [firm, people])
            .chain(std::iter::repeat(0))
            .take(SEATS * 2)
    }
}

impl Rounds {
    pub fn settle(&self, state: &mut State, row: usize) {
        let mills = CREW_WORDS - MILL_SEATS * MILL_WORDS;
        state
            .crews
            .get_mut(row * CREW_WORDS + mills..(row + 1) * CREW_WORDS)
            .into_iter()
            .flatten()
            .zip(self.words())
            .for_each(|(held, word)| *held = word);
        state.set(Field::Miller, row, self.main().into());
    }
}

pub(super) fn words(seats: &[Vec<Job>], homes: &[Homes], rows: usize) -> Vec<u32> {
    let homeless = Homes::default();
    let homes = homes.iter().chain(std::iter::repeat(&homeless));
    let mut words = seats
        .iter()
        .zip(homes)
        .flat_map(|(jobs, homes)| {
            let held = jobs.iter().flat_map(|job| -> [u32; SEAT_WORDS] {
                [
                    job.employer,
                    job.workers,
                    job.days,
                    job.members,
                    job.standing,
                    job.grievance,
                    job.earnings,
                    job.spent,
                ]
            });
            held.chain(std::iter::repeat(0))
                .take(CREW_SEATS * SEAT_WORDS + CREW_DUTIES)
                .chain(homes.words())
                .chain(Rounds::default().words().collect::<Vec<_>>())
        })
        .collect::<Vec<_>>();
    words.resize(rows * CREW_WORDS, 0);
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn households() -> Vec<Household> {
        (0..60u32)
            .map(|row| Household {
                place: u64::from(row % 4),
                jobs: (0..row % 23)
                    .map(|job| Job {
                        employer: (row % 4) * 100 + (row * 7 + job * 5) % 31 + 1,
                        workers: 1 + (row + job) % 9,
                        days: 7,
                        members: (row + job) % 2,
                        ..Job::default()
                    })
                    .collect(),
            })
            .collect()
    }

    fn staff<'j>(jobs: impl IntoIterator<Item = &'j Job>) -> BTreeMap<u32, (u32, u32)> {
        jobs.into_iter().fold(BTreeMap::new(), |mut staff, job| {
            let held = staff.entry(job.employer).or_insert((0, 0));
            held.0 += job.workers;
            held.1 += job.members;
            staff
        })
    }

    #[test]
    fn every_firm_keeps_its_staff_while_groups_need_only_a_few_seats() {
        let households = households();
        let seats = seated(&households);
        let before = households.iter().flat_map(|household| &household.jobs);
        assert_eq!(staff(seats.iter().flatten()), staff(before));
        households.iter().zip(&seats).for_each(|(household, jobs)| {
            let workers = |jobs: &[Job]| jobs.iter().map(|job| job.workers).sum::<u32>();
            assert_eq!(workers(jobs), workers(&household.jobs));
            assert!(jobs.len() <= CREW_SEATS);
        });
        assert_eq!(words(&seats, &[], 70).len(), 70 * CREW_WORDS);
    }
}
