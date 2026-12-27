use super::{
    Field, State,
    groups::{CREW_DUTIES, CREW_SEATS, CREW_WORDS, HOME_SEATS, HOME_WORDS, SEAT_WORDS},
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
                            employer,
                            workers: workers as u32,
                            days: (staff.days / staff.workers) as u32,
                            members: staff.share(staff.members, placed, workers),
                            standing,
                            grievance: (staff.grievance / staff.workers) as u32,
                            earnings: (staff.earnings / staff.workers) as u32,
                        };
                        (placed + workers, Some((row, job)))
                    })
                });
                shares.filter_map(|(_, share)| share).collect::<Vec<_>>()
            })
            .collect()
    }
}

pub(super) fn seated(households: &[Household]) -> Vec<Vec<Job>> {
    let exchanges = households.iter().enumerate().fold(
        BTreeMap::<Pool, Exchange>::new(),
        |mut exchanges, (row, household)| {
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
    let mut seats = vec![Vec::<Job>::new(); households.len()];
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
pub(super) struct Homes(BTreeMap<u32, u32>);

impl Homes {
    pub fn of(tenancies: impl IntoIterator<Item = (u32, u32)>) -> Self {
        let homes = tenancies
            .into_iter()
            .filter(|&(landlord, homes)| landlord > 0 && homes > 0)
            .fold(BTreeMap::new(), |mut held, (landlord, homes)| {
                *held.entry(landlord).or_insert(0) += homes;
                held
            });
        let mut largest = homes.into_iter().collect::<Vec<_>>();
        largest.sort_by_key(|&(landlord, homes)| (Reverse(homes), landlord));
        largest.truncate(HOME_SEATS);
        Self(largest.into_iter().collect())
    }

    pub fn main(&self) -> u32 {
        self.0
            .iter()
            .max_by_key(|&(&landlord, &homes)| (homes, Reverse(landlord)))
            .map_or(0, |(&landlord, _)| landlord)
    }

    pub fn count(&self) -> u64 {
        self.0.values().copied().map(u64::from).sum()
    }

    fn words(&self) -> impl Iterator<Item = u32> + '_ {
        let homes = self
            .0
            .iter()
            .flat_map(|(&landlord, &homes)| [landlord, homes]);
        homes
            .chain(std::iter::repeat(0))
            .take(HOME_SEATS * HOME_WORDS)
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
                ]
            });
            held.chain(std::iter::repeat(0))
                .take(CREW_SEATS * SEAT_WORDS + CREW_DUTIES)
                .chain(homes.words())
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
