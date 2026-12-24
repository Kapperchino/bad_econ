use super::super::{
    PendingRecord,
    records::Petitions,
    request::Request,
    rows::{RowSet, RowSlots},
    systems::{MoveAccount, MoveAccountMirror, settle_moves},
};
use bad_econ_core::{stream::StreamStore, world::TableStore};
use bad_econ_world::world::World;
use std::cmp::Ordering;

#[derive(Clone, Copy, Default)]
struct Arrivals {
    earlier: u32,
    later: u32,
}

impl Arrivals {
    fn from(mover: usize, target: usize) -> Self {
        match mover.cmp(&target) {
            Ordering::Less => Self {
                earlier: 1,
                later: 0,
            },
            Ordering::Equal | Ordering::Greater => Self {
                earlier: 0,
                later: 1,
            },
        }
    }

    fn with(self, others: Self) -> Self {
        Self {
            earlier: self.earlier + others.earlier,
            later: self.later + others.later,
        }
    }
}

#[derive(Clone, Copy)]
struct Movement {
    from: usize,
    to: usize,
}

impl Movement {
    fn of(record: &PendingRecord) -> Option<Self> {
        match record.request.decode() {
            Request::Move(to) => Some(Self {
                from: record.actor as usize,
                to,
            }),
            _ => None,
        }
    }
}

pub(super) fn connected(requests: &[PendingRecord], selected: RowSet) -> RowSet {
    let movements = requests.iter().filter_map(Movement::of).collect::<Vec<_>>();
    let mut settling = selected;
    while spread(&mut settling, &movements) > 0 {}
    settling
}

fn spread(settling: &mut RowSet, movements: &[Movement]) -> usize {
    movements.iter().fold(0, |joined, &Movement { from, to }| {
        match settling.contains(from) == settling.contains(to) {
            true => joined,
            false => {
                settling.extend([from, to]);
                joined + 1
            }
        }
    })
}

struct Account {
    actor: u32,
    arrivals: Arrivals,
}

pub(super) struct IndependentMoves {
    accounts: Vec<Account>,
}

impl IndependentMoves {
    pub fn new(requests: &[PendingRecord], settling: &RowSlots) -> Self {
        let mut accounts = requests
            .iter()
            .filter(|record| !settling.holds(record.actor as usize))
            .flat_map(|record| {
                let actor = record.actor;
                let own = |arrivals| Account { actor, arrivals };
                match record.request.decode() {
                    Request::Move(target) => [
                        Some(own(Arrivals::default())),
                        Some(Account {
                            actor: target as u32,
                            arrivals: Arrivals::from(actor as usize, target),
                        }),
                    ],
                    Request::Arrive => [Some(own(Arrivals::default())), None],
                    _ => [None, None],
                }
            })
            .flatten()
            .collect::<Vec<_>>();
        accounts.sort_unstable_by_key(|account| account.actor);
        accounts.dedup_by(|later, held| {
            let same = later.actor == held.actor;
            if same {
                held.arrivals = held.arrivals.with(later.arrivals);
            }
            same
        });
        Self { accounts }
    }

    pub fn apply(&self, world: &World, petitions: StreamStore) {
        match self.accounts.len() {
            0 => {}
            _ => {
                let accounts = TableStore::filled::<MoveAccount, MoveAccountMirror, _>(
                    &world.device,
                    &self.accounts,
                    |moves, row, Account { actor, arrivals }| {
                        moves.set_actor(row, *actor);
                        moves.set_earlier(row, arrivals.earlier);
                        moves.set_later(row, arrivals.later);
                    },
                );
                world
                    .beside([accounts])
                    .play()
                    .hand_over::<Petitions>(petitions)
                    .run(settle_moves);
            }
        }
    }
}
