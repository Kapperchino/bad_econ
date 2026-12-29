use super::super::{
    PendingRecord,
    records::Petitions,
    request::Request,
    rows::{RowSet, RowSlots},
    systems::{MoveAccount, MoveAccountMirror, pay_independent_fares, settle_moves},
};
use bad_econ_core::{stream::StreamStore, world::TableStore};
use bad_econ_world::world::World;
use std::collections::BTreeSet;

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

pub(super) struct IndependentMoves {
    actors: BTreeSet<u32>,
}

impl IndependentMoves {
    pub fn new(requests: &[PendingRecord], settling: &RowSlots) -> Self {
        Self {
            actors: requests
                .iter()
                .filter(|record| !settling.holds(record.actor as usize))
                .flat_map(|record| match record.request.decode() {
                    Request::Move(target) => [Some(record.actor), Some(target as u32)],
                    Request::Arrive => [Some(record.actor), None],
                    _ => [None, None],
                })
                .flatten()
                .collect(),
        }
    }

    pub fn apply(&self, world: &World, petitions: StreamStore) {
        match self.actors.len() {
            0 => {}
            _ => {
                let actors = self.actors.iter().copied().collect::<Vec<_>>();
                let accounts = TableStore::filled::<MoveAccount, MoveAccountMirror, _>(
                    &world.device,
                    &actors,
                    |moves, row, actor| moves.set_actor(row, *actor),
                );
                world
                    .beside([accounts])
                    .play()
                    .hand_over::<Petitions>(petitions)
                    .run(pay_independent_fares)
                    .run(settle_moves);
            }
        }
    }
}
