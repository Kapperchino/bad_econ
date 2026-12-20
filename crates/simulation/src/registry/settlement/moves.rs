use super::super::{
    PendingRecord,
    records::Petitions,
    request::Request,
    systems::{MoveAccount, MoveAccountMirror, settle_moves},
};
use bad_econ_core::{stream::StreamStore, world::TableStore};
use bad_econ_world::world::World;
use std::{cmp::Ordering, collections::BTreeMap};

#[derive(Clone, Copy, Default)]
struct Arrivals {
    earlier: u32,
    later: u32,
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

pub(super) struct SettlingRows {
    words: Vec<u64>,
}

impl SettlingRows {
    pub fn connected(
        actors: usize,
        requests: &[PendingRecord],
        selected: impl Iterator<Item = usize>,
    ) -> Self {
        let movements = requests.iter().filter_map(Movement::of).collect::<Vec<_>>();
        let mut settling = Self {
            words: vec![0; actors.div_ceil(u64::BITS as usize)],
        };
        selected.for_each(|actor| settling.join(actor));
        while settling.spread(&movements) > 0 {}
        settling
    }

    fn join(&mut self, actor: usize) {
        self.words[actor / u64::BITS as usize] |= 1 << (actor % u64::BITS as usize);
    }

    fn holds(&self, actor: usize) -> bool {
        self.words[actor / u64::BITS as usize] >> (actor % u64::BITS as usize) & 1 != 0
    }

    fn spread(&mut self, movements: &[Movement]) -> usize {
        movements.iter().fold(0, |joined, &Movement { from, to }| {
            match self.holds(from) == self.holds(to) {
                true => joined,
                false => {
                    self.join(from);
                    self.join(to);
                    joined + 1
                }
            }
        })
    }

    pub fn rows(&self) -> Vec<usize> {
        self.words
            .iter()
            .enumerate()
            .filter(|(_, word)| **word != 0)
            .flat_map(|(at, &word)| {
                let first = at * u64::BITS as usize;
                (0..u64::BITS as usize)
                    .filter(move |bit| word >> bit & 1 != 0)
                    .map(move |bit| first + bit)
            })
            .collect()
    }
}

pub(super) struct IndependentMoves {
    accounts: BTreeMap<usize, Arrivals>,
}

impl IndependentMoves {
    pub fn new(requests: &[PendingRecord], settling: &SettlingRows) -> Self {
        let mut accounts = BTreeMap::<usize, Arrivals>::new();
        for record in requests
            .iter()
            .filter(|record| !settling.holds(record.actor as usize))
        {
            let actor = record.actor as usize;
            match record.request.decode() {
                Request::Move(target) => {
                    accounts.entry(actor).or_default();
                    let receiver = accounts.entry(target).or_default();
                    match actor.cmp(&target) {
                        Ordering::Less => receiver.earlier += 1,
                        Ordering::Equal | Ordering::Greater => receiver.later += 1,
                    }
                }
                Request::Arrive => {
                    accounts.entry(actor).or_default();
                }
                _ => (),
            }
        }
        Self { accounts }
    }

    pub fn apply(&self, world: &World, petitions: StreamStore) {
        match self.accounts.len() {
            0 => {}
            _ => {
                let accounts = TableStore::filled::<MoveAccount, MoveAccountMirror, _>(
                    &world.device,
                    &self.accounts,
                    |moves, row, (&actor, arrivals)| {
                        moves.set_actor(row, actor as u32);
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
