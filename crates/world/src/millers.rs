use crate::{
    crews::Roster,
    lodgings::share,
    tables::{ActorView, Crew, CrewRow, CrewView, Grinder},
};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{layout::LOW_WORD, words::*};
use bad_econ_core::table::{At, Ref};
use bad_econ_domain::MILL_SEATS;

pub const ROUNDS: u32 = MILL_SEATS as u32;

#[value]
#[derive(Clone, Copy)]
pub struct Milling {
    pub mill: u32,
    pub farmers: u32,
}

#[value]
#[derive(Clone, Copy)]
pub struct Portion {
    before: u32,
    farmers: u32,
    whole: u32,
}

#[calculation]
impl Milling {
    pub fn at(crew: &CrewView, seat: u32) -> Milling {
        let seat = At::<Grinder>::new(seat);
        Milling {
            mill: crew.mill[seat],
            farmers: crew.farmers[seat],
        }
    }

    fn settle(&self, crew: &mut CrewRow, seat: u32) {
        let seat = At::<Grinder>::new(seat);
        crew.mill[seat] = select(self.farmers > 0, self.mill, 0);
        crew.farmers[seat] = self.farmers;
    }

    fn seat_in(&self, crew: &CrewView) -> u32 {
        let none: u32 = const { ROUNDS };
        let mut own = none;
        let mut least = 0u32;
        for seat in 0..const { ROUNDS } {
            let held = Milling::at(crew, seat);
            let smallest = Milling::at(crew, least);
            own = select(own == none && held.mill == self.mill, seat, own);
            least = select(held.farmers < smallest.farmers, seat, least);
        }
        select(own == none, least, own)
    }

    fn join(&self, crew: &mut CrewRow) {
        if self.farmers > 0 {
            let seat = self.seat_in(&crew.view());
            let held = Milling::at(&crew.view(), seat);
            Milling {
                mill: select(held.farmers > self.farmers, held.mill, self.mill),
                farmers: held.farmers + self.farmers,
            }
            .settle(crew, seat);
        }
    }
}

#[calculation]
impl Portion {
    pub fn of(&self, amount: u64) -> u64 {
        let whole = max(self.whole, 1) as u64;
        let past = (self.before + self.farmers) as u64;
        quotient(amount * past, whole) - quotient(amount * (self.before as u64), whole)
    }
}

#[calculation]
fn farmers_among(crew: &CrewView, seats: u32) -> u32 {
    let mut farmers = 0u32;
    for seat in 0..seats {
        farmers += Milling::at(crew, seat).farmers;
    }
    farmers
}

#[calculation]
fn main_mill(crew: &CrewView) -> u32 {
    let mut main = Milling {
        mill: 0u32,
        farmers: 0u32,
    };
    for seat in 0..const { ROUNDS } {
        let held = Milling::at(crew, seat);
        let larger = held.farmers > main.farmers;
        main.mill = select(larger, held.mill, main.mill);
        main.farmers = select(larger, held.farmers, main.farmers);
    }
    main.mill
}

#[calculation]
pub fn rounds(roster: &Roster, row: u32) -> u32 {
    match &roster.crews {
        None => 1u32,
        Some(crews) => select(row < crews.count(), const { ROUNDS }, 0u32),
    }
}

#[calculation]
pub fn mill_of(roster: &Roster, household: &ActorView, seat: u32) -> u32 {
    match &roster.crews {
        None => household.miller.extract(LOW_WORD),
        Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(household.id().row()));
            Milling::at(&crew, seat).mill
        }
    }
}

#[calculation]
pub fn portion_of(roster: &Roster, household: &ActorView, seat: u32) -> Portion {
    match &roster.crews {
        None => Portion {
            before: 0u32,
            farmers: 1u32,
            whole: 1u32,
        },
        Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(household.id().row()));
            Portion {
                before: farmers_among(&crew, seat),
                farmers: Milling::at(&crew, seat).farmers,
                whole: farmers_among(&crew, const { ROUNDS }),
            }
        }
    }
}

#[calculation]
pub fn mills_wanted(host: &CrewView, guest: &CrewView) -> u32 {
    let mut wanted = 0u32;
    for seat in 0..const { ROUNDS } {
        let arriving = Milling::at(guest, seat);
        let mut shared = false;
        for other in 0..const { ROUNDS } {
            let held = Milling::at(host, other);
            shared = shared || (held.farmers > 0 && held.mill == arriving.mill);
        }
        wanted += (Milling::at(host, seat).farmers > 0) as u32;
        wanted += (arriving.farmers > 0 && !shared) as u32;
    }
    wanted
}

#[calculation]
pub fn share_mills(giver: &mut CrewRow, host: &mut CrewRow, movers: u32, living: u32) {
    let farmers = farmers_among(&giver.view(), const { ROUNDS });
    let kept = share(farmers, living - min(movers, living), living);
    let moving = farmers - kept;
    let mut seen = 0u32;
    for seat in 0..const { ROUNDS } {
        let held = Milling::at(&giver.view(), seat);
        let past = seen + held.farmers;
        let leaving = share(past, moving, farmers) - share(seen, moving, farmers);
        Milling {
            mill: held.mill,
            farmers: leaving,
        }
        .join(host);
        Milling {
            mill: held.mill,
            farmers: held.farmers - leaving,
        }
        .settle(giver, seat);
        seen = past;
    }
}

#[calculation]
pub fn report_mill(crew: &CrewView) -> Ticks {
    ticks(main_mill(crew), 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{CrewMirror, Crews};
    use anyhow::Result;
    use bad_econ_core::testing::device;
    use bad_econ_core::{model, parameters, system::RowId, world::WorldBuilder};
    use std::collections::BTreeMap;

    const LIVING: u32 = 1_000;

    #[parameters]
    struct Movers {
        people: u32,
    }

    #[model(Crew)]
    fn move_some(id: RowId, crews: Crews, movers: Movers) {
        if id.row.is_multiple_of(2) {
            let mut giver = crews.claim_at(Ref::<Crew>::new(id.row));
            let mut host = crews.claim_at(Ref::<Crew>::new(id.row + 1));
            share_mills(&mut giver, &mut host, movers.people, const { LIVING });
        }
    }

    fn farmers(table: &CrewMirror, pair: usize) -> BTreeMap<u32, u32> {
        (0..2 * MILL_SEATS)
            .map(|seat| (pair * 2 + seat / MILL_SEATS, seat % MILL_SEATS))
            .map(|(group, seat)| (table.mill(group, seat), table.farmers(group, seat)))
            .filter(|&(_, farmers)| farmers > 0)
            .fold(BTreeMap::new(), |mut held, (mill, farmers)| {
                *held.entry(mill).or_insert(0) += farmers;
                held
            })
    }

    #[test]
    fn farmers_keep_their_mills_when_groups_split_and_merge_on_gpu() -> Result<()> {
        let pairs = 200;
        let mut builder = WorldBuilder::default();
        builder.table::<Crew>().rows::<Crew>(2 * pairs);
        let mut world = builder.build(device(64)?, 42)?;
        world.fill::<Crew>(|table, group| {
            (0..group % 5).for_each(|seat| {
                table.set_mill(group, seat, (group / 2 + seat * 3) as u32 % 13 + 1);
                table.set_farmers(group, seat, (group * 7 + seat * 5) as u32 % 40 + 1);
            });
        });
        let table = world.read::<Crew>()?;
        let before = (0..pairs)
            .map(|pair| farmers(&table, pair))
            .collect::<Vec<_>>();
        [0, 1, 333, LIVING].into_iter().try_for_each(|people| {
            world.play().tune(Movers { people }).run(move_some);
            let table = world.read::<Crew>()?;
            (0..pairs).for_each(|pair| {
                assert_eq!(farmers(&table, pair), before[pair], "{people} moved");
            });
            Ok(())
        })
    }
}
