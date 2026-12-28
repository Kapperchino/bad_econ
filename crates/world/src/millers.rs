use crate::{
    crews::Roster,
    lodgings::share,
    tables::{ActorView, Crew, CrewRow, CrewView, Grinder},
};
use bad_econ_compute::storage::{layout::LOW_WORD, words::*};
use bad_econ_core::table::{At, Ref};
use bad_econ_domain::MILL_SEATS;
use cubecl::prelude::*;

pub const ROUNDS: u32 = MILL_SEATS as u32;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Milling {
    pub mill: u32,
    pub farmers: u32,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Portion {
    before: u32,
    farmers: u32,
    whole: u32,
}

#[cube]
impl Milling {
    pub fn at(crew: &CrewView, seat: u32) -> Milling {
        let seat = At::<Grinder>::new(seat);
        Milling {
            mill: crew.mill(seat),
            farmers: crew.farmers(seat),
        }
    }

    fn settle(&self, crew: &mut CrewRow, seat: u32) {
        let seat = At::<Grinder>::new(seat);
        crew.set_mill(seat, select(self.farmers > 0, self.mill, 0));
        crew.set_farmers(seat, self.farmers);
    }

    fn seat_in(&self, crew: &CrewView) -> u32 {
        let none = comptime!(ROUNDS).runtime();
        let mut own = none;
        let mut least = 0u32;
        for seat in 0..comptime!(ROUNDS) {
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

#[cube]
impl Portion {
    pub fn of(&self, amount: u64) -> u64 {
        let whole = u64::cast_from(max(self.whole, 1));
        let past = u64::cast_from(self.before + self.farmers);
        quotient(amount * past, whole) - quotient(amount * u64::cast_from(self.before), whole)
    }
}

#[cube]
fn farmers_among(crew: &CrewView, seats: u32) -> u32 {
    let mut farmers = 0u32;
    for seat in 0..seats {
        farmers += Milling::at(crew, seat).farmers;
    }
    farmers
}

#[cube]
fn main_mill(crew: &CrewView) -> u32 {
    let mut main = Milling {
        mill: 0u32,
        farmers: 0u32,
    };
    for seat in 0..comptime!(ROUNDS) {
        let held = Milling::at(crew, seat);
        let larger = held.farmers > main.farmers;
        main.mill = select(larger, held.mill, main.mill);
        main.farmers = select(larger, held.farmers, main.farmers);
    }
    main.mill
}

#[cube]
pub fn rounds(roster: &Roster, row: u32) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => 1u32.runtime(),
        ComptimeOption::Some(crews) => {
            select(row < crews.count(), comptime!(ROUNDS).runtime(), 0u32)
        }
    }
}

#[cube]
pub fn mill_of(roster: &Roster, household: &ActorView, seat: u32) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => household.miller().extract(LOW_WORD),
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(household.id().row()));
            Milling::at(&crew, seat).mill
        }
    }
}

#[cube]
pub fn portion_of(roster: &Roster, household: &ActorView, seat: u32) -> Portion {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => Portion {
            before: 0u32,
            farmers: 1u32,
            whole: 1u32,
        },
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(household.id().row()));
            Portion {
                before: farmers_among(&crew, seat),
                farmers: Milling::at(&crew, seat).farmers,
                whole: farmers_among(&crew, comptime!(ROUNDS)),
            }
        }
    }
}

#[cube]
pub fn mills_wanted(host: &CrewView, guest: &CrewView) -> u32 {
    let mut wanted = 0u32;
    for seat in 0..comptime!(ROUNDS) {
        let arriving = Milling::at(guest, seat);
        let mut shared = false;
        for other in 0..comptime!(ROUNDS) {
            let held = Milling::at(host, other);
            shared = shared || (held.farmers > 0 && held.mill == arriving.mill);
        }
        wanted += u32::cast_from(Milling::at(host, seat).farmers > 0);
        wanted += u32::cast_from(arriving.farmers > 0 && !shared);
    }
    wanted
}

#[cube]
pub fn share_mills(giver: &mut CrewRow, host: &mut CrewRow, movers: u32, living: u32) {
    let farmers = farmers_among(&giver.view(), comptime!(ROUNDS));
    let kept = share(farmers, living - min(movers, living), living);
    let moving = farmers - kept;
    let mut seen = 0u32;
    for seat in 0..comptime!(ROUNDS) {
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

#[cube]
pub fn report_mill(crew: &CrewView) -> Ticks {
    ticks(main_mill(crew), 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{CrewMirror, Crews};
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_core::{parameters, system, system::RowId, table::Unique, world::WorldBuilder};
    use std::collections::BTreeMap;

    const LIVING: u32 = 1_000;

    #[parameters]
    struct Movers {
        people: u32,
    }

    #[system(over = Crew)]
    fn move_some(id: RowId, crews: Crews, movers: Movers) {
        if id.row.is_multiple_of(2) {
            let mut giver = crews.claim(Unique::<Crew>::assume(Ref::<Crew>::new(id.row)));
            let mut host = crews.claim(Unique::<Crew>::assume(Ref::<Crew>::new(id.row + 1)));
            share_mills(&mut giver, &mut host, movers.people, comptime!(LIVING));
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
