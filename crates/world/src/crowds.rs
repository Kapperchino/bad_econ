use crate::{
    kinds::{Kind, KindExpand},
    tables::{Actor, Actors, Profiles, Settlement},
    towns::HomeTowns,
    world::World,
};
use bad_econ_compute::storage::{
    layout::LOW_WORD,
    words::{divide, native},
};
use bad_econ_core::{
    bundle,
    groups::{Each, Fineness, Groups, Member, attributes},
    system,
    system::{Draw, Purpose},
    table,
    table::{At, Link, Reading, Ref, TableName},
    world,
};
use cubecl::prelude::*;

const RANK_BITS: u32 = 12;
const STEP_BITS: u32 = 4;

struct Lots;

impl Purpose for Lots {
    const NAME: &'static str = "lots";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gathering {
    ByWealth,
    ByLot,
}

attributes! {
    pub enum Likeness {
        Town: Strict,
        Rank: Fine,
    }
}

pub struct Crowd;

impl TableName for Crowd {
    const NAME: &'static str = "Crowd";
}

#[table]
pub struct Standing {
    traits: Indexed<Each<Likeness>, u32>,
    crowd: Link<Crowd>,
}

impl Member for Standing {
    type Attribute = Likeness;
    type Traits = standing::traits;
    type Group = standing::crowd;

    fn values(attribute: Likeness, world: &world::World) -> usize {
        match attribute {
            Likeness::Town => world.table(Settlement::NAME).rows,
            Likeness::Rank => 1 << RANK_BITS,
        }
    }
}

pub fn gather(world: &World, gathering: Gathering) -> Groups {
    let config = world.config();
    let orders = world.scenario.config().orders().get() as usize;
    Groups::gather::<Standing>(
        world,
        config.actors as usize,
        Fineness::reaching(orders, config.first_firm as usize),
        |day| {
            match gathering {
                Gathering::ByWealth => day.run(stand_by_wealth),
                Gathering::ByLot => day.run(stand_by_lot),
            };
        },
    )
}

#[bundle]
pub struct CrowdOf {
    standings: ComptimeOption<Standings>,
}

#[cube]
impl CrowdOf {
    pub fn household(&self, row: u32) -> u32 {
        #[comptime]
        match &self.standings {
            ComptimeOption::Some(standings) => standings
                .at(Ref::<Standing>::new(row))
                .crowd()
                .target()
                .row(),
            ComptimeOption::None => row,
        }
    }
}

#[cube]
fn wealth_rank(each: u64) -> u32 {
    let steps = comptime!(1u64 << STEP_BITS);
    let doublings = comptime!(u64::BITS - 1) - u64::leading_zeros(max(each, steps));
    let above = doublings - comptime!(STEP_BITS);
    let step = u32::cast_from(each >> u64::cast_from(above));
    select(
        each < steps,
        u32::cast_from(each),
        (above << comptime!(STEP_BITS)) + step,
    )
}

#[cube]
fn is_household(profiles: &Profiles<Reading>, standing: &StandingRow) -> bool {
    profiles
        .at(Ref::beside(standing.id()))
        .kind()
        .is_household()
}

#[cube]
fn join(standing: &mut StandingRow, profiles: &Profiles<Reading>, towns: &HomeTowns, rank: u32) {
    let home = profiles.at(Ref::beside(standing.id())).location();
    for attribute in Likeness::ALL {
        let value = match comptime!(attribute) {
            Likeness::Town => towns.of(home),
            Likeness::Rank => rank,
        };
        standing.set_traits(
            At::<Each<Likeness>>::new(comptime!(attribute as u32)),
            value,
        );
    }
    standing.set_crowd(Link::<Crowd>::some(Ref::<Crowd>::new(0u32)));
}

#[system(over = Standing)]
fn stand_by_wealth(
    mut standing: StandingRow,
    actors: Actors,
    profiles: Profiles<Reading>,
    towns: HomeTowns,
) {
    if is_household(&profiles, &standing) {
        let household = actors.at(Ref::<Actor>::beside(standing.id()));
        let people = max(household.living_members().extract(LOW_WORD), 1);
        let rank = wealth_rank(native(divide(household.cash(), people)));
        join(&mut standing, &profiles, &towns, rank);
    }
}

#[system(over = Standing)]
fn stand_by_lot(
    mut standing: StandingRow,
    profiles: Profiles<Reading>,
    towns: HomeTowns,
    draw: Draw<Lots>,
) {
    if is_household(&profiles, &standing) {
        let lot = draw.word(0) >> comptime!(u32::BITS - RANK_BITS);
        join(&mut standing, &profiles, &towns, lot);
    }
}
