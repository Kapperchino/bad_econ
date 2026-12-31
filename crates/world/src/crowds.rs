use crate::{
    kinds::*,
    stock::each_good,
    tables::{Actor, Actors, Profiles, Settlement},
    towns::HomeTowns,
    world::World,
};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{
    layout::LOW_WORD,
    words::{divide, narrowed, native},
};
use bad_econ_core::{
    bundle,
    groups::{Each, Fineness, Groups, Member, attributes},
    model,
    system::{Draw, Purpose},
    table,
    table::{At, Link, Reading, Ref, TableName},
    world,
};
use bad_econ_domain::Good;

const RANK_BITS: u32 = 12;
const STEP_BITS: u32 = 4;

struct Lots;

impl Purpose for Lots {
    const NAME: &'static str = "lots";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gathering {
    Shopping,
    Employment,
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
                Gathering::Shopping => day.run(gather_shoppers),
                Gathering::Employment => day.run(gather_workers),
            };
        },
    )
}

#[bundle]
pub struct CrowdOf {
    standings: Option<Standings>,
}

#[calculation]
impl CrowdOf {
    pub fn household(&self, row: u32) -> u32 {
        match &self.standings {
            Some(standings) => standings
                .at(Ref::<Standing>::new(row))
                .crowd()
                .target()
                .row(),
            None => row,
        }
    }
}

#[calculation]
fn wealth_rank(each: u64) -> u32 {
    let steps = const { 1u64 << STEP_BITS };
    let doublings = const { u64::BITS - 1 } - u64::leading_zeros(max(each, steps));
    let above = doublings - const { STEP_BITS };
    let step = (each >> (above as u64)) as u32;
    select(
        each < steps,
        each as u32,
        (above << const { STEP_BITS }) + step,
    )
}

#[calculation]
fn is_household(profiles: &Profiles<Reading>, standing: &StandingRow) -> bool {
    profiles
        .at(Ref::beside(standing.id()))
        .kind()
        .is_household()
}

#[calculation]
fn join(standing: &mut StandingRow, profiles: &Profiles<Reading>, towns: &HomeTowns, rank: u32) {
    let home = profiles.at(Ref::beside(standing.id())).location();
    for attribute in Likeness::ALL {
        let value = match const { attribute } {
            Likeness::Town => towns.of(home),
            Likeness::Rank => rank,
        };
        standing.traits[At::<Each<Likeness>>::new(const { attribute as u32 })] = value;
    }
    standing.crowd = Link::<Crowd>::some(Ref::<Crowd>::new(0u32));
}

#[model]
fn gather_shoppers(
    standing: &mut Standing,
    actors: Actors,
    profiles: Profiles<Reading>,
    towns: HomeTowns,
) {
    if is_household(&profiles, &standing) {
        let household = actors.at(Ref::<Actor>::beside(standing.id()));
        let people = max(household.living_members().extract(LOW_WORD), 1);
        let price = max(household.food_price().extract(LOW_WORD), 1);
        let each = native(divide(household.cash(), people));
        let scaled = min(each, const { u64::MAX >> STEP_BITS }) << const { STEP_BITS as u64 };
        let power = native(divide(narrowed(scaled), price));
        let bread = household.inventory(each_good(good_word(Good::Bread)));
        let reserve = min(native(divide(bread, people)), 7u64) as u32;
        let rank = (min(wealth_rank(power), 511u32) << 3u32) | reserve;
        join(&mut standing, &profiles, &towns, rank);
    }
}

#[model]
fn gather_workers(
    standing: &mut Standing,
    actors: Actors,
    profiles: Profiles<Reading>,
    towns: HomeTowns,
    draw: Draw<Lots>,
) {
    if is_household(&profiles, &standing) {
        let household = actors.at(Ref::<Actor>::beside(standing.id()));
        let workers = max(household.eligible_workers().extract(LOW_WORD), 1);
        let earnings = native(divide(household.income_forecast(), workers));
        let contracted = (household.job().extract(LOW_WORD) > 0) as u32;
        let profile = profiles.at(Ref::beside(standing.id()));
        let tie = draw.for_subject(profile.sequence(), 0) >> 28u32;
        let available = min(household.time().extract(LOW_WORD) / workers / 120, 7u32);
        let rank = (contracted << 11u32)
            | (available << 8u32)
            | (min(wealth_rank(earnings) >> 4u32, 15u32) << 4u32)
            | tie;
        join(&mut standing, &profiles, &towns, rank);
    }
}
