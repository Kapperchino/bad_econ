use super::kernels::{OccupationalExposure, probability_draw};
use super::{DemographyParameters, LIVING, PERSON_DRAWS, PopulationModel};
use bad_econ_agents::public::earner::NO_WORKER;
use bad_econ_compute::storage::layout::LOW_WORD;
use bad_econ_compute::storage::words::*;
use bad_econ_core::table::Reading;
use bad_econ_core::{
    bundle,
    lookup::{Lookup, Numbers},
    parameters,
    system::Clock,
    table,
    table::{Ref, Unique},
};
use bad_econ_domain::Good;
use bad_econ_world::{
    configuration::EconomyConfig,
    purses::Means,
    tables::{Actor, ActorView, Actors, Profiles, Residence, Residences},
};
use cubecl::prelude::*;

#[table]
pub struct Resident {
    identity: Ticks,
    household: Ref<Actor>,
    age: u32,
    sex: u32,
    cause: u32,
    death_day: u32,
    employer: Option<Ref<Actor>>,
    work: u32,
    fatigue: u32,
    famine_exposure: u32,
    cold_exposure: u32,
    birth_cooldown: u32,
}

#[table]
pub struct Departure {
    parent: Ref<Actor>,
    household: Ref<Actor>,
    person: Ticks,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(super) struct MemberSpan {
    pub start: u32,
    pub count: u32,
}

#[cube]
impl MemberSpan {
    pub fn of(residences: &Residences, household: u32) -> MemberSpan {
        let residence = residences.at(Ref::<Residence>::new(household));
        MemberSpan {
            start: residence.first(),
            count: residence.members(),
        }
    }

    pub fn holds(&self, person: u32) -> bool {
        self.count > 0 && person >= self.start && person - self.start < self.count
    }

    pub fn find(&self, residents: &Residents, identity: Ticks) -> u32 {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        for offset in 0..self.count {
            let person = self.start + offset;
            let held = residents.at(Ref::<Resident>::new(person)).identity();
            worker = select(equal(held, identity), person, worker);
        }
        worker
    }

    pub fn first_eligible(&self, residents: &Residents, parameters: &DemographyParameters) -> u32 {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        for offset in 0..self.count {
            let resident = residents.at(Ref::<Resident>::new(self.start + offset));
            let eligible = parameters.is_working_age(resident.age()) && resident.cause() == LIVING;
            worker = select(eligible && worker == NO_WORKER, self.start + offset, worker);
        }
        worker
    }
}

#[cube]
pub(super) fn member(residents: &Residents, person: u32) -> ResidentRow {
    residents.claim(Unique::<Resident>::assume(Ref::<Resident>::new(person)))
}

#[derive(Clone)]
pub struct Fates;

impl Numbers for Fates {
    type Number = f32;
}

#[cube]
pub(super) fn fate(samples: &Lookup<Fates>, person: u32, #[comptime] draw: usize) -> f32 {
    samples.at(person * comptime!(PERSON_DRAWS as u32) + comptime!(draw as u32))
}

#[cube]
pub(super) fn fine_fate(samples: &Lookup<Fates>, person: u32, #[comptime] draw: usize) -> Ticks {
    probability_draw(
        fate(samples, person, draw),
        fate(samples, person, comptime!(draw + 1)),
    )
}

#[table]
pub struct AgeRisk {
    food: u32,
    background: u32,
    famine: u32,
    cold: u32,
}

#[table]
pub struct TradeRisk {
    occupational: u32,
}

#[parameters]
pub struct Population {
    #[cube(comptime)]
    pub model: PopulationModel,
}

#[bundle]
pub(super) struct PolicyTables {
    pub parameters: DemographyParameters,
    pub population: Population,
    ages: AgeRisks,
    trades: TradeRisks,
}

#[bundle]
pub(super) struct Homes {
    pub config: EconomyConfig,
    pub actors: Actors,
    pub residents: Residents,
    pub residences: Residences,
    pub policy: PolicyTables,
    pub means: Means,
    pub clock: Clock,
}

#[cube]
impl PolicyTables {
    fn age(&self, band: u32) -> AgeRiskView {
        self.ages.at(Ref::<AgeRisk>::new(band))
    }

    fn occupational(&self, trade: u32) -> u32 {
        self.trades.at(Ref::<TradeRisk>::new(trade)).occupational()
    }

    pub fn food(&self, band: u32) -> u32 {
        self.age(band).food()
    }

    pub fn background(&self, band: u32) -> u32 {
        self.age(band).background()
    }

    pub fn vulnerability(&self, band: u32) -> u32 {
        self.age(band).famine()
    }

    pub fn cold_vulnerability(&self, band: u32) -> u32 {
        self.age(band).cold()
    }

    pub fn workplace_risk(
        &self,
        profiles: &Profiles<Reading>,
        firm: &ActorView,
        minutes: u32,
        fatigue: u32,
    ) -> Ticks {
        OccupationalExposure {
            minutes,
            condition: firm.equipment_condition().extract(LOW_WORD),
            safety: firm.safety_provision().extract(LOW_WORD),
            fatigue,
            method: firm.active_method().extract(LOW_WORD),
        }
        .risk(
            self.occupational(profiles.at(Ref::beside(firm.id())).kind().bits() - 1),
            self.parameters.reference_minutes,
        )
    }

    fn unprotected_risk(&self, #[comptime] good: Good, minutes: u32, fatigue: u32) -> Ticks {
        OccupationalExposure::unprotected(minutes, fatigue).risk(
            self.occupational(comptime!(good.index() as u32)),
            self.parameters.reference_minutes,
        )
    }

    pub fn medical_risk(&self, minutes: u32, fatigue: u32) -> Ticks {
        OccupationalExposure::unprotected(minutes, fatigue)
            .risk(self.parameters.medical, self.parameters.reference_minutes)
    }

    pub fn household_risk(&self, minutes: u32, fatigue: u32) -> Ticks {
        self.unprotected_risk(Good::Grain, minutes, fatigue)
    }

    pub fn cartage_risk(&self, minutes: u32, fatigue: u32) -> Ticks {
        self.unprotected_risk(Good::Railway, minutes, fatigue)
    }
}
