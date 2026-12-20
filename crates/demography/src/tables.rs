use super::kernels::{OccupationalExposure, probability_draw};
use super::{DemographyParameters, LIVING, NO_WORKER, PERSON_DRAWS, Policy, PopulationModel};
use bad_econ_compute::{
    storage::{tiles::Words, words::*},
    system::AsBufferArg,
};
use bad_econ_core::{
    parameters::Parameters,
    system::Resource,
    table,
    table::{Ref, Unique},
};
use bad_econ_domain::{Field, Good, Legislation};
use bad_econ_world::{
    state::{ActorTable, Ledger},
    tables::{Actor, Residence, Residences},
};
use burn_wgpu::CubeTensor;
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

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub(super) struct Samples {
    words: Words,
}

impl Resource for Samples {
    const NAME: &'static str = "mortality_samples";
}

impl Samples {
    pub fn launch(samples: &CubeTensor) -> SamplesLaunch {
        SamplesLaunch {
            words: samples.buffer_arg(),
        }
    }
}

#[cube]
impl Samples {
    pub fn value(&self, index: u32) -> f32 {
        f32::reinterpret(self.words.get(index))
    }

    pub fn person(&self, person: u32, #[comptime] draw: usize) -> f32 {
        self.value(person * comptime!(PERSON_DRAWS as u32) + comptime!(draw as u32))
    }

    pub fn draw(&self, person: u32, #[comptime] draw: usize) -> Ticks {
        probability_draw(
            self.person(person, draw),
            self.person(person, comptime!(draw + 1)),
        )
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub(super) struct PolicyTables {
    pub parameters: DemographyParameters,
    food: Words,
    background: Words,
    occupational: Words,
    vulnerability: Words,
    cold_vulnerability: Words,
    #[cube(comptime)]
    pub model: PopulationModel,
}

impl Resource for PolicyTables {
    const NAME: &'static str = "demographic_policy";
    const BINDINGS: usize = 5;
}

impl PolicyTables {
    pub fn launch(
        policy: &Policy,
        legislation: &Legislation,
        model: PopulationModel,
    ) -> PolicyTablesLaunch {
        PolicyTablesLaunch {
            parameters: policy.parameters.enacting(legislation).launch(),
            food: policy.food.buffer_arg(),
            background: policy.background.buffer_arg(),
            occupational: policy.occupational.buffer_arg(),
            vulnerability: policy.vulnerability.buffer_arg(),
            cold_vulnerability: policy.cold_vulnerability.buffer_arg(),
            model,
        }
    }
}

#[cube]
impl PolicyTables {
    pub fn food(&self, band: u32) -> u32 {
        self.food.get(band)
    }

    pub fn background(&self, band: u32) -> u32 {
        self.background.get(band)
    }

    pub fn vulnerability(&self, band: u32) -> u32 {
        self.vulnerability.get(band)
    }

    pub fn cold_vulnerability(&self, band: u32) -> u32 {
        self.cold_vulnerability.get(band)
    }

    pub fn workplace_risk(
        &self,
        ledger: &Ledger<'_>,
        actors: &ActorTable,
        firm: u32,
        minutes: u32,
        fatigue: u32,
    ) -> Ticks {
        OccupationalExposure {
            minutes,
            condition: ledger.number(Field::EquipmentCondition, firm),
            safety: ledger.number(Field::SafetyProvision, firm),
            fatigue,
            method: ledger.number(Field::ActiveMethod, firm),
        }
        .risk(
            self.occupational.get(actors.kind(firm).bits() - 1),
            self.parameters.reference_minutes,
        )
    }

    fn unprotected_risk(&self, #[comptime] good: Good, minutes: u32, fatigue: u32) -> Ticks {
        OccupationalExposure::unprotected(minutes, fatigue).risk(
            self.occupational.get(comptime!(good.index() as u32)),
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
