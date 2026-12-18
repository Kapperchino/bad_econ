use super::kernels::{OccupationalExposure, probability_draw};
use super::{
    DemographyParameters, HouseholdRange, LIVING, NO_WORKER, PERSON_DRAWS, PersonLayout as P,
    Policy,
};
use bad_econ_compute::{
    Device,
    capabilities::PlaneWidth,
    parallel::{Reduction, ScanMode, reduce},
    storage::{tiles::Words, words::*},
    system::{AsBufferArg, Members},
};
use bad_econ_core::system::Resource;
use bad_econ_domain::{Field, Good, Legislation};
use bad_econ_world::state::{ActorTable, Ledger};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct PersonRecord {
    words: Words,
    base: u32,
}

#[cube]
impl PersonRecord {
    pub fn number(&self, #[comptime] field: usize) -> u32 {
        self.words.get(self.base + comptime!(field as u32))
    }

    pub fn amount(&self, #[comptime] field: usize) -> Ticks {
        self.words.amount(self.base + comptime!(field as u32))
    }

    pub fn set_number(&mut self, #[comptime] field: usize, value: u32) {
        self.words.set(self.base + comptime!(field as u32), value);
    }

    pub fn copy_from(&mut self, source: &PersonRecord) {
        #[unroll]
        for word in 0..P::WORDS {
            self.words.set(
                self.base + comptime!(word as u32),
                source.words.get(source.base + comptime!(word as u32)),
            );
        }
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub(super) struct People {
    words: Words,
}

impl People {
    pub fn launch(people: &CubeTensor) -> PeopleLaunch {
        PeopleLaunch {
            words: people.buffer_arg(),
        }
    }
}

#[cube]
impl People {
    pub fn at(&self, person: u32) -> PersonRecord {
        PersonRecord {
            words: self.words.clone(),
            base: person * comptime!(P::WORDS as u32),
        }
    }

    pub fn identity(&self, person: u32) -> Ticks {
        self.at(person).amount(P::IDENTITY)
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct MemberSpan {
    pub start: u32,
    pub count: u32,
}

#[cube]
impl MemberSpan {
    pub fn holds(&self, person: u32) -> bool {
        self.count > 0 && person >= self.start && person - self.start < self.count
    }

    pub fn find(&self, people: &People, identity: Ticks) -> u32 {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        for offset in 0..self.count {
            let person = self.start + offset;
            worker = select(equal(people.identity(person), identity), person, worker);
        }
        worker
    }

    pub fn first_eligible(&self, people: &People, parameters: &DemographyParameters) -> u32 {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        for offset in 0..self.count {
            let person = people.at(self.start + offset);
            let age = person.number(P::AGE);
            let eligible = parameters.is_working_age(age) && person.number(P::CAUSE) == LIVING;
            worker = select(eligible && worker == NO_WORKER, self.start + offset, worker);
        }
        worker
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub(super) struct RangeTable {
    words: Words,
}

impl RangeTable {
    pub fn launch(ranges: &CubeTensor) -> RangeTableLaunch {
        RangeTableLaunch {
            words: ranges.buffer_arg(),
        }
    }
}

#[cube]
impl RangeTable {
    pub fn span(&self, household: u32) -> MemberSpan {
        MemberSpan {
            start: self.start(household),
            count: self.count(household),
        }
    }

    pub fn start(&self, household: u32) -> u32 {
        self.words.get(
            household * comptime!(HouseholdRange::WORDS as u32)
                + comptime!(HouseholdRange::START as u32),
        )
    }

    pub fn count(&self, household: u32) -> u32 {
        self.words.get(
            household * comptime!(HouseholdRange::WORDS as u32)
                + comptime!(HouseholdRange::COUNT as u32),
        )
    }

    pub fn set(&mut self, household: u32, span: MemberSpan) {
        let base = household * comptime!(HouseholdRange::WORDS as u32);
        self.words
            .set(base + comptime!(HouseholdRange::START as u32), span.start);
        self.words
            .set(base + comptime!(HouseholdRange::COUNT as u32), span.count);
    }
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
}

impl PolicyTables {
    pub fn launch(policy: &Policy, legislation: &Legislation) -> PolicyTablesLaunch {
        PolicyTablesLaunch {
            parameters: policy.parameters.enacting(legislation).launch(),
            food: policy.food.buffer_arg(),
            background: policy.background.buffer_arg(),
            occupational: policy.occupational.buffer_arg(),
            vulnerability: policy.vulnerability.buffer_arg(),
            cold_vulnerability: policy.cold_vulnerability.buffer_arg(),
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PartialLanes {
    Plane,
    Workgroup,
}

impl PartialLanes {
    pub fn new(device: &Device) -> Self {
        match (ScanMode::new(device), device.capabilities.plane_width()) {
            (ScanMode::Plane, PlaneWidth::Fixed(32)) => Self::Plane,
            _ => Self::Workgroup,
        }
    }

    pub fn partials(self, device: &Device, rows: usize) -> usize {
        rows.div_ceil(match self {
            Self::Plane => 32,
            Self::Workgroup => device.workgroup() as usize,
        })
    }
}

#[derive(CubeType, Clone)]
pub(super) struct PartialRow {
    pub index: u32,
    pub leader: bool,
}

#[cube]
impl PartialRow {
    pub fn of(row: u32, members: &Members, #[comptime] lanes: PartialLanes) -> PartialRow {
        let width = match comptime!(lanes) {
            PartialLanes::Plane => 32u32,
            PartialLanes::Workgroup => members.width,
        };
        PartialRow {
            index: row / width,
            leader: members.unit.is_multiple_of(width),
        }
    }
}

#[cube]
pub(super) fn lane_sum(value: u32, members: &Members, #[comptime] lanes: PartialLanes) -> u32 {
    match comptime!(lanes) {
        PartialLanes::Plane => plane_sum(value),
        PartialLanes::Workgroup => {
            let total = reduce::<u32>(value, comptime!(Reduction::Sum), members);
            sync_cube();
            total
        }
    }
}

#[cube]
pub(super) fn lane_sum_wide(value: u64, members: &Members, #[comptime] lanes: PartialLanes) -> u64 {
    let low = lane_sum(u32::cast_from(value) & 0xffff, members, lanes);
    let middle = lane_sum(u32::cast_from(value) >> 16, members, lanes);
    let high = lane_sum(u32::cast_from(value >> 32), members, lanes);
    u64::cast_from(low) + (u64::cast_from(middle) << 16) + (u64::cast_from(high) << 32)
}
