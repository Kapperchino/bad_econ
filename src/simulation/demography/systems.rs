use super::{
    DemographyPolicy, HouseholdRange, LIVING, NO_WORKER, OBSERVATION_SHARDS, PersonLayout as P,
    PersonTotals as T, PopulationModel, Stage, WorkerRemapping,
};
use crate::domain::{
    Field,
    demography::{DeathCause, Occupation},
    enterprise::EnterpriseState,
};
use crate::ledger::TickLayout;
use crate::simulation::{
    economy::configuration::{EconomyConfig, Feature},
    storage::{
        codes::{assigned_row, code_word},
        state::{ActorBalances, Ledger, ReadLedger, ReadLedgerExpand},
        words::*,
    },
    system::Kernel,
};
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
pub(super) struct DemographyInput {
    pub state: Box<[u32]>,
    pub actors: Box<[u32]>,
    pub config: EconomyConfig,
    pub people: Box<[u32]>,
    pub ranges: Box<[u32]>,
    pub policy: DemographyPolicy,
    pub births: Box<[u32]>,
    pub samples: Box<[f32]>,
    pub day: u32,
    #[cube(comptime)]
    pub stage: Stage,
    #[cube(comptime)]
    pub model: PopulationModel,
}

pub(super) struct HouseholdDemography;

#[cube]
impl Kernel for HouseholdDemography {
    type Input = DemographyInput;

    fn execute(mut input: DemographyInput) {
        input.advance();
    }
}

const BACKGROUND: u32 = DeathCause::Background as u32;
const OCCUPATIONAL: u32 = DeathCause::Occupational as u32;
const FAMINE: u32 = DeathCause::Famine as u32;
const FAMINE_LOW: usize = T::FAMINE_EXPOSURE + TickLayout::LOW;
const FAMINE_HIGH: usize = T::FAMINE_EXPOSURE + TickLayout::HIGH;
const COLD_LOW: usize = T::COLD_EXPOSURE + TickLayout::LOW;
const COLD_HIGH: usize = T::COLD_EXPOSURE + TickLayout::HIGH;
const HEADER: usize = P::vector(P::IDENTITY);
const STATUS: usize = P::vector(P::CAUSE);

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationInput {
    pub state: Box<[u32]>,
    pub config: EconomyConfig,
    pub people: Box<[u32]>,
    pub policy: DemographyPolicy,
    pub output: Box<[Atomic<u32>]>,
    pub count: u32,
}

pub(super) struct PopulationCounting;

#[cube]
impl Kernel for PopulationCounting {
    type Input = PopulationInput;

    fn execute(mut input: PopulationInput) {
        let ledger = Ledger::new(&mut input.state, &input.config);
        let config = ledger.config;
        let index = ABSOLUTE_POS;
        if index < input.count as usize {
            let base = index * P::WORDS;
            let shard = index % OBSERVATION_SHARDS * T::WORDS;
            let cause = input.people[base + P::CAUSE];
            if cause == LIVING {
                input.output[shard + T::LIVING].fetch_add(1);
                let age = input.people[base + P::AGE];
                let household = input.people[base + P::HOUSEHOLD];
                let selected = ledger.number(Field::Worker, household) == index as u32;
                let firm = ledger.number(Field::InvestmentFirm, household);
                let owner = firm > 0
                    && ledger
                        .code::<EnterpriseState>(assigned_row(firm))
                        .before(EnterpriseState::Closed);
                let farmer = ledger.number(Field::LandPlots, household) > 0;
                let dependent = age < input.policy.parameters.minimum_age
                    || age >= input.policy.parameters.retirement_age;
                let participant = selected || comptime!(config.cohorts == Feature::Enabled);
                let mut category = select(
                    participant,
                    code_word::<Occupation>(Occupation::Unemployed),
                    code_word::<Occupation>(Occupation::OtherAdult),
                );
                category = select(
                    input.people[base + P::EMPLOYER] > 0,
                    code_word::<Occupation>(Occupation::WageWorker),
                    category,
                );
                category = select(
                    participant && farmer,
                    code_word::<Occupation>(Occupation::Farmer),
                    category,
                );
                category = select(
                    selected && owner,
                    code_word::<Occupation>(Occupation::Owner),
                    category,
                );
                category = select(
                    dependent,
                    code_word::<Occupation>(Occupation::Dependent),
                    category,
                );
                input.output[shard + T::OCCUPATIONS + category as usize].fetch_add(1);
                input.output[shard + T::DEPENDENTS].fetch_add(u32::cast_from(dependent));
            } else {
                match cause {
                    BACKGROUND => {
                        input.output[shard + comptime!(T::deaths(DeathCause::Background))]
                            .fetch_add(1);
                    }
                    OCCUPATIONAL => {
                        input.output[shard + comptime!(T::deaths(DeathCause::Occupational))]
                            .fetch_add(1);
                    }
                    FAMINE => {
                        input.output[shard + comptime!(T::deaths(DeathCause::Famine))].fetch_add(1);
                    }
                    _ => (),
                }
            }
            let work = input.people[base + P::WORK];
            if work > 0 {
                input.output[shard + T::WORK].fetch_add(work);
            }
            let exposure = input.people[base + P::EXPOSURE];
            let mut famine_carry = 0u32;
            if exposure > 0 {
                let previous = input.output[shard + FAMINE_LOW].fetch_add(exposure);
                famine_carry = u32::cast_from(exposure > u32::MAX - previous);
            }
            if famine_carry > 0 {
                input.output[shard + FAMINE_HIGH].fetch_add(famine_carry);
            }
            let cold_exposure = input.people[base + P::SEX_AND_COLD_EXPOSURE] >> 1;
            let mut cold_carry = 0u32;
            if cold_exposure > 0 {
                let prior_cold = input.output[shard + COLD_LOW].fetch_add(cold_exposure);
                cold_carry = u32::cast_from(cold_exposure > u32::MAX - prior_cold);
            }
            if cold_carry > 0 {
                input.output[shard + COLD_HIGH].fetch_add(cold_carry);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationTotalsInput {
    pub sums: Box<[u64]>,
    pub output: Box<[u32]>,
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct WorkerRemappingInput {
    pub state: Box<[u32]>,
    pub previous_people: Box<[Vector<u32, Const<4>>]>,
    pub people: Box<[Vector<u32, Const<4>>]>,
    pub previous_ranges: Box<[Vector<u32, Const<2>>]>,
    pub ranges: Box<[Vector<u32, Const<2>>]>,
    pub stride: u32,
    pub minimum_age: u32,
    pub retirement_age: u32,
    #[cube(comptime)]
    pub remapping: WorkerRemapping,
}

pub(super) struct WorkerRemappingSystem;

#[cube]
impl Kernel for WorkerRemappingSystem {
    type Input = WorkerRemappingInput;

    fn execute(mut input: WorkerRemappingInput) {
        let household = ABSOLUTE_POS;
        if household < input.ranges.len() {
            let current = input.ranges[household];
            let start = current.extract(0usize);
            let count = current.extract(1usize);
            let mut old_start = 0u32;
            let mut old_count = 0u32;
            if household < input.previous_ranges.len() {
                let old = input.previous_ranges[household];
                old_start = old.extract(0usize);
                old_count = old.extract(1usize);
            }
            if count > 0 || old_count > 0 {
                let mut balances = ActorBalances::new(&mut input.state, input.stride);
                let selected = balances.number(Field::Worker, household as u32);
                let mut worker = selected;
                if old_count > 0 && selected >= old_start && selected - old_start < old_count {
                    match comptime!(input.remapping) {
                        WorkerRemapping::Births => worker = start + selected - old_start,
                        WorkerRemapping::Formations => {
                            worker = u32::new(comptime!(i64::from(NO_WORKER)));
                            let identity =
                                input.previous_people[selected as usize * P::VECTORS + HEADER];
                            for offset in 0..count {
                                let person =
                                    input.people[(start + offset) as usize * P::VECTORS + HEADER];
                                if person.extract(comptime!(P::lane(P::IDENTITY)))
                                    == identity.extract(comptime!(P::lane(P::IDENTITY)))
                                    && person.extract(comptime!(P::lane(P::IDENTITY) + 1))
                                        == identity.extract(comptime!(P::lane(P::IDENTITY) + 1))
                                {
                                    worker = start + offset;
                                }
                            }
                        }
                    }
                }
                if old_count == 0 {
                    worker = u32::new(comptime!(i64::from(NO_WORKER)));
                }
                if worker == NO_WORKER && selected != NO_WORKER {
                    for offset in 0..count {
                        let header = input.people[(start + offset) as usize * P::VECTORS + HEADER];
                        let status = input.people[(start + offset) as usize * P::VECTORS + STATUS];
                        let age = header.extract(comptime!(P::lane(P::AGE)));
                        let eligible = age >= input.minimum_age
                            && age < input.retirement_age
                            && status.extract(comptime!(P::lane(P::CAUSE))) == LIVING;
                        if eligible && worker == NO_WORKER {
                            worker = start + offset;
                        }
                    }
                }
                balances.set_number(Field::Worker, household as u32, worker);
            }
        }
    }
}

pub(super) struct PopulationTotals;

#[cube]
impl Kernel for PopulationTotals {
    type Input = PopulationTotalsInput;

    fn execute(mut input: PopulationTotalsInput) {
        let metric = ABSOLUTE_POS;
        if metric < T::WORDS && metric != FAMINE_HIGH && metric != COLD_HIGH {
            input.output[metric] = input.sums[metric] as u32;
            if metric == FAMINE_LOW {
                input.output[FAMINE_HIGH] =
                    ((input.sums[FAMINE_LOW] >> 32) + input.sums[FAMINE_HIGH]) as u32;
            }
            if metric == COLD_LOW {
                input.output[COLD_HIGH] =
                    ((input.sums[COLD_LOW] >> 32) + input.sums[COLD_HIGH]) as u32;
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BirthCountInput {
    pub births: Box<[u32]>,
    pub scratch: Box<[u32]>,
}

pub(super) struct BirthCounting;

#[cube]
impl Kernel for BirthCounting {
    type Input = BirthCountInput;

    fn execute(mut input: BirthCountInput) {
        let actor = ABSOLUTE_POS;
        let mut present = 0u32;
        if actor < input.births.len() {
            present = u32::cast_from(input.births[actor] > 0);
        }
        let prefix = crate::simulation::parallel::prefix_sum::<u32>(present);
        if actor < input.births.len() {
            input.scratch[actor] = prefix.inclusive;
        }
        if UNIT_POS == 0 {
            input.scratch[input.births.len() + CUBE_POS] = prefix.total;
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BirthRangeInput {
    pub old: Box<[u32]>,
    pub births: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub ranges: Box<[u32]>,
}

pub(super) struct BirthRanges;

#[cube]
impl Kernel for BirthRanges {
    type Input = BirthRangeInput;

    fn execute(mut input: BirthRangeInput) {
        let actor = ABSOLUTE_POS;
        if actor < input.births.len() {
            let birth = u32::cast_from(input.births[actor] > 0);
            let mut offset = input.scratch[actor] - birth;
            if CUBE_POS > 0 {
                offset += input.scratch[input.births.len() + CUBE_POS - 1];
            }
            input.ranges[actor * HouseholdRange::WORDS + HouseholdRange::START] =
                input.old[actor * HouseholdRange::WORDS + HouseholdRange::START] + offset;
            input.ranges[actor * HouseholdRange::WORDS + HouseholdRange::COUNT] =
                input.old[actor * HouseholdRange::WORDS + HouseholdRange::COUNT] + birth;
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct FirmExtensionInput {
    pub previous: Box<[Vector<u32, Const<2>>]>,
    pub ranges: Box<[Vector<u32, Const<2>>]>,
    pub births: Box<[u32]>,
    pub people: u32,
}

pub(super) struct FirmRegistryExtension;

#[cube]
impl Kernel for FirmRegistryExtension {
    type Input = FirmExtensionInput;

    fn execute(mut input: FirmExtensionInput) {
        let actor = ABSOLUTE_POS;
        if actor < input.ranges.len() {
            let mut range = Vector::<u32, Const<2>>::new(0);
            range.insert(0usize, input.people);
            if actor < input.previous.len() {
                range = input.previous[actor];
            }
            input.ranges[actor] = range;
            input.births[actor] = 0;
        }
    }
}

#[derive(CubeType)]
struct PopulationCopies<'a> {
    active: &'a mut [Vector<u32, Const<4>>],
    audited: &'a mut [Vector<u32, Const<4>>],
}

#[cube]
impl<'a> PopulationCopies<'a> {
    fn new(
        active: &'a mut [Vector<u32, Const<4>>],
        audited: &'a mut [Vector<u32, Const<4>>],
    ) -> Self {
        PopulationCopies::<'a> { active, audited }
    }

    fn write(&mut self, offset: usize, words: Vector<u32, Const<4>>) {
        self.active[offset] = words;
        self.audited[offset] = words;
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationGrowthInput {
    pub source: Box<[Vector<u32, Const<4>>]>,
    pub target: Box<[Vector<u32, Const<4>>]>,
    pub audited: Box<[Vector<u32, Const<4>>]>,
    pub old_ranges: Box<[u32]>,
    pub new_ranges: Box<[u32]>,
    pub people: u32,
}

pub(super) struct PopulationGrowth;

#[cube]
impl Kernel for PopulationGrowth {
    type Input = PopulationGrowthInput;

    fn execute(mut input: PopulationGrowthInput) {
        let index = ABSOLUTE_POS;
        if index < input.people as usize * P::VECTORS {
            let person = index / P::VECTORS;
            let household = input.source[person * P::VECTORS + HEADER]
                .extract(comptime!(P::lane(P::HOUSEHOLD))) as usize;
            let offset = input.new_ranges
                [household * HouseholdRange::WORDS + HouseholdRange::START]
                - input.old_ranges[household * HouseholdRange::WORDS + HouseholdRange::START];
            let destination = index + offset as usize * P::VECTORS;
            let value = input.source[index];
            let mut copies = PopulationCopies::new(&mut input.target, &mut input.audited);
            copies.write(destination, value);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct NewbornInput {
    pub target: Box<[Vector<u32, Const<4>>]>,
    pub audited: Box<[Vector<u32, Const<4>>]>,
    pub old_ranges: Box<[u32]>,
    pub new_ranges: Box<[u32]>,
    pub births: Box<[u32]>,
    pub next_low: u32,
    pub next_high: u32,
}

pub(super) struct NewbornInitialization;

#[cube]
impl Kernel for NewbornInitialization {
    type Input = NewbornInput;

    fn execute(mut input: NewbornInput) {
        let household = ABSOLUTE_POS;
        if household < input.births.len() && input.births[household] > 0 {
            let start = input.old_ranges[household * HouseholdRange::WORDS + HouseholdRange::START];
            let count = input.old_ranges[household * HouseholdRange::WORDS + HouseholdRange::COUNT];
            let destination =
                input.new_ranges[household * HouseholdRange::WORDS + HouseholdRange::START];
            let base = (destination + count) as usize * P::VECTORS;
            let identity = plus(
                ticks(input.next_low, input.next_high),
                ticks(destination - start, 0),
            )
            .value;
            let mut header = Vector::<u32, Const<4>>::new(0);
            header.insert(
                comptime!(P::lane(P::IDENTITY)),
                identity.extract(TickLayout::LOW),
            );
            header.insert(
                comptime!(P::lane(P::IDENTITY) + 1),
                identity.extract(TickLayout::HIGH),
            );
            header.insert(comptime!(P::lane(P::HOUSEHOLD)), household as u32);
            let mut status = Vector::<u32, Const<4>>::new(0);
            status.insert(
                comptime!(P::lane(P::SEX_AND_COLD_EXPOSURE)),
                input.births[household] - 1,
            );
            let mut copies = PopulationCopies::new(&mut input.target, &mut input.audited);
            copies.write(base + HEADER, header);
            copies.write(base + STATUS, status);
            copies.write(base + comptime!(P::vector(P::WORK)), Vector::new(0));
        }
    }
}
