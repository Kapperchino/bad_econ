use super::{
    DemographyParameters, DemographyPolicy, HouseholdRange, LIVING, NO_WORKER, PersonLayout as P,
    PersonTotals as T, PopulationModel, Stage, WorkerRemapping,
    kernels::{HouseholdTiles, advance},
    tiles::*,
};
use crate::domain::{
    Field,
    demography::{DeathCause, Occupation},
    enterprise::EnterpriseState,
};
use crate::ledger::TickLayout;
use crate::simulation::{
    economy::configuration::{EconomyConfig, EconomySettings, Feature},
    parallel::prefix_sum,
    storage::{
        codes::{assigned_row, code_word},
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        state::{ReadLedger, ReadLedgerExpand},
        tiles::{CellMut, Row, RowMut, Words},
        words::*,
    },
    system::{Kernel, Members, Partitioning},
};
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

#[derive(CubeType, CubeLaunch)]
pub(super) struct DemographyInput {
    pub state: Box<[u32]>,
    pub actors: TileTensor<'static>,
    pub actor_stride: u32,
    pub config: EconomySettings,
    pub people: TileTensor<'static>,
    pub ranges: TileTensor<'static>,
    pub policy: DemographyPolicy,
    pub births: TileTensor<'static>,
    pub samples: TileTensor<'static>,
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

    fn execute(mut input: DemographyInput, space: &Partitioning) {
        let actors = input.config.actors;
        let config = EconomyConfig::of(input.config);
        let ranges = input.ranges.tile(space);
        let tiles = HouseholdTiles {
            state: Words::buffer(&input.state),
            actors: ActorKinds::of(&input.actors.tile(space), input.actor_stride),
            people: People::of(&input.people.tile_mut(space)),
            policy: PolicyTables::of(&input.policy, space),
            births: Births::of(&input.births.tile_mut(space)),
            samples: Samples::of(&input.samples.tile(space)),
        };
        for group in space {
            for unit in &group {
                let household = unit.origin(HOUSEHOLD) as u32;
                if household < actors {
                    let range = Row::of(&ranges.at(&unit), RANGE_WORD);
                    advance(
                        &config,
                        &tiles,
                        input.day,
                        household,
                        range.number(HouseholdRange::START),
                        range.number(HouseholdRange::COUNT),
                        comptime!(input.stage),
                        comptime!(input.model),
                    );
                }
            }
        }
    }
}

const BACKGROUND: u32 = DeathCause::Background as u32;
const OCCUPATIONAL: u32 = DeathCause::Occupational as u32;
const FAMINE: u32 = DeathCause::Famine as u32;
const FAMINE_LOW: usize = T::FAMINE_EXPOSURE + TickLayout::LOW;
const FAMINE_HIGH: usize = T::FAMINE_EXPOSURE + TickLayout::HIGH;
const COLD_LOW: usize = T::COLD_EXPOSURE + TickLayout::LOW;
const COLD_HIGH: usize = T::COLD_EXPOSURE + TickLayout::HIGH;

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationInput {
    pub state: TileTensor<'static>,
    pub people: TileTensor<'static>,
    pub partials: Box<[u32]>,
    pub config: EconomySettings,
    pub parameters: DemographyParameters,
    pub count: u32,
    #[cube(comptime)]
    pub lanes: PartialLanes,
}

pub(super) struct PopulationCounting;

#[cube]
fn occupation(
    person: &Row,
    state: &StateTiles,
    parameters: &DemographyParameters,
    #[comptime] cohorts: Feature,
    index: u32,
) -> u32 {
    let age = person.number(P::AGE);
    let household = person.number(P::HOUSEHOLD);
    let selected = state.number(Field::Worker, household) == index;
    let firm = state.number(Field::InvestmentFirm, household);
    let owner = firm > 0
        && state
            .code::<EnterpriseState>(assigned_row(firm))
            .before(EnterpriseState::Closed);
    let farmer = state.number(Field::LandPlots, household) > 0;
    let participant = selected || comptime!(cohorts == Feature::Enabled);
    let mut category = select(
        participant,
        code_word::<Occupation>(Occupation::Unemployed),
        code_word::<Occupation>(Occupation::OtherAdult),
    );
    category = select(
        person.number(P::EMPLOYER) > 0,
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
    select(
        parameters.is_dependent(age),
        code_word::<Occupation>(Occupation::Dependent),
        category,
    )
}

#[cube]
fn person_counts(
    person: &Row,
    state: &StateTiles,
    parameters: &DemographyParameters,
    #[comptime] cohorts: Feature,
    index: u32,
    count: u32,
) -> Array<u32> {
    let mut counts = Array::<u32>::new(T::WORDS);
    #[unroll]
    for metric in 0..T::WORDS {
        counts[metric] = 0;
    }
    let counted = index < count;
    let cause = person.number(P::CAUSE);
    let living = counted && cause == LIVING;
    let category = occupation(person, state, parameters, cohorts, index);
    let exposure = select(counted, person.number(P::EXPOSURE), 0);
    let cold = select(counted, person.number(P::SEX_AND_COLD_EXPOSURE) >> 1, 0);
    counts[T::LIVING] = u32::cast_from(living);
    counts[T::DEPENDENTS] =
        u32::cast_from(living && parameters.is_dependent(person.number(P::AGE)));
    counts[T::OCCUPATIONS + category as usize] = u32::cast_from(living);
    counts[comptime!(T::deaths(DeathCause::Background))] =
        u32::cast_from(counted && cause == BACKGROUND);
    counts[comptime!(T::deaths(DeathCause::Occupational))] =
        u32::cast_from(counted && cause == OCCUPATIONAL);
    counts[comptime!(T::deaths(DeathCause::Famine))] = u32::cast_from(counted && cause == FAMINE);
    counts[T::WORK] = select(counted, person.number(P::WORK), 0);
    counts[FAMINE_LOW] = exposure & 0xffff;
    counts[FAMINE_HIGH] = exposure >> 16;
    counts[COLD_LOW] = cold & 0xffff;
    counts[COLD_HIGH] = cold >> 16;
    counts
}

#[cube]
fn widen_halves(sums: &mut Array<u32>, #[comptime] low: usize, #[comptime] high: usize) {
    let total = u64::cast_from(sums[low]) + (u64::cast_from(sums[high]) << 16);
    sums[low] = u32::cast_from(total);
    sums[high] = u32::cast_from(total >> 32);
}

#[cube]
impl Kernel for PopulationCounting {
    type Input = PopulationInput;

    fn execute(input: PopulationInput, space: &Partitioning) {
        let people = input.people.tile(space);
        let state = StateTiles::of(&input.state.tile(space), input.config.state_stride);
        let mut partials = Words::buffer(&input.partials);
        for group in space {
            for unit in &group {
                let index = unit.origin(PERSON) as u32;
                let members = Members::of(space, &unit);
                let counts = person_counts(
                    &Row::of(&people.at(&unit), PERSON_WORD),
                    &state,
                    &input.parameters,
                    comptime!(input.config.cohorts),
                    index,
                    input.count,
                );
                let mut sums = Array::<u32>::new(T::WORDS);
                for metric in 0..T::WORDS {
                    sums[metric] = lane_sum(counts[metric], &members, input.lanes);
                }
                widen_halves(&mut sums, FAMINE_LOW, FAMINE_HIGH);
                widen_halves(&mut sums, COLD_LOW, COLD_HIGH);
                let partial = PartialRow::of(index, &members, input.lanes);
                if partial.leader && index < input.count {
                    #[unroll]
                    for metric in 0..T::WORDS {
                        partials.set(
                            partial.index * comptime!(T::WORDS as u32) + metric as u32,
                            sums[metric],
                        );
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationTotalsInput {
    pub sums: Box<[u32]>,
    pub output: TileTensor<'static>,
}

pub(super) struct PopulationTotals;

#[cube]
impl Kernel for PopulationTotals {
    type Input = PopulationTotalsInput;

    fn execute(mut input: PopulationTotalsInput, space: &Partitioning) {
        let sums = Words::buffer(&input.sums);
        let output = input.output.tile_mut(space);
        for group in space {
            for unit in &group {
                let metric = unit.origin(METRIC) as u32;
                if metric < comptime!(T::WORDS as u32) {
                    let high = metric == comptime!(FAMINE_HIGH as u32)
                        || metric == comptime!(COLD_HIGH as u32);
                    let carry = (metric - u32::cast_from(high)) * comptime!(TICK_WORDS as u32)
                        + comptime!(HIGH_WORD as u32);
                    CellMut::of(output.at(&unit)).set(
                        sums.get(
                            metric * comptime!(TICK_WORDS as u32) + comptime!(LOW_WORD as u32),
                        ) + select(high, sums.get(carry), 0),
                    );
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct WorkerRemappingInput {
    pub state: TileTensor<'static>,
    pub previous_people: TileTensor<'static>,
    pub people: TileTensor<'static>,
    pub previous_ranges: TileTensor<'static>,
    pub ranges: TileTensor<'static>,
    pub stride: u32,
    pub count: u32,
    pub minimum_age: u32,
    pub retirement_age: u32,
    #[cube(comptime)]
    pub remapping: WorkerRemapping,
}

pub(super) struct WorkerRemappingSystem;

#[derive(CubeType, Clone, Copy)]
struct MemberSpan {
    start: u32,
    count: u32,
}

#[cube]
impl MemberSpan {
    fn of(range: &Row) -> MemberSpan {
        MemberSpan {
            start: range.number(HouseholdRange::START),
            count: range.number(HouseholdRange::COUNT),
        }
    }

    fn holds(&self, person: u32) -> bool {
        self.count > 0 && person >= self.start && person - self.start < self.count
    }

    fn find(&self, people: &People, identity: Ticks) -> u32 {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        for offset in 0..self.count {
            let person = self.start + offset;
            worker = select(equal(people.identity(person), identity), person, worker);
        }
        worker
    }

    fn first_eligible(&self, people: &People, minimum_age: u32, retirement_age: u32) -> u32 {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        for offset in 0..self.count {
            let person = people.at(self.start + offset);
            let age = person.number(P::AGE);
            let eligible =
                age >= minimum_age && age < retirement_age && person.number(P::CAUSE) == LIVING;
            worker = select(eligible && worker == NO_WORKER, self.start + offset, worker);
        }
        worker
    }
}

#[derive(CubeType)]
struct WorkerPeople {
    current: People,
    previous: People,
    minimum_age: u32,
    retirement_age: u32,
}

#[cube]
fn retained_worker(
    selected: u32,
    current: &MemberSpan,
    previous: &MemberSpan,
    people: &WorkerPeople,
    #[comptime] remapping: WorkerRemapping,
) -> u32 {
    let remapped = match comptime!(remapping) {
        WorkerRemapping::Births => current.start + selected - previous.start,
        WorkerRemapping::Formations => {
            current.find(&people.current, people.previous.identity(selected))
        }
    };
    let worker = select(previous.holds(selected), remapped, selected);
    select(previous.count == 0, NO_WORKER, worker)
}

#[cube]
fn remapped_worker(
    selected: u32,
    current: &MemberSpan,
    previous: &MemberSpan,
    people: &WorkerPeople,
    #[comptime] remapping: WorkerRemapping,
) -> u32 {
    let worker = retained_worker(selected, current, previous, people, remapping);
    select(
        worker == NO_WORKER && selected != NO_WORKER,
        current.first_eligible(&people.current, people.minimum_age, people.retirement_age),
        worker,
    )
}

#[cube]
impl Kernel for WorkerRemappingSystem {
    type Input = WorkerRemappingInput;

    fn execute(mut input: WorkerRemappingInput, space: &Partitioning) {
        let ranges = input.ranges.tile(space);
        let previous_ranges = input.previous_ranges.tile(space);
        let people = WorkerPeople {
            current: People::of(&input.people.tile(space)),
            previous: People::of(&input.previous_people.tile(space)),
            minimum_age: input.minimum_age,
            retirement_age: input.retirement_age,
        };
        let mut state = StateTiles::of(&input.state.tile_mut(space), input.stride);
        for group in space {
            for unit in &group {
                let household = unit.origin(HOUSEHOLD) as u32;
                let current = MemberSpan::of(&Row::of(&ranges.at(&unit), RANGE_WORD));
                let previous = MemberSpan::of(&Row::of(&previous_ranges.at(&unit), RANGE_WORD));
                if household < input.count && (current.count > 0 || previous.count > 0) {
                    let selected = state.number(Field::Worker, household);
                    let worker =
                        remapped_worker(selected, &current, &previous, &people, input.remapping);
                    state.set_number(Field::Worker, household, worker);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BirthCountInput {
    pub births: TileTensor<'static>,
    pub scratch: Box<[u32]>,
    pub count: u32,
}

pub(super) struct BirthCounting;

#[cube]
impl Kernel for BirthCounting {
    type Input = BirthCountInput;

    fn execute(input: BirthCountInput, space: &Partitioning) {
        let births = Words::of(&input.births.tile(space), HOUSEHOLD);
        let mut scratch = Words::buffer(&input.scratch);
        for group in space {
            for unit in &group {
                let actor = unit.origin(HOUSEHOLD) as u32;
                let members = Members::of(space, &unit);
                let prefix = prefix_sum::<u32>(u32::cast_from(births.get(actor) > 0), &members);
                if actor < input.count {
                    scratch.set(actor, prefix.inclusive);
                }
                if members.unit == 0 {
                    scratch.set(input.count + group.coord(HOUSEHOLD) as u32, prefix.total);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BirthRangeInput {
    pub old: TileTensor<'static>,
    pub births: TileTensor<'static>,
    pub scratch: Box<[u32]>,
    pub ranges: TileTensor<'static>,
    pub count: u32,
}

pub(super) struct BirthRanges;

#[cube]
impl Kernel for BirthRanges {
    type Input = BirthRangeInput;

    fn execute(mut input: BirthRangeInput, space: &Partitioning) {
        let old = input.old.tile(space);
        let births = Words::of(&input.births.tile(space), HOUSEHOLD);
        let scratch = Words::buffer(&input.scratch);
        let ranges = input.ranges.tile_mut(space);
        for group in space {
            for unit in &group {
                let actor = unit.origin(HOUSEHOLD) as u32;
                if actor < input.count {
                    let block = group.coord(HOUSEHOLD) as u32;
                    let birth = u32::cast_from(births.get(actor) > 0);
                    let preceding = select(block > 0, scratch.get(input.count + block - 1), 0);
                    let offset = scratch.get(actor) - birth + preceding;
                    let previous = MemberSpan::of(&Row::of(&old.at(&unit), RANGE_WORD));
                    let mut range = RowMut::of(ranges.at(&unit));
                    range.set_number(HouseholdRange::START, previous.start + offset);
                    range.set_number(HouseholdRange::COUNT, previous.count + birth);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct FirmExtensionInput {
    pub previous: TileTensor<'static>,
    pub ranges: TileTensor<'static>,
    pub births: TileTensor<'static>,
    pub people: u32,
    pub previous_count: u32,
    pub count: u32,
}

pub(super) struct FirmRegistryExtension;

#[cube]
impl Kernel for FirmRegistryExtension {
    type Input = FirmExtensionInput;

    fn execute(mut input: FirmExtensionInput, space: &Partitioning) {
        let previous = input.previous.tile(space);
        let ranges = input.ranges.tile_mut(space);
        let births = input.births.tile_mut(space);
        for group in space {
            for unit in &group {
                let actor = unit.origin(HOUSEHOLD) as u32;
                if actor < input.count {
                    let prior = MemberSpan::of(&Row::of(&previous.at(&unit), RANGE_WORD));
                    let mut range = RowMut::of(ranges.at(&unit));
                    range.set_number(
                        HouseholdRange::START,
                        select(actor < input.previous_count, prior.start, input.people),
                    );
                    range.set_number(HouseholdRange::COUNT, prior.count);
                    CellMut::of(births.at(&unit)).set(0);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationGrowthInput {
    pub source: TileTensor<'static>,
    pub target: Box<[u32]>,
    pub audited: Box<[u32]>,
    pub old_ranges: TileTensor<'static>,
    pub new_ranges: TileTensor<'static>,
    pub words: u32,
}

pub(super) struct PopulationGrowth;

#[cube]
impl Kernel for PopulationGrowth {
    type Input = PopulationGrowthInput;

    fn execute(input: PopulationGrowthInput, space: &Partitioning) {
        let words = input.source.tile(space);
        let source = People::of(&words);
        let old_ranges = RangeTable::of(&input.old_ranges.tile(space));
        let new_ranges = RangeTable::of(&input.new_ranges.tile(space));
        let mut target = Words::buffer(&input.target);
        let mut audited = Words::buffer(&input.audited);
        for group in space {
            for unit in &group {
                let word = unit.origin(PEOPLE) as u32;
                if word < input.words {
                    let person = word / comptime!(P::WORDS as u32);
                    let household = source.at(person).number(P::HOUSEHOLD);
                    let offset = new_ranges.start(household) - old_ranges.start(household);
                    let destination = word + offset * comptime!(P::WORDS as u32);
                    let value = Words::of(&words, PEOPLE).get(word);
                    target.set(destination, value);
                    audited.set(destination, value);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct NewbornInput {
    pub target: TileTensor<'static>,
    pub audited: TileTensor<'static>,
    pub old_ranges: TileTensor<'static>,
    pub new_ranges: TileTensor<'static>,
    pub births: TileTensor<'static>,
    pub next_low: u32,
    pub next_high: u32,
    pub count: u32,
}

pub(super) struct NewbornInitialization;

#[cube]
pub(super) fn newborn(record: &mut PersonRecord, identity: Ticks, household: u32, birth: u32) {
    #[unroll]
    for word in 0..P::WORDS {
        record.set_number(word, 0);
    }
    record.set_number(P::IDENTITY, identity.extract(TickLayout::LOW));
    record.set_number(
        comptime!(P::IDENTITY + 1),
        identity.extract(TickLayout::HIGH),
    );
    record.set_number(P::HOUSEHOLD, household);
    record.set_number(P::SEX_AND_COLD_EXPOSURE, birth - 1);
}

#[cube]
impl Kernel for NewbornInitialization {
    type Input = NewbornInput;

    fn execute(mut input: NewbornInput, space: &Partitioning) {
        let old_ranges = input.old_ranges.tile(space);
        let new_ranges = input.new_ranges.tile(space);
        let births = Births::of(&input.births.tile(space));
        let target = People::of(&input.target.tile_mut(space));
        let audited = People::of(&input.audited.tile_mut(space));
        for group in space {
            for unit in &group {
                let household = unit.origin(HOUSEHOLD) as u32;
                let birth = births.get(household);
                if household < input.count && birth > 0 {
                    let old = MemberSpan::of(&Row::of(&old_ranges.at(&unit), RANGE_WORD));
                    let destination =
                        Row::of(&new_ranges.at(&unit), RANGE_WORD).number(HouseholdRange::START);
                    let identity = plus(
                        ticks(input.next_low, input.next_high),
                        ticks(destination - old.start, 0),
                    )
                    .value;
                    let mut fresh = target.at(destination + old.count);
                    newborn(&mut fresh, identity, household, birth);
                    let mut copy = audited.at(destination + old.count);
                    newborn(&mut copy, identity, household, birth);
                }
            }
        }
    }
}
