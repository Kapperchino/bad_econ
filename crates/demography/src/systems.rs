use super::{
    DemographyParameters, LIVING, NO_WORKER, PersonLayout as P, PersonTotals as T, WorkerRemapping,
    cohorts,
    kernels::{HouseholdDay, HouseholdRegistry},
    tables::*,
};
use bad_econ_compute::{
    parallel::prefix_sum,
    storage::{
        codes::{assigned_row, code_word},
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        tiles::Words,
        words::*,
    },
    system::Members,
};
use bad_econ_core::{
    system,
    system::{Clock, Config, Res, ResMut, RowId},
};
use bad_econ_domain::ledger::TickLayout;
use bad_econ_domain::{
    Field,
    demography::{DeathCause, Occupation},
    enterprise::EnterpriseState,
};
use bad_econ_world::{
    configuration::HouseholdMembers,
    host::{Books, Control},
    state::Ledger,
    tables::{Actor, ActorRow, actor},
};
use cubecl::prelude::*;

#[system(over = Actor)]
#[access(
    reads(
        cash,
        children,
        fatigue,
        food_price,
        gross_income,
        income_forecast,
        infants,
        inventory,
        land_plots,
        move_due,
        older_adults,
        public_pay,
        young_adults
    ),
    writes(
        eligible_workers,
        food_need,
        heating_need,
        heating_served,
        home_time,
        household_budget,
        living_members,
        medical_minutes,
        medical_officers,
        nutrition_need,
        opening_gross_income,
        seniors,
        split_person,
        time,
        worker
    )
)]
pub(super) fn observe_households(
    id: RowId,
    books: Books,
    registry: ResMut<HouseholdRegistry>,
    clock: Clock,
) {
    HouseholdDay::new(&books, &registry.value, clock.day(), id.row)
        .observe(comptime!(registry.value.model));
}

#[system(over = Actor)]
#[access(
    reads(
        cash,
        children,
        fatigue,
        food_price,
        gross_income,
        income_forecast,
        infants,
        inventory,
        land_plots,
        living_members,
        older_adults,
        opening_gross_income,
        public_pay,
        seniors,
        young_adults
    ),
    writes(food_need)
)]
pub(super) fn plan_household_diets(
    id: RowId,
    books: Books,
    registry: ResMut<HouseholdRegistry>,
    clock: Clock,
) {
    HouseholdDay::new(&books, &registry.value, clock.day(), id.row)
        .plan_diet(comptime!(registry.value.model));
}

#[system(over = Actor)]
#[access(
    reads(
        cartage_minutes,
        cash,
        children,
        fatigue,
        food_price,
        gross_income,
        home_minutes,
        hours,
        income_forecast,
        infants,
        inventory,
        land_plots,
        living_members,
        medical_minutes,
        older_adults,
        opening_gross_income,
        public_pay,
        seniors,
        young_adults
    ),
    writes(food_fraction, food_need, nutrition_need)
)]
pub(super) fn assess_food_requirements(
    id: RowId,
    books: Books,
    registry: ResMut<HouseholdRegistry>,
    clock: Clock,
) {
    HouseholdDay::new(&books, &registry.value, clock.day(), id.row)
        .require_food(comptime!(registry.value.model));
}

#[system(over = Actor)]
#[access(
    reads(
        active_method,
        medical_care,
        baking_remainder,
        cartage_minutes,
        cash,
        employed,
        employer,
        equipment_condition,
        food_need,
        food_price,
        Actor::goods_transit,
        heating_served,
        home_minutes,
        hours,
        housing_status,
        income_forecast,
        inventory,
        land_plots,
        landlord,
        marked_workers,
        nutrition_need,
        price,
        rent_arrears,
        safety_provision,
        shortage,
        worker,
        Actor::medical_minutes,
        Actor::research_minutes
    ),
    writes(cohort_delegate, living_members, medical_officers, split_person)
)]
pub(super) fn age_people(
    id: RowId,
    books: Books,
    mut control: Control,
    registry: ResMut<HouseholdRegistry>,
    samples: Res<Samples>,
    clock: Clock,
) {
    HouseholdDay::new(&books, &registry.value, clock.day(), id.row).age_people(
        &mut control.words,
        &books.actors,
        samples.get(),
    );
}

#[system(over = Actor)]
#[access(
    reads(
        active_method,
        medical_care,
        baking_remainder,
        cartage_minutes,
        cash,
        employed,
        employer,
        equipment_condition,
        fatigue,
        food_need,
        food_price,
        Actor::goods_transit,
        heating_served,
        home_minutes,
        hours,
        housing_status,
        income_forecast,
        inventory,
        land_plots,
        landlord,
        marked_workers,
        nutrition_need,
        price,
        rent_arrears,
        safety_provision,
        shortage,
        Actor::medical_minutes,
        Actor::medical_officers
    ),
    writes(
        background_deaths,
        children,
        cohort_births,
        cohort_cold_exposure,
        cohort_delegate,
        cohort_famine_exposure,
        cold_deaths,
        famine_deaths,
        female_children,
        female_infants,
        female_older_adults,
        female_seniors,
        female_young_adults,
        infants,
        living_members,
        occupational_deaths,
        older_adults,
        recovering_mothers,
        seniors,
        violent_deaths,
        young_adults
    )
)]
pub(super) fn age_cohorts(
    id: RowId,
    books: Books,
    mut control: Control,
    registry: ResMut<HouseholdRegistry>,
    samples: Res<Samples>,
) {
    cohorts::advance(
        &mut Ledger::new(&books.words, &books.config),
        &books.actors,
        &registry.value.policy,
        samples.get(),
        &mut control.words,
        id.row,
    );
}

const BACKGROUND: u32 = DeathCause::Background as u32;
const OCCUPATIONAL: u32 = DeathCause::Occupational as u32;
const FAMINE: u32 = DeathCause::Famine as u32;
const COLD: u32 = DeathCause::Cold as u32;
const FAMINE_LOW: usize = T::FAMINE_EXPOSURE + TickLayout::LOW;
const FAMINE_HIGH: usize = T::FAMINE_EXPOSURE + TickLayout::HIGH;
const COLD_LOW: usize = T::COLD_EXPOSURE + TickLayout::LOW;
const COLD_HIGH: usize = T::COLD_EXPOSURE + TickLayout::HIGH;

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationInput {
    pub people: People,
    pub partials: Words,
    pub parameters: DemographyParameters,
    pub count: u32,
    #[cube(comptime)]
    pub lanes: PartialLanes,
}

#[cube]
fn occupation(
    person: &PersonRecord,
    ledger: &Ledger<'_>,
    parameters: &DemographyParameters,
    #[comptime] household_members: HouseholdMembers,
    index: u32,
) -> u32 {
    let age = person.number(P::AGE);
    let household = person.number(P::HOUSEHOLD);
    let selected = ledger.number(Field::Worker, household) == index;
    let firm = ledger.number(Field::InvestmentFirm, household);
    let owner = firm > 0
        && ledger
            .code::<EnterpriseState>(assigned_row(firm))
            .before(EnterpriseState::Closed);
    let farmer = ledger.number(Field::LandPlots, household) > 0;
    let participant = selected || comptime!(household_members == HouseholdMembers::Multiple);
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
    category = select(
        selected && ledger.number(Field::MedicalOfficers, household) > 0,
        code_word::<Occupation>(Occupation::MedicalOfficer),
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
    person: &PersonRecord,
    ledger: &Ledger<'_>,
    parameters: &DemographyParameters,
    #[comptime] household_members: HouseholdMembers,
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
    let category = occupation(person, ledger, parameters, household_members, index);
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
    counts[comptime!(T::deaths(DeathCause::Cold))] = u32::cast_from(counted && cause == COLD);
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

#[system(threads)]
#[access(reads(
    Actor::enterprise_status,
    Actor::investment_firm,
    Actor::land_plots,
    Actor::medical_officers,
    Actor::worker
))]
pub(super) fn count_people(books: Books, mut input: Config<PopulationInput>, members: Members) {
    let index = members.item;
    let counts = person_counts(
        &input.value.people.at(index),
        &Ledger::new(&books.words, &books.config),
        &input.value.parameters,
        comptime!(books.config.household_members),
        index,
        input.value.count,
    );
    let mut sums = Array::<u32>::new(T::WORDS);
    for metric in 0..T::WORDS {
        sums[metric] = lane_sum(counts[metric], &members, input.value.lanes);
    }
    widen_halves(&mut sums, FAMINE_LOW, FAMINE_HIGH);
    widen_halves(&mut sums, COLD_LOW, COLD_HIGH);
    let partial = PartialRow::of(index, &members, input.value.lanes);
    if partial.leader && index < input.value.count {
        #[unroll]
        for metric in 0..T::WORDS {
            input.value.partials.set(
                partial.index * comptime!(T::WORDS as u32) + metric as u32,
                sums[metric],
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationTotalsInput {
    pub sums: Words,
    pub output: Words,
}

#[system(threads)]
pub(super) fn fold_population_totals(mut input: Config<PopulationTotalsInput>, members: Members) {
    let metric = members.item;
    if metric < comptime!(T::WORDS as u32) {
        let high = metric == comptime!(FAMINE_HIGH as u32) || metric == comptime!(COLD_HIGH as u32);
        let carry = (metric - u32::cast_from(high)) * comptime!(TICK_WORDS as u32)
            + comptime!(HIGH_WORD as u32);
        let sums = input.value.sums.clone();
        input.value.output.set(
            metric,
            sums.get(metric * comptime!(TICK_WORDS as u32) + comptime!(LOW_WORD as u32))
                + select(high, sums.get(carry), 0),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct WorkerRegistry {
    pub people: People,
    pub ranges: RangeTable,
    pub previous_people: People,
    pub previous_ranges: RangeTable,
    pub parameters: DemographyParameters,
    #[cube(comptime)]
    pub remapping: WorkerRemapping,
}

#[cube]
impl WorkerRegistry {
    fn retained(&self, selected: u32, current: &MemberSpan, previous: &MemberSpan) -> u32 {
        let remapped = match comptime!(self.remapping) {
            WorkerRemapping::Births => current.start + selected - previous.start,
            WorkerRemapping::Formations => {
                current.find(&self.people, self.previous_people.identity(selected))
            }
        };
        let worker = select(previous.holds(selected), remapped, selected);
        select(previous.count == 0, NO_WORKER, worker)
    }

    fn remapped(&self, selected: u32, current: &MemberSpan, previous: &MemberSpan) -> u32 {
        let worker = self.retained(selected, current, previous);
        select(
            worker == NO_WORKER && selected != NO_WORKER,
            current.first_eligible(&self.people, &self.parameters),
            worker,
        )
    }
}

#[system(over = Actor)]
#[access(writes(worker))]
pub(super) fn remap_workers(id: RowId, mut row: ActorRow, registry: Config<WorkerRegistry>) {
    let current = registry.value.ranges.span(id.row);
    let previous = registry.value.previous_ranges.span(id.row);
    if current.count > 0 || previous.count > 0 {
        let selected = row.worker().extract(LOW_WORD);
        let worker = registry.value.remapped(selected, &current, &previous);
        row.set_worker(ticks(worker, 0));
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BirthCountInput {
    pub births: Words,
    pub scratch: Words,
    pub count: u32,
}

#[system(threads)]
pub(super) fn count_births(mut input: Config<BirthCountInput>, members: Members) {
    let household = members.item;
    let birth = u32::cast_from(input.value.births.get(household) > 0);
    let prefix = prefix_sum::<u32>(birth, &members);
    if household < input.value.count {
        input.value.scratch.set(household, prefix.inclusive);
    }
    if members.unit == 0 {
        input
            .value
            .scratch
            .set(input.value.count + members.group, prefix.total);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BirthRangeInput {
    pub old: RangeTable,
    pub births: Words,
    pub scratch: Words,
    pub ranges: RangeTable,
    pub count: u32,
}

#[system(threads)]
pub(super) fn extend_member_ranges(mut input: Config<BirthRangeInput>, members: Members) {
    let household = members.item;
    if household < input.value.count {
        let block = members.group;
        let birth = u32::cast_from(input.value.births.get(household) > 0);
        let preceding = select(
            block > 0,
            input.value.scratch.get(input.value.count + block - 1),
            0,
        );
        let offset = input.value.scratch.get(household) - birth + preceding;
        let previous = input.value.old.span(household);
        input.value.ranges.set(
            household,
            MemberSpan {
                start: previous.start + offset,
                count: previous.count + birth,
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct FirmExtensionInput {
    pub previous: RangeTable,
    pub ranges: RangeTable,
    pub births: Words,
    pub people: u32,
    pub previous_count: u32,
    pub count: u32,
}

#[system(threads)]
pub(super) fn extend_firm_registry(mut input: Config<FirmExtensionInput>, members: Members) {
    let household = members.item;
    if household < input.value.count {
        let prior = input.value.previous.span(household);
        input.value.ranges.set(
            household,
            MemberSpan {
                start: select(
                    household < input.value.previous_count,
                    prior.start,
                    input.value.people,
                ),
                count: prior.count,
            },
        );
        input.value.births.set(household, 0);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PopulationGrowthInput {
    pub source: Words,
    pub target: Words,
    pub audited: Words,
    pub old_ranges: RangeTable,
    pub new_ranges: RangeTable,
    pub words: u32,
}

#[system(threads)]
pub(super) fn shift_people(mut input: Config<PopulationGrowthInput>, members: Members) {
    let word = members.item;
    if word < input.value.words {
        let person = word / comptime!(P::WORDS as u32);
        let household = input
            .value
            .source
            .get(person * comptime!(P::WORDS as u32) + comptime!(P::HOUSEHOLD as u32));
        let offset =
            input.value.new_ranges.start(household) - input.value.old_ranges.start(household);
        let destination = word + offset * comptime!(P::WORDS as u32);
        let value = input.value.source.get(word);
        input.value.target.set(destination, value);
        input.value.audited.set(destination, value);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct NewbornInput {
    pub target: People,
    pub audited: People,
    pub old_ranges: RangeTable,
    pub new_ranges: RangeTable,
    pub births: Words,
    pub next_low: u32,
    pub next_high: u32,
    pub count: u32,
}

#[cube]
fn newborn(record: &mut PersonRecord, identity: Ticks, household: u32, birth: u32) {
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

#[system(threads)]
pub(super) fn register_newborns(input: Config<NewbornInput>, members: Members) {
    let household = members.item;
    let birth = input.value.births.get(household);
    if household < input.value.count && birth > 0 {
        let old = input.value.old_ranges.span(household);
        let destination = input.value.new_ranges.start(household);
        let identity = plus(
            ticks(input.value.next_low, input.value.next_high),
            ticks(destination - old.start, 0),
        )
        .value;
        let mut fresh = input.value.target.at(destination + old.count);
        newborn(&mut fresh, identity, household, birth);
        let mut copy = input.value.audited.at(destination + old.count);
        newborn(&mut copy, identity, household, birth);
    }
}
