use super::tables::*;
use super::{LIVING, NO_WORKER, PersonLayout as P, PopulationModel};
use bad_econ_agents::{
    households::{
        NORMAL_WORK_MINUTES, daily_capacity,
        food::{BreadDemand, HomeKitchen},
        freezing_need,
        home_production::wages_earned,
        working_capacity,
    },
    property::rent,
    public::medicine::{officers_in_post, practice_day},
};
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::storage::{
    codes::{Code, code_word, good_word},
    flags::{FaultFlags, KernelFaults},
    layout::{HIGH_WORD, LOW_WORD},
    words::*,
};
use bad_econ_core::system::Resource;
use bad_econ_domain::{
    Economy, Field, Good, HousingState,
    codes::word_codes,
    demography::{DAYS_PER_YEAR, DeathCause, PROBABILITY_SCALE},
    legislation::{CARE_MINUTES_PER_HEAD, HEALTH_MORTALITY_EFFECT},
};
use bad_econ_world::state::*;
use bad_econ_world::{
    configuration::HouseholdMembers, field::LedgerField, host::Books, policy::POLICY_SCALE,
};
use cubecl::prelude::*;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AgeBand {
    Infant = 0,
    Child = 1,
    YoungAdult = 2,
    OlderAdult = 3,
    Elder = 4,
}
}

pub(super) const ADULTHOOD: u32 = 18 * DAYS_PER_YEAR;
pub(super) const FERTILITY_END: u32 = 45 * DAYS_PER_YEAR;
pub(super) const DRAW_SCALE: f32 = 16777216.0;
const CHILDHOOD: u32 = DAYS_PER_YEAR;
const ADOLESCENCE: u32 = 15 * DAYS_PER_YEAR;
const OLD_AGE: u32 = 65 * DAYS_PER_YEAR;
const INDEPENDENCE_END: u32 = 19 * DAYS_PER_YEAR;
const DEATH_DRAW: usize = 0;
const BIRTH_DRAW: usize = 2;
const TWIN_DRAW: usize = 4;
const WORK_DAY: u64 = NORMAL_WORK_MINUTES as u64;
const MECHANIZED_RISK: u32 = 1250;
const WIDE_SCALE: u64 = POLICY_SCALE as u64;
pub(super) const AGE_BANDS: u32 = AgeBand::ALL.len() as u32;

#[cube]
fn band(age: u32) -> u32 {
    let mut result = code_word::<AgeBand>(AgeBand::Elder);
    if age < OLD_AGE {
        result = code_word::<AgeBand>(AgeBand::OlderAdult);
    }
    if age < FERTILITY_END {
        result = code_word::<AgeBand>(AgeBand::YoungAdult);
    }
    if age < ADOLESCENCE {
        result = code_word::<AgeBand>(AgeBand::Child);
    }
    if age < CHILDHOOD {
        result = code_word::<AgeBand>(AgeBand::Infant);
    }
    result
}

#[cube]
pub(super) fn deficit_per_mille(need: u32, received: u32) -> u32 {
    (need - min(need, received)) * POLICY_SCALE / max(need, 1)
}

#[cube]
pub(super) fn consumed_food(ledger: &Ledger<'_>, household: u32, control: &mut [u32]) -> u32 {
    let need = ledger.value(Field::FoodNeed, household);
    let shortage = ledger.value(Field::Shortage, household);
    KernelFaults::when(
        lt(need, shortage),
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
    )
    .record(control);
    let consumed = positive(need, shortage);
    select(
        consumed.extract(HIGH_WORD) == 0,
        consumed.extract(LOW_WORD),
        u32::MAX,
    )
}

#[cube]
pub(super) fn probability_draw(high: f32, low: f32) -> Ticks {
    let high = u64::cast_from(high * DRAW_SCALE) * comptime!(PROBABILITY_SCALE);
    let low = u64::cast_from(low * DRAW_SCALE) * comptime!(PROBABILITY_SCALE);
    let value = (high >> 24) + ((((high & 0xffffffu64) << 24) + low) >> 48);
    ticks(value as u32, (value >> 32) as u32)
}

#[cube]
pub(super) fn rate(annual_ppm: u32) -> Ticks {
    let daily = u64::cast_from(annual_ppm) * 1_000_000u64 / comptime!(DAYS_PER_YEAR as u64);
    ticks(u32::cast_from(daily), u32::cast_from(daily >> 32))
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FamilySupport {
    Secure = 0,
    Unfunded = 1,
    Deprived = 2,
    Unsettled = 3,
}
}

#[cube]
pub(super) fn family_support(
    ledger: &Ledger<'_>,
    household: u32,
    food: u32,
) -> Code<FamilySupport> {
    let config = ledger.config;
    let mut support = code_word::<FamilySupport>(FamilySupport::Secure);
    if comptime!(config.economy == Economy::Industrial) {
        let plots = ledger.number(Field::LandPlots, household);
        let bread = ledger
            .stock_with_transit(good_word(Good::Bread), household)
            .value;
        let flour = minimum(
            times32(food, 90),
            ledger
                .stock_with_transit(good_word(Good::Flour), household)
                .value,
        );
        let baked = select(
            HomeKitchen::available(ledger, household),
            HomeKitchen::new(ledger, household).bread_from_flour(flour),
            zero(),
        );
        let reserves = divide_fixed(plus(minimum(bread, times32(food, 90)), baked).value, 90u32);
        let purchased = positive(ticks(food, 0), reserves);
        let food_cost = times(
            purchased,
            max(ledger.number(Field::FoodPrice, household), 1),
        )
        .value;
        let cost = plus(
            food_cost,
            times32(
                select(plots > 0, 0, rent::household_quote(ledger, household)),
                select(
                    comptime!(config.household_members == HouseholdMembers::Multiple),
                    ledger.number(Field::LivingMembers, household),
                    1,
                ),
            ),
        )
        .value;
        let income = divide_fixed(ledger.value(Field::IncomeForecast, household), POLICY_SCALE);
        let savings = divide_fixed(ledger.value(Field::Cash, household), 90u32);
        let available = plus(income, savings).value;
        support = select(
            lt(available, cost),
            code_word::<FamilySupport>(FamilySupport::Unfunded),
            support,
        );
        let arrears = ledger.value(Field::RentArrears, household);
        let housing = ledger.code::<HousingState>(household);
        let unsettled = !equal(arrears, zero()) || housing.is(HousingState::Homeless);
        support = select(
            unsettled,
            code_word::<FamilySupport>(FamilySupport::Unsettled),
            support,
        );
    }
    Code::load(support)
}

#[derive(CubeType)]
pub(super) struct OccupationalExposure {
    pub minutes: u32,
    pub condition: u32,
    pub safety: u32,
    pub fatigue: u32,
    pub method: u32,
}

#[cube]
impl OccupationalExposure {
    pub(super) fn unprotected(minutes: u32, fatigue: u32) -> Self {
        OccupationalExposure {
            minutes,
            condition: POLICY_SCALE,
            safety: 0,
            fatigue,
            method: 0,
        }
    }

    pub(super) fn risk(&self, rate_ppm: u32, reference: u32) -> Ticks {
        let base = divide(
            times(times32(rate_ppm, 1_000_000), self.minutes).value,
            reference,
        );
        let equipment = POLICY_SCALE + (POLICY_SCALE - min(self.condition, POLICY_SCALE)) * 2;
        let tired = POLICY_SCALE
            + self.fatigue
            + (max(self.minutes, NORMAL_WORK_MINUTES) - NORMAL_WORK_MINUTES) * POLICY_SCALE
                / NORMAL_WORK_MINUTES;
        let mechanized = select(self.method > 0, MECHANIZED_RISK, POLICY_SCALE);
        let maintained = ratio_fixed(base, equipment, POLICY_SCALE).value;
        let exertion = ratio_fixed(maintained, tired, POLICY_SCALE).value;
        let method_risk = ratio_fixed(exertion, mechanized, POLICY_SCALE).value;
        ratio_fixed(
            method_risk,
            POLICY_SCALE - min(self.safety, 900),
            POLICY_SCALE,
        )
        .value
    }
}

#[cube]
pub(super) fn medical_care(ledger: &Ledger<'_>, household: u32) -> u32 {
    let full = times32(
        CARE_MINUTES_PER_HEAD,
        max(ledger.number(Field::LivingMembers, household), 1),
    );
    let cover = minimum(
        bounded_product_ratio(
            ledger.value(Field::MedicalCare, household),
            ticks(POLICY_SCALE, 0),
            full,
        ),
        ticks(POLICY_SCALE, 0),
    )
    .extract(LOW_WORD);
    POLICY_SCALE - HEALTH_MORTALITY_EFFECT * cover / POLICY_SCALE
}

#[cube]
pub(super) fn famine_exposure(prior: u32, deficit: u32, recovery: u32) -> u32 {
    let reduction = recovery * (POLICY_SCALE - deficit) / POLICY_SCALE;
    min(max(prior + deficit, reduction) - reduction, 365_000)
}

#[cube]
fn prolonged_risk(
    severity: u32,
    daily_ppm: u32,
    vulnerability: u32,
    #[comptime] reference: u32,
) -> Ticks {
    let base = ratio_fixed(times32(daily_ppm, 1_000_000), severity, reference).value;
    let duration = ratio_fixed(base, severity, reference).value;
    ratio_fixed(duration, vulnerability, POLICY_SCALE).value
}

#[cube]
pub(super) fn famine_risk(exposure: u32, daily_ppm: u32, vulnerability: u32) -> Ticks {
    prolonged_risk(min(exposure, 90_000), daily_ppm, vulnerability, 30_000u32)
}

#[cube]
pub(super) fn cold_exposure(prior: u32, deficit: u32, recovery: u32) -> u32 {
    select(
        deficit > 0,
        min(prior + deficit, 365_000),
        max(prior, recovery) - recovery,
    )
}

#[cube]
pub(super) fn cold_risk(exposure: u32, daily_ppm: u32, vulnerability: u32) -> Ticks {
    prolonged_risk(min(exposure, 28_000), daily_ppm, vulnerability, 7_000u32)
}

#[derive(CubeType)]
struct MortalityRisks {
    background: Ticks,
    occupational: Ticks,
    famine: Ticks,
    cold: Ticks,
}

#[cube]
impl MortalityRisks {
    fn cause(&self, draw: Ticks) -> u32 {
        let first = self.background;
        let second = plus(first, self.occupational).value;
        let third = plus(second, self.famine).value;
        let total = minimum(
            plus(third, self.cold).value,
            ticks(
                comptime!(PROBABILITY_SCALE as u32),
                comptime!((PROBABILITY_SCALE >> 32) as u32),
            ),
        );
        let mut cause = 0;
        if lt(draw, total) {
            cause = code_word::<DeathCause>(DeathCause::Cold);
        }
        if lt(draw, third) {
            cause = code_word::<DeathCause>(DeathCause::Famine);
        }
        if lt(draw, second) {
            cause = code_word::<DeathCause>(DeathCause::Occupational);
        }
        if lt(draw, first) {
            cause = code_word::<DeathCause>(DeathCause::Background);
        }
        cause
    }
}

#[derive(CubeType)]
struct HouseholdProfile {
    living: u32,
    pensioners: u32,
    demand: u64,
    worker: u32,
    available: u32,
    workers: u32,
    shortest_day: u32,
    household_time: u32,
    household_work: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum LaborRecords {
    Cleared,
    Kept,
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct HouseholdRegistry {
    pub people: People,
    pub ranges: RangeTable,
    pub policy: PolicyTables,
    pub births: Words,
    #[cube(comptime)]
    pub model: PopulationModel,
}

impl Resource for HouseholdRegistry {
    const NAME: &'static str = "household_registry";
    const BINDINGS: usize = 8;
}

#[derive(CubeType)]
pub(super) struct HouseholdDay<'a> {
    ledger: Ledger<'a>,
    people: People,
    policy: PolicyTables,
    births: Words,
    day: u32,
    household: u32,
    members: MemberSpan,
}

#[cube]
impl<'a> HouseholdDay<'a> {
    pub fn new(books: &'a Books, registry: &HouseholdRegistry, day: u32, household: u32) -> Self {
        HouseholdDay::<'a> {
            ledger: Ledger::new(&books.words, &books.config),
            people: registry.people.clone(),
            policy: registry.policy.clone(),
            births: registry.births.clone(),
            day,
            household,
            members: registry.ranges.span(household),
        }
    }

    fn number(&self, #[comptime] field: Field) -> u32 {
        self.ledger.number(field, self.household)
    }

    fn value(&self, #[comptime] field: Field) -> Ticks {
        self.ledger.value(field, self.household)
    }

    fn set_number(&mut self, #[comptime] field: Field, value: u32) {
        self.ledger.set_number(field, self.household, value);
    }

    fn set(&mut self, #[comptime] field: Field, value: Ticks) {
        self.ledger.set(field, self.household, value);
    }

    fn profile(
        &mut self,
        #[comptime] labor: LaborRecords,
        #[comptime] model: PopulationModel,
    ) -> HouseholdProfile {
        let config = self.ledger.config;
        let mut profile = HouseholdProfile {
            living: 0,
            pensioners: 0,
            demand: 0,
            worker: NO_WORKER,
            available: 0,
            workers: 0,
            shortest_day: config.work_cap,
            household_time: 0,
            household_work: 0,
        };
        if comptime!(model == PopulationModel::Cohorts) {
            profile.living = self.number(Field::LivingMembers);
            for band in 0..AGE_BANDS {
                profile.demand += u64::cast_from(self.ledger.number_at(
                    LedgerField::member(config, Field::Infants, band),
                    self.household,
                )) * u64::cast_from(self.policy.food(band));
            }
            profile.demand *= u64::cast_from(config.household_need);
            profile.workers = super::cohorts::CohortWorkforce::of(
                &self.ledger,
                self.household,
                &self.policy.parameters,
            )
            .total();
            profile.shortest_day = daily_capacity(config, self.number(Field::Fatigue));
            profile.household_time = profile.workers * profile.shortest_day;
            profile.household_work = profile.workers * working_capacity(profile.shortest_day);
            profile.worker = select(profile.workers > 0, self.household, NO_WORKER);
            profile.workers = select(profile.shortest_day > 0, profile.workers, 0);
        }
        for offset in 0..self.members.count {
            let index = self.members.start
                + (offset + self.day % max(self.members.count, 1)) % max(self.members.count, 1);
            let mut person = self.people.at(index);
            if comptime!(labor == LaborRecords::Cleared) {
                person.set_number(P::EMPLOYER, 0);
                person.set_number(P::WORK, 0);
            }
            if person.number(P::CAUSE) == LIVING {
                let age = person.number(P::AGE);
                profile.living += 1;
                profile.pensioners += u32::cast_from(age >= self.policy.parameters.retirement_age);
                profile.demand +=
                    u64::cast_from(self.policy.food(band(age)) * config.household_need);
                let eligible = self.policy.parameters.is_working_age(age);
                let capacity = daily_capacity(config, person.number(P::FATIGUE));
                profile.household_time += select(eligible, capacity, 0);
                profile.household_work += select(eligible, working_capacity(capacity), 0);
                if eligible && capacity > 0 {
                    profile.workers += 1;
                    profile.shortest_day = min(profile.shortest_day, capacity);
                }
                if eligible && profile.worker == NO_WORKER {
                    profile.worker = index;
                    profile.available = capacity;
                }
            }
        }
        profile
    }

    pub fn observe(&mut self, #[comptime] model: PopulationModel) {
        let config = self.ledger.config;
        self.births.set(self.household, 0);
        self.set_number(Field::SplitPerson, 0);
        let profile = self.profile(LaborRecords::Cleared, model);
        self.set_number(Field::LivingMembers, profile.living);
        self.set_number(
            Field::HeatingNeed,
            profile.living * config.heating_per_person,
        );
        self.set_number(Field::HeatingServed, 0);
        self.set_number(Field::Worker, profile.worker);
        if comptime!(model == PopulationModel::Individuals) {
            self.set_number(Field::Seniors, profile.pensioners);
        }
        let mut workers = u32::cast_from(profile.available > 0);
        let mut capacity = profile.available;
        if comptime!(config.household_members == HouseholdMembers::Multiple) {
            workers = profile.workers;
            capacity = profile.shortest_day;
        }
        let officers = officers_in_post(&self.ledger, self.household, workers);
        let practice = practice_day(config, capacity);
        let duty = officers * practice;
        let work = working_capacity(capacity);
        let available = capacity * (workers - officers);
        self.set_number(Field::MedicalOfficers, officers);
        if comptime!(config.household_members == HouseholdMembers::Multiple) {
            self.set_number(Field::EligibleWorkers, workers - officers);
        }
        let moving = self.number(Field::MoveDue) > 0;
        self.set_number(Field::MedicalMinutes, select(moving, 0, duty));
        self.set_number(
            Field::HouseholdBudget,
            select(moving, 0, profile.household_time),
        );
        self.set_number(Field::Time, select(moving, 0, available));
        self.set_number(
            Field::HomeTime,
            select(
                moving,
                0,
                profile.household_work - work * workers + officers * (work - practice),
            ),
        );
        self.plan_nutrition(profile.living, profile.demand.div_ceil(WIDE_SCALE) as u32);
        let gross = self.value(Field::GrossIncome);
        self.set(Field::OpeningGrossIncome, gross);
    }

    pub fn plan_diet(&mut self, #[comptime] model: PopulationModel) {
        let config = self.ledger.config;
        let profile = self.profile(LaborRecords::Kept, model);
        self.plan_food(profile.living, profile.living * config.household_need);
    }

    pub fn require_food(&mut self, #[comptime] model: PopulationModel) {
        let config = self.ledger.config;
        let profile = self.profile(LaborRecords::Kept, model);
        let work = self.number(Field::Hours)
            + self.number(Field::MedicalMinutes)
            + self.number(Field::CartageMinutes)
            + self.number(Field::HomeMinutes);
        let additional = u64::cast_from(work)
            * u64::cast_from(self.policy.parameters.work_food)
            * u64::cast_from(config.household_need)
            / WORK_DAY;
        let total = profile.demand + additional + u64::cast_from(self.number(Field::FoodFraction));
        self.plan_nutrition(profile.living, (total / WIDE_SCALE) as u32);
        self.set_number(Field::FoodFraction, (total % WIDE_SCALE) as u32);
    }

    fn plan_nutrition(&mut self, members: u32, minimum: u32) {
        let config = self.ledger.config;
        self.plan_food(members, minimum);
        self.set_number(
            Field::NutritionNeed,
            config
                .food
                .rationed(members * config.household_need, minimum),
        );
    }

    fn plan_food(&mut self, members: u32, minimum: u32) {
        let ledger = &mut self.ledger;
        let target = BreadDemand {
            gross_income: wages_earned(&*ledger, self.household),
            daily_savings: divide(
                ledger.value(Field::Cash, self.household),
                HomeKitchen::budget_days(&*ledger, self.household, self.day),
            ),
            expected_income: ledger.value(Field::IncomeForecast, self.household),
            minimum,
            members,
            price: ledger.number(Field::FoodPrice, self.household),
        }
        .target(ledger.config);
        ledger.set_number(Field::FoodNeed, self.household, target);
    }

    pub fn age_people(&mut self, control: &mut [u32], actors: &ActorTable, samples: &Samples) {
        let config = self.ledger.config;
        let mut living = self
            .profile(LaborRecords::Kept, PopulationModel::Individuals)
            .living;
        let consumed = consumed_food(&self.ledger, self.household, control);
        let need = self.number(Field::NutritionNeed);
        let deficit = deficit_per_mille(need, consumed);
        let freezing_need = freezing_need(config, self.number(Field::LivingMembers));
        let served = self.number(Field::HeatingServed);
        let cold_deficit = deficit_per_mille(freezing_need, served);
        let mut supported_births = zero();
        if self.policy.parameters.births > 0 {
            let infant_food = config.food.rationed(
                config.household_need,
                (self.policy.food(comptime!(AgeBand::Infant as u32)) * config.household_need)
                    .div_ceil(POLICY_SCALE),
            );
            let support = family_support(&self.ledger, self.household, need + infant_food);
            let support = Code::select(
                comptime!(config.economy == Economy::Industrial) && max(deficit, cold_deficit) > 0,
                Code::of(FamilySupport::Deprived),
                support,
            );
            supported_births = select(
                support.is(FamilySupport::Secure),
                rate(self.policy.parameters.births),
                zero(),
            );
        }
        let selected = self.number(Field::Worker);
        let employer = self.number(Field::Employer);
        let minutes = self.number(Field::Hours);
        let practice = self.number(Field::MedicalMinutes);
        let research = self.number(Field::ResearchMinutes);
        let mut officers = self.number(Field::MedicalOfficers);
        let home = self.number(Field::HomeMinutes);
        let mut home_remaining = home;
        let mut cartage_remaining = self.number(Field::CartageMinutes);
        let mut paid_workers = self.number(Field::Employed);
        let shift = minutes / max(paid_workers, 1);
        let mut delegate = zero();
        let mut marked = self.number(Field::MarkedWorkers);
        for offset in 0..self.members.count {
            let first = select(selected == NO_WORKER, self.members.start, selected + 1);
            let index = self.members.start
                + (first - self.members.start + offset) % max(self.members.count, 1);
            let mut person = self.people.at(index);
            if person.number(P::CAUSE) == LIVING {
                let age = person.number(P::AGE);
                let group = band(age);
                let mut work = select(index == selected, minutes, 0);
                let eligible = self.policy.parameters.is_working_age(age);
                let capacity = daily_capacity(config, person.number(P::FATIGUE));
                if comptime!(config.household_members == HouseholdMembers::Multiple) {
                    let hired = paid_workers > 0 && shift > 0 && eligible && capacity >= shift;
                    work = select(hired, shift, 0);
                    paid_workers -= u32::cast_from(hired);
                }
                let medical = select(index == selected, practice, 0);
                let duties = work + medical;
                let busy = duties + select(index == selected, research, 0);
                let spare = max(working_capacity(capacity), busy) - busy;
                let home_work = select(eligible, min(home_remaining, spare), 0);
                home_remaining -= home_work;
                let cartage = select(eligible, min(cartage_remaining, spare - home_work), 0);
                cartage_remaining -= cartage;
                let prior = person.number(P::EXPOSURE);
                let exposure = famine_exposure(prior, deficit, self.policy.parameters.recovery);
                person.set_number(P::EXPOSURE, exposure);
                let sex_and_cold_exposure = person.number(P::SEX_AND_COLD_EXPOSURE);
                let sex = sex_and_cold_exposure & 1;
                let cold_exposure = cold_exposure(
                    sex_and_cold_exposure >> 1,
                    cold_deficit,
                    self.policy.parameters.recovery,
                );
                person.set_number(P::SEX_AND_COLD_EXPOSURE, sex | (cold_exposure << 1));
                person.set_number(P::EMPLOYER, select(work > 0, employer, 0));
                person.set_number(P::WORK, duties + home_work + cartage);
                let background = ratio_fixed(
                    rate(self.policy.background(group)),
                    medical_care(&self.ledger, self.household),
                    POLICY_SCALE,
                )
                .value;
                let mut occupational = zero();
                if employer > 0 && work > 0 {
                    occupational = self.policy.workplace_risk(
                        &self.ledger,
                        actors,
                        employer - 1,
                        work,
                        person.number(P::FATIGUE),
                    );
                }
                if medical > 0 {
                    let medical_risk = self.policy.medical_risk(medical, person.number(P::FATIGUE));
                    occupational = plus(occupational, medical_risk).value;
                }
                if home_work > 0 {
                    let household_risk = self
                        .policy
                        .household_risk(home_work, person.number(P::FATIGUE));
                    occupational = plus(occupational, household_risk).value;
                }
                if cartage > 0 {
                    occupational = plus(
                        occupational,
                        self.policy.cartage_risk(cartage, person.number(P::FATIGUE)),
                    )
                    .value;
                }
                let famine = famine_risk(
                    exposure,
                    self.policy.parameters.famine,
                    self.policy.vulnerability(group),
                );
                let draw = samples.draw(index, DEATH_DRAW);
                let cold = cold_risk(
                    cold_exposure,
                    self.policy.parameters.cold,
                    self.policy.cold_vulnerability(group),
                );
                let natural = MortalityRisks {
                    background,
                    occupational,
                    famine,
                    cold,
                }
                .cause(draw);
                let killed = eligible && natural == LIVING && marked > 0;
                marked -= u32::cast_from(killed);
                let cause = select(
                    killed,
                    code_word::<DeathCause>(DeathCause::Violence),
                    natural,
                );
                person.set_number(P::CAUSE, cause);
                officers = select(index == selected && cause > 0, 0, officers);
                living -= u32::cast_from(cause > 0);
                if comptime!(config.household_members == HouseholdMembers::Multiple)
                    && eligible
                    && cause == LIVING
                {
                    delegate = person.amount(P::IDENTITY);
                }
                let independent = age >= ADULTHOOD
                    && age < comptime!(INDEPENDENCE_END)
                    && index != selected
                    && cause == LIVING;
                if independent
                    && (self.day + person.number(P::IDENTITY)).is_multiple_of(DAYS_PER_YEAR)
                    && living > 1
                {
                    self.ledger.set(
                        Field::SplitPerson,
                        self.household,
                        person.amount(P::IDENTITY),
                    );
                }
                person.set_number(P::DEATH_DAY, select(cause > 0, self.day + 1, 0));
                person.set_number(P::AGE, person.number(P::AGE) + 1);
                let fatigue = config
                    .fatigue
                    .exerted(person.number(P::FATIGUE), person.number(P::WORK));
                person.set_number(P::FATIGUE, fatigue);
                let cooldown = person.number(P::COOLDOWN);
                person.set_number(P::COOLDOWN, max(cooldown, 1) - 1);
                let fertile = age >= ADULTHOOD
                    && age < comptime!(FERTILITY_END)
                    && sex == 0
                    && cooldown == 0
                    && cause == LIVING;
                let birth_draw = samples.draw(index, BIRTH_DRAW);
                let fertility = select(
                    comptime!(config.economy == Economy::Industrial)
                        && max(exposure, cold_exposure) > 0,
                    zero(),
                    supported_births,
                );
                if fertile && lt(birth_draw, fertility) && self.births.get(self.household) == 0 {
                    self.births.set(
                        self.household,
                        1 + u32::cast_from(samples.person(index, TWIN_DRAW) >= 0.5),
                    );
                    person.set_number(P::COOLDOWN, self.policy.parameters.spacing);
                }
            }
        }
        if comptime!(config.household_members == HouseholdMembers::Multiple) {
            self.set(Field::CohortDelegate, delegate);
        }
        self.set_number(Field::MedicalOfficers, officers);
        self.set_number(Field::LivingMembers, living);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::gpu::batch::{self, RecordTiles};
    use bad_econ_compute::storage::tiles::{Row, RowMut};
    use bad_econ_compute::{
        system,
        system::{Config, Partitioning, RECORD, RECORD_WORD},
    };

    fn wide(words: &[u32]) -> u64 {
        u64::from(words[0]) | (u64::from(words[1]) << 32)
    }

    #[system(raw)]
    fn risk_probe(probe: Config<RecordTiles>, space: &Partitioning) {
        let mut probe = probe.value;
        let records = probe.records.tile(space);
        let output = probe.output.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(RECORD) as u32) < probe.count {
                    let case = Row::of(&records.at(&unit), RECORD_WORD);
                    let risk = OccupationalExposure {
                        minutes: case.number(1usize),
                        condition: case.number(2usize),
                        safety: case.number(3usize),
                        fatigue: case.number(4usize),
                        method: case.number(5usize),
                    }
                    .risk(case.number(0usize), 144_000);
                    let draw = probability_draw(
                        (case.number(6usize) >> 8) as f32 / 16777216.0,
                        (case.number(7usize) >> 8) as f32 / 16777216.0,
                    );
                    let daily = rate(case.number(0usize));
                    let mut result = RowMut::of(output.at(&unit));
                    result.set_number(0usize, risk.extract(0usize));
                    result.set_number(1usize, risk.extract(1usize));
                    result.set_number(2usize, draw.extract(0usize));
                    result.set_number(3usize, draw.extract(1usize));
                    result.set_number(4usize, daily.extract(0usize));
                    result.set_number(5usize, daily.extract(1usize));
                }
            }
        }
    }

    #[system(raw)]
    fn famine_probe(probe: Config<RecordTiles>, space: &Partitioning) {
        let mut probe = probe.value;
        let records = probe.records.tile(space);
        let output = probe.output.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(RECORD) as u32) < probe.count {
                    let case = Row::of(&records.at(&unit), RECORD_WORD);
                    let exposure = famine_exposure(case.number(0usize), case.number(1usize), 500);
                    let risk = famine_risk(exposure, 20_000, case.number(2usize));
                    let mut result = RowMut::of(output.at(&unit));
                    result.set_number(0usize, exposure);
                    result.set_number(1usize, risk.extract(0usize));
                    result.set_number(2usize, risk.extract(1usize));
                    result.set_number(
                        3usize,
                        MortalityRisks {
                            background: ticks(10, 0),
                            occupational: ticks(20, 0),
                            famine: ticks(30, 0),
                            cold: zero(),
                        }
                        .cause(ticks(case.number(3usize), 0)),
                    );
                }
            }
        }
    }

    #[test]
    fn famine_duration_feeding_age_and_single_cause_boundaries_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let cases = [
            [0, 0, 1000, 0],
            [30_000, 0, 1000, 9],
            [30_000, 500, 1000, 10],
            [30_000, 1000, 1000, 29],
            [60_000, 1000, 1000, 30],
            [30_000, 1000, 2000, 59],
            [365_000, 1000, 1000, 60],
            [10, 0, 1000, u32::MAX],
        ];
        let rows = batch::records::<_, [u32; 4], [u32; 4]>(&device, famine_probe, &cases)?;
        let risk = |index: usize| wide(&rows[index][1..]);
        assert_eq!(
            rows.iter().map(|row| row[0]).collect::<Vec<_>>(),
            [0, 29_500, 30_250, 31_000, 61_000, 31_000, 365_000, 0]
        );
        assert_eq!(risk(0), 0);
        assert_eq!(risk(7), 0);
        assert!(risk(1) < risk(2));
        assert!(risk(2) < risk(3));
        assert!(risk(3) < risk(4));
        assert_eq!(risk(5), risk(3) * 2);
        assert_eq!(
            rows.iter().map(|row| row[3]).collect::<Vec<_>>(),
            [1, 1, 2, 2, 3, 3, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn occupational_units_rare_risks_safety_and_cubek_draws_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let cases = [
            [100, 0, 1000, 0, 0, 0, 0, 0],
            [100, 1, 1000, 0, 0, 0, u32::MAX, u32::MAX],
            [100, 480, 1000, 0, 0, 0, 1234, 5678],
            [100, 960, 1000, 0, 0, 0, u32::MAX, 0],
            [100, 480, 500, 0, 0, 0, 0, u32::MAX],
            [100, 480, 1000, 750, 0, 0, 17, 912912],
            [1280, 480, 1000, 0, 0, 0, 8128, 113782],
            [100, 480, 1000, 0, 500, 0, 22, 55],
            [100, 480, 1000, 0, 0, 1, 99999, 11],
            [0, 480, 1000, 0, 0, 0, 0, 0],
            [4294, 480, 1000, 0, 0, 0, 1, 2],
            [4295, 480, 1000, 0, 0, 0, 3, 4],
            [20_000, 480, 1000, 0, 0, 0, 5, 6],
            [1_000_000, 480, 1000, 0, 0, 0, 7, 8],
            [u32::MAX, 480, 1000, 0, 0, 0, 9, 10],
        ];
        let rows = batch::records::<_, [u32; 6], [u32; 8]>(&device, risk_probe, &cases)?;
        let risks = rows.iter().map(|row| wide(row)).collect::<Vec<_>>();
        assert_eq!(risks[0], 0);
        assert_eq!(risks[1], 100 * 1_000_000 / 144_000);
        assert!(risks[1] > 0);
        assert!(risks[3] > risks[2]);
        assert!(risks[4] > risks[2]);
        assert!(risks[5] < risks[2]);
        assert!(risks[6] > risks[2]);
        assert!(risks[7] > risks[2]);
        assert!(risks[8] > risks[2]);
        for (case, row) in cases.iter().zip(&rows) {
            let random = (u64::from(case[6] >> 8) << 24) | u64::from(case[7] >> 8);
            let expected = (u128::from(random) * u128::from(PROBABILITY_SCALE)) >> 48;
            assert_eq!(u128::from(wide(&row[2..])), expected);
            let expected_rate = u128::from(case[0]) * 1_000_000 / u128::from(DAYS_PER_YEAR);
            assert_eq!(
                u128::from(wide(&row[4..])),
                expected_rate,
                "annual rate {}",
                case[0]
            );
        }
        Ok(())
    }
}
