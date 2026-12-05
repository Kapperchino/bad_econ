use super::tiles::*;
use super::{
    DemographyParameters, DemographyParametersExpand, LIVING, NO_WORKER, PersonLayout as P,
    PopulationModel, Stage,
};
use crate::simulation::economy::{
    configuration::{EconomyConfig, Feature},
    households::food::{BreadDemand, HomeKitchen},
    property::rent,
};
use crate::simulation::households::{DAY_MINUTES, HOUSEHOLD_SCALE, NORMAL_WORK_MINUTES};
use crate::simulation::storage::tiles::Words;
#[cfg(test)]
use crate::simulation::system::Partitioning;
use crate::{
    domain::{
        Economy, Field, Good, HousingState,
        codes::word_codes,
        demography::{DAYS_PER_YEAR, DeathCause, PROBABILITY_SCALE},
    },
    simulation::storage::{
        codes::{Code, code_word, field_word, good_word},
        state::*,
        words::*,
    },
};
use cubecl::prelude::*;

#[cfg(test)]
use super::{HouseholdRange, systems::newborn};
#[cfg(test)]
use crate::simulation::storage::tiles::Row;
#[cfg(test)]
use crate::simulation::system::Kernel;
#[cfg(test)]
use cubecl::tile::TileTensor;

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
impl DemographyParameters {
    pub(super) fn is_working_age(&self, age: u32) -> bool {
        age >= self.minimum_age && age < self.retirement_age
    }

    pub(super) fn is_dependent(&self, age: u32) -> bool {
        age < self.minimum_age || age >= self.retirement_age
    }
}

#[cube]
fn daily_capacity(config: &EconomyConfig, fatigue: u32) -> u32 {
    min(
        config.work_cap * (HOUSEHOLD_SCALE - fatigue) / HOUSEHOLD_SCALE,
        DAY_MINUTES - config.reserved_minutes,
    )
}

#[cube]
pub(super) fn deficit_per_mille(need: u32, received: u32) -> u32 {
    (need - min(need, received)) * 1000 / max(need, 1)
}

#[cube]
pub(super) fn freezing_need(config: &EconomyConfig, living: u32) -> u32 {
    living * (max(config.heating_per_person, 2) - 2)
}

#[cube]
fn probability_draw(high: f32, low: f32) -> Ticks {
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
                    comptime!(config.cohorts == Feature::Enabled),
                    ledger.number(Field::LivingMembers, household),
                    1,
                ),
            ),
        )
        .value;
        let income = divide_fixed(ledger.value(Field::IncomeForecast, household), 1000u32);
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
            condition: 1000,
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
        let equipment = 1000 + (1000 - min(self.condition, 1000)) * 2;
        let tired = 1000
            + self.fatigue
            + (max(self.minutes, NORMAL_WORK_MINUTES) - NORMAL_WORK_MINUTES) * 1000
                / NORMAL_WORK_MINUTES;
        let mechanized = select(self.method > 0, 1250u32, 1000u32);
        let maintained = ratio_fixed(base, equipment, 1000u32).value;
        let exertion = ratio_fixed(maintained, tired, 1000u32).value;
        let method_risk = ratio_fixed(exertion, mechanized, 1000u32).value;
        ratio_fixed(method_risk, 1000 - min(self.safety, 900), 1000u32).value
    }
}

#[cube]
pub(super) fn famine_exposure(prior: u32, deficit: u32, recovery: u32) -> u32 {
    let reduction = recovery * (1000 - deficit) / 1000;
    min(max(prior + deficit, reduction) - reduction, 365_000)
}

#[cube]
pub(super) fn famine_risk(exposure: u32, daily_ppm: u32, vulnerability: u32) -> Ticks {
    let severity = min(exposure, 90_000);
    let base = ratio_fixed(times32(daily_ppm, 1_000_000), severity, 30_000u32).value;
    let duration = ratio_fixed(base, severity, 30_000u32).value;
    ratio_fixed(duration, vulnerability, 1000u32).value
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
    let mut risk = zero();
    if exposure > 0 {
        let severity = min(exposure, 28_000);
        let base = ratio_fixed(times32(daily_ppm, 1_000_000), severity, 7_000u32).value;
        let duration = ratio_fixed(base, severity, 7_000u32).value;
        risk = ratio_fixed(duration, vulnerability, 1000u32).value;
    }
    risk
}

#[cube]
impl PolicyTables {
    pub(super) fn household_risk(&self, minutes: u32, fatigue: u32) -> Ticks {
        OccupationalExposure::unprotected(minutes, fatigue).risk(
            self.occupational_good(Good::Grain),
            self.parameters.reference_minutes,
        )
    }

    pub(super) fn cartage_risk(&self, minutes: u32, fatigue: u32) -> Ticks {
        OccupationalExposure::unprotected(minutes, fatigue).risk(
            self.occupational_good(Good::Railway),
            self.parameters.reference_minutes,
        )
    }
}

#[cube]
impl Samples {
    fn draw(&self, person: u32, #[comptime] draw: usize) -> Ticks {
        probability_draw(
            self.person(person, draw),
            self.person(person, comptime!(draw + 1)),
        )
    }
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
    demand: u64,
    worker: u32,
    available: u32,
    workers: u32,
    shortest_day: u32,
    household_time: u32,
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct HouseholdTiles {
    pub state: Words,
    pub actors: ActorKinds,
    pub people: People,
    pub policy: PolicyTables,
    pub births: Births,
    pub samples: Samples,
}

#[derive(CubeType)]
struct HouseholdDay<'a> {
    ledger: Ledger<'a>,
    actors: ActorKinds,
    people: People,
    policy: PolicyTables,
    births: Births,
    samples: Samples,
    day: u32,
    household: u32,
    first: u32,
    count: u32,
}

#[derive(CubeType)]
struct HouseholdIncome {
    gross: Ticks,
    salary: Ticks,
}

#[cube]
impl<'a> HouseholdDay<'a> {
    fn new(
        config: &'a EconomyConfig,
        tiles: &HouseholdTiles,
        day: u32,
        household: u32,
        first: u32,
        count: u32,
    ) -> Self {
        HouseholdDay::<'a> {
            ledger: Ledger::new(&tiles.state, config),
            actors: tiles.actors.clone(),
            people: tiles.people.clone(),
            policy: tiles.policy.clone(),
            births: tiles.births.clone(),
            samples: tiles.samples.clone(),
            day,
            household,
            first,
            count,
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

    fn income(&self) -> HouseholdIncome {
        let gross = self.value(Field::GrossIncome);
        let opening = self.value(Field::OpeningGrossIncome);
        HouseholdIncome {
            gross,
            salary: positive(gross, opening),
        }
    }

    fn profile(
        &mut self,
        #[comptime] stage: Stage,
        #[comptime] model: PopulationModel,
    ) -> HouseholdProfile {
        let config = self.ledger.config;
        let mut profile = HouseholdProfile {
            living: 0,
            demand: 0,
            worker: NO_WORKER,
            available: 0,
            workers: 0,
            shortest_day: config.work_cap,
            household_time: 0,
        };
        if comptime!(stage == Stage::Observation) {
            self.births.set(self.household, 0);
            self.set_number(Field::SplitPerson, 0);
        }
        if comptime!(model == PopulationModel::Cohorts) {
            profile.living = self.number(Field::LivingMembers);
            for band in 0..AGE_BANDS {
                profile.demand += u64::cast_from(
                    self.ledger
                        .number_at(field_word(Field::Infants) + band, self.household),
                ) * u64::cast_from(self.policy.food(band));
            }
            profile.demand *= u64::cast_from(config.household_need);
            profile.workers = self.number(Field::YoungAdults) + self.number(Field::OlderAdults);
            profile.shortest_day = daily_capacity(config, self.number(Field::Fatigue));
            profile.household_time = profile.workers * profile.shortest_day;
            profile.worker = select(profile.workers > 0, self.household, NO_WORKER);
            profile.workers = select(profile.shortest_day > 0, profile.workers, 0);
        }
        for offset in 0..self.count {
            let index = self.first + (offset + self.day % max(self.count, 1)) % max(self.count, 1);
            let mut person = self.people.at(index);
            if comptime!(stage == Stage::Observation) {
                person.set_number(P::EMPLOYER, 0);
                person.set_number(P::WORK, 0);
            }
            if person.number(P::CAUSE) == LIVING {
                let age = person.number(P::AGE);
                profile.living += 1;
                profile.demand +=
                    u64::cast_from(self.policy.food(band(age)) * config.household_need);
                let eligible = self.policy.parameters.is_working_age(age);
                let capacity = daily_capacity(config, person.number(P::FATIGUE));
                profile.household_time += select(eligible, capacity, 0);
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

    #[allow(
        clippy::manual_div_ceil,
        reason = "CubeCL lowers explicit integer division"
    )]
    fn observe(&mut self, profile: &HouseholdProfile) {
        let config = self.ledger.config;
        self.set_number(Field::LivingMembers, profile.living);
        self.set_number(
            Field::HeatingNeed,
            profile.living * config.heating_per_person,
        );
        self.set_number(Field::HeatingServed, 0);
        self.set_number(Field::Worker, profile.worker);
        let mut available = profile.available;
        if comptime!(config.cohorts == Feature::Enabled) {
            available = profile.shortest_day * profile.workers;
            self.set_number(Field::EligibleWorkers, profile.workers);
        }
        let moving = self.number(Field::MoveDue) > 0;
        self.set_number(
            Field::HouseholdBudget,
            select(moving, 0, profile.household_time),
        );
        self.set_number(Field::Time, select(moving, 0, available));
        self.set_number(
            Field::HomeTime,
            select(moving, 0, profile.household_time - available),
        );
        let income = self.income();
        self.set(Field::OpeningGrossIncome, income.gross);
        self.plan_food(
            income.salary,
            profile.living,
            ((profile.demand + 999u64) / 1000u64) as u32,
        );
        self.set_number(
            Field::NutritionNeed,
            select(
                config.food_medium_salary > 0,
                profile.living * config.household_need,
                ((profile.demand + 999u64) / 1000u64) as u32,
            ),
        );
    }

    fn after_labor(&mut self, profile: &HouseholdProfile) {
        let config = self.ledger.config;
        let income = self.income();
        self.plan_food(
            income.salary,
            profile.living,
            profile.living * config.household_need,
        );
    }

    fn requirements(&mut self, profile: &HouseholdProfile) {
        let config = self.ledger.config;
        let work = self.number(Field::Hours)
            + self.number(Field::CartageMinutes)
            + self.number(Field::HomeMinutes);
        let additional = u64::cast_from(work)
            * u64::cast_from(self.policy.parameters.work_food)
            * u64::cast_from(config.household_need)
            / WORK_DAY;
        let total = profile.demand + additional + u64::cast_from(self.number(Field::FoodFraction));
        let income = self.income();
        self.plan_food(income.salary, profile.living, (total / 1000u64) as u32);
        self.set_number(
            Field::NutritionNeed,
            select(
                config.food_medium_salary > 0,
                profile.living * config.household_need,
                (total / 1000u64) as u32,
            ),
        );
        self.set_number(Field::FoodFraction, (total % 1000u64) as u32);
    }

    fn plan_food(&mut self, salary: Ticks, members: u32, minimum: u32) {
        let ledger = &mut self.ledger;
        let target = BreadDemand {
            gross_income: salary,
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

    #[allow(
        clippy::manual_is_multiple_of,
        clippy::manual_range_contains,
        clippy::manual_div_ceil,
        reason = "CubeCL lowers explicit runtime guards"
    )]
    fn individual_mortality(&mut self, mut living: u32) {
        let config = self.ledger.config;
        let target = self.number(Field::FoodNeed);
        let consumed = target - self.number(Field::Shortage);
        let need = self.number(Field::NutritionNeed);
        let deficit = deficit_per_mille(need, consumed);
        let freezing_need = freezing_need(config, self.number(Field::LivingMembers));
        let served = self.number(Field::HeatingServed);
        let cold_deficit = deficit_per_mille(freezing_need, served);
        let mut supported_births = zero();
        if self.policy.parameters.births > 0 {
            let infant_food = select(
                config.food_medium_salary > 0,
                config.household_need,
                (self.policy.food(comptime!(AgeBand::Infant as u32)) * config.household_need + 999)
                    / 1000,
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
        let home = self.number(Field::HomeMinutes);
        let mut home_remaining = home;
        let mut cartage_remaining = self.number(Field::CartageMinutes);
        let mut paid_workers = self.number(Field::Employed);
        let shift = minutes / max(paid_workers, 1);
        let mut delegate = zero();
        for offset in 0..self.count {
            let first = select(selected == NO_WORKER, self.first, selected + 1);
            let index = self.first + (first - self.first + offset) % max(self.count, 1);
            let mut person = self.people.at(index);
            if person.number(P::CAUSE) == LIVING {
                let age = person.number(P::AGE);
                let group = band(age);
                let mut work = select(index == selected, minutes, 0);
                let eligible = self.policy.parameters.is_working_age(age);
                let capacity = daily_capacity(config, person.number(P::FATIGUE));
                if comptime!(config.cohorts == Feature::Enabled) {
                    let hired = paid_workers > 0 && shift > 0 && eligible && capacity >= shift;
                    work = select(hired, shift, 0);
                    paid_workers -= u32::cast_from(hired);
                }
                let home_work =
                    select(eligible, min(home_remaining, max(capacity, work) - work), 0);
                home_remaining -= home_work;
                let cartage = select(
                    eligible,
                    min(cartage_remaining, max(capacity, work) - work - home_work),
                    0,
                );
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
                person.set_number(P::WORK, work + home_work + cartage);
                let background = rate(self.policy.background(group));
                let mut occupational = zero();
                if employer > 0 && work > 0 {
                    let firm = employer - 1;
                    let good = self.actors.kind(firm).bits();
                    occupational = OccupationalExposure {
                        minutes: work,
                        condition: self.ledger.number(Field::EquipmentCondition, firm),
                        safety: self.ledger.number(Field::SafetyProvision, firm),
                        fatigue: person.number(P::FATIGUE),
                        method: self.ledger.number(Field::ActiveMethod, firm),
                    }
                    .risk(
                        self.policy.occupational(good - 1),
                        self.policy.parameters.reference_minutes,
                    );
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
                let draw = self.samples.draw(index, DEATH_DRAW);
                let cold = cold_risk(
                    cold_exposure,
                    self.policy.parameters.cold,
                    self.policy.cold_vulnerability(group),
                );
                let cause = MortalityRisks {
                    background,
                    occupational,
                    famine,
                    cold,
                }
                .cause(draw);
                person.set_number(P::CAUSE, cause);
                living -= u32::cast_from(cause > 0);
                if comptime!(config.cohorts == Feature::Enabled) && eligible && cause == LIVING {
                    delegate = person.amount(P::IDENTITY);
                }
                let independent = age >= ADULTHOOD
                    && age < comptime!(INDEPENDENCE_END)
                    && index != selected
                    && cause == LIVING;
                if independent
                    && (self.day + person.number(P::IDENTITY)) % DAYS_PER_YEAR == 0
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
                let fatigue = person.number(P::FATIGUE);
                let exertion = person.number(P::WORK) * config.work_fatigue / NORMAL_WORK_MINUTES;
                person.set_number(
                    P::FATIGUE,
                    min(
                        max(fatigue + exertion, config.rest_recovery) - config.rest_recovery,
                        HOUSEHOLD_SCALE,
                    ),
                );
                let cooldown = person.number(P::COOLDOWN);
                person.set_number(P::COOLDOWN, max(cooldown, 1) - 1);
                let fertile = age >= ADULTHOOD
                    && age < comptime!(FERTILITY_END)
                    && sex == 0
                    && cooldown == 0
                    && cause == LIVING;
                let birth_draw = self.samples.draw(index, BIRTH_DRAW);
                let fertility = select(
                    comptime!(config.economy == Economy::Industrial)
                        && max(exposure, cold_exposure) > 0,
                    zero(),
                    supported_births,
                );
                if fertile && lt(birth_draw, fertility) && self.births.get(self.household) == 0 {
                    self.births.set(
                        self.household,
                        1 + u32::cast_from(self.samples.person(index, TWIN_DRAW) >= 0.5),
                    );
                    person.set_number(P::COOLDOWN, self.policy.parameters.spacing);
                }
            }
        }
        if comptime!(config.cohorts == Feature::Enabled) {
            self.set(Field::CohortDelegate, delegate);
        }
        self.set_number(Field::LivingMembers, living);
    }
}

#[allow(clippy::too_many_arguments)]
#[cube]
pub(super) fn advance(
    config: &EconomyConfig,
    tiles: &HouseholdTiles,
    today: u32,
    household: u32,
    first: u32,
    count: u32,
    #[comptime] stage: Stage,
    #[comptime] model: PopulationModel,
) {
    let mut day = HouseholdDay::new(config, tiles, today, household, first, count);
    let profile = day.profile(stage, model);
    match stage {
        Stage::Observation => day.observe(&profile),
        Stage::Diet => day.after_labor(&profile),
        Stage::Requirements => day.requirements(&profile),
        Stage::Mortality => match model {
            PopulationModel::Cohorts => crate::simulation::demography::cohorts::advance(
                &mut day.ledger,
                &day.actors,
                &day.policy,
                &day.samples,
                household,
            ),
            PopulationModel::Individuals => day.individual_mortality(profile.living),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::gpu::batch::{self, RECORD, RECORD_WORD, RecordTiles};
    use crate::simulation::storage::tiles::{Row, RowMut};
    use crate::simulation::system::{Kernel, Partitioning};
    use anyhow::Result;

    struct RiskProbe;

    #[cube]
    impl Kernel for RiskProbe {
        type Input = RecordTiles;

        fn execute(mut probe: RecordTiles, space: &Partitioning) {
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
    }

    struct FamineProbe;

    #[cube]
    impl Kernel for FamineProbe {
        type Input = RecordTiles;

        fn execute(mut probe: RecordTiles, space: &Partitioning) {
            let records = probe.records.tile(space);
            let output = probe.output.tile_mut(space);
            for group in space {
                for unit in &group {
                    if (unit.origin(RECORD) as u32) < probe.count {
                        let case = Row::of(&records.at(&unit), RECORD_WORD);
                        let exposure =
                            famine_exposure(case.number(0usize), case.number(1usize), 500);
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
    }

    #[test]
    fn famine_duration_feeding_age_and_single_cause_boundaries_on_gpu() -> Result<()> {
        let device = crate::simulation::tests::device(64)?;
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
        let rows = batch::records::<FamineProbe, [u32; 4], [u32; 4]>(&device, &cases)?;
        let risk = |index: usize| u64::from(rows[index][1]) | (u64::from(rows[index][2]) << 32);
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
        let device = crate::simulation::tests::device(64)?;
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
        let rows = batch::records::<RiskProbe, [u32; 6], [u32; 8]>(&device, &cases)?;
        let risks = rows
            .iter()
            .map(|row| u64::from(row[0]) | (u64::from(row[1]) << 32))
            .collect::<Vec<_>>();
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
            let actual = u64::from(row[2]) | (u64::from(row[3]) << 32);
            assert_eq!(u128::from(actual), expected);
            let expected_rate = u128::from(case[0]) * 1_000_000 / u128::from(DAYS_PER_YEAR);
            let actual_rate = u64::from(row[4]) | (u64::from(row[5]) << 32);
            assert_eq!(
                u128::from(actual_rate),
                expected_rate,
                "annual rate {}",
                case[0]
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[derive(CubeType, CubeLaunch)]
pub(super) struct OriginalGrowthInput {
    pub source: TileTensor<'static>,
    pub target: TileTensor<'static>,
    pub old_ranges: TileTensor<'static>,
    pub new_ranges: TileTensor<'static>,
    pub births: TileTensor<'static>,
    pub next_low: u32,
    pub next_high: u32,
    pub count: u32,
}

#[cfg(test)]
pub(super) struct OriginalGrowth;

#[cfg(test)]
#[cube]
impl Kernel for OriginalGrowth {
    type Input = OriginalGrowthInput;

    fn execute(mut input: OriginalGrowthInput, space: &Partitioning) {
        let source = People::of(&input.source.tile(space));
        let target = People::of(&input.target.tile_mut(space));
        let old_ranges = input.old_ranges.tile(space);
        let new_ranges = input.new_ranges.tile(space);
        let births = Births::of(&input.births.tile(space));
        for group in space {
            for unit in &group {
                let household = unit.origin(HOUSEHOLD) as u32;
                if household < input.count {
                    let old = Row::of(&old_ranges.at(&unit), RANGE_WORD);
                    let start = old.number(HouseholdRange::START);
                    let count = old.number(HouseholdRange::COUNT);
                    let destination =
                        Row::of(&new_ranges.at(&unit), RANGE_WORD).number(HouseholdRange::START);
                    for person in 0..count {
                        let mut record = target.at(destination + person);
                        record.copy_from(&source.at(start + person));
                    }
                    let birth = births.get(household);
                    if birth > 0 {
                        let identity = plus(
                            ticks(input.next_low, input.next_high),
                            ticks(destination - start, 0),
                        )
                        .value;
                        let mut record = target.at(destination + count);
                        newborn(&mut record, identity, household, birth);
                    }
                }
            }
        }
    }
}
