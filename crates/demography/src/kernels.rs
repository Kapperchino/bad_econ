use super::tables::*;
use super::{LIVING, PopulationModel};
use bad_econ_agents::{
    households::{
        NORMAL_WORK_MINUTES, consumers, daily_capacity,
        food::{BreadDemand, HomeKitchen},
        freezing_need,
        home_production::wages_earned,
        working_capacity,
    },
    property::rent,
    public::{
        earner::NO_WORKER,
        medicine::{officers_in_post, practice_day},
    },
};
use bad_econ_compute::{
    gpu::random::mix,
    storage::{
        codes::{Code, code_word},
        flags::{FaultFlags, KernelFaults},
        layout::{HIGH_WORD, LOW_WORD},
        words::*,
    },
};
use bad_econ_core::table::Reading;
use bad_econ_core::{
    groups::picked,
    lookup::Lookup,
    table::{At, Link, Ref, Unique},
};
use bad_econ_domain::{
    Economy, Good, HousingState,
    codes::word_codes,
    demography::{DAYS_PER_YEAR, DeathCause, PROBABILITY_SCALE},
    legislation::{CARE_MINUTES_PER_HEAD, HEALTH_MORTALITY_EFFECT},
};
use bad_econ_world::kinds::good_word;
use bad_econ_world::{
    configuration::{EconomyConfig, HouseholdMembers},
    policy::POLICY_SCALE,
    purses::Means,
    stock::stock_with_transit,
    tables::{Actor, ActorRow, ActorView, Actors, Ages, Profiles, Residence, ResidenceRow},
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

#[derive(CubeType)]
pub(super) struct Bereavement {
    pub workers: u32,
    pub lost: u32,
    pub murdered: u32,
}

#[cube]
impl Bereavement {
    pub fn leave_union(&self, household: &mut ActorRow, draw: u32) {
        let members = min(household.union_members().extract(LOW_WORD), self.workers);
        let murdered = min(self.murdered, members);
        let workers = self.workers - murdered;
        let others = min(max(self.lost, murdered) - murdered, workers);
        let remaining = members - murdered;
        let gone = picked(draw, others, remaining, workers);
        household.set_union_members(ticks(remaining - gone, 0));
    }
}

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
pub(super) fn consumed_food(household: &ActorView, control: &mut [u32]) -> u32 {
    let need = household.food_need();
    let shortage = household.shortage();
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
    divide_fixed(times32(annual_ppm, 1_000_000), DAYS_PER_YEAR)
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

const SAVED_DAYS: u32 = 90;

#[derive(CubeType)]
pub(super) struct Upkeep {
    cost: Ticks,
    income: Ticks,
}

#[cube]
impl Upkeep {
    pub(super) fn of(
        config: &EconomyConfig,
        actors: &Actors,
        household: &ActorView,
        food: u32,
    ) -> Upkeep {
        let days = comptime!(SAVED_DAYS);
        let plots = household.land_plots().extract(LOW_WORD);
        let bread = stock_with_transit(household, good_word(Good::Bread)).value;
        let flour = minimum(
            times32(food, days),
            stock_with_transit(household, good_word(Good::Flour)).value,
        );
        let baked = select(
            HomeKitchen::available(config, household),
            HomeKitchen::of(config, household).bread_from_flour(flour),
            zero(),
        );
        let reserves = divide_fixed(plus(minimum(bread, times32(food, days)), baked).value, days);
        let purchased = positive(ticks(food, 0), reserves);
        let food_cost = times(purchased, max(household.food_price().extract(LOW_WORD), 1)).value;
        Upkeep {
            cost: plus(
                food_cost,
                times32(
                    select(plots > 0, 0, rent::current_quote(config, actors, household)),
                    consumers(config, household),
                ),
            )
            .value,
            income: divide_fixed(household.income_forecast(), POLICY_SCALE),
        }
    }

    fn covered(&self, cash: Ticks) -> bool {
        let savings = divide_fixed(cash, comptime!(SAVED_DAYS));
        !lt(plus(self.income, savings).value, self.cost)
    }

    pub(super) fn savings_needed(&self, income_per_mille: u32) -> Ticks {
        let income = ratio(self.income, income_per_mille, POLICY_SCALE).value;
        times(positive(self.cost, income), comptime!(SAVED_DAYS).runtime()).value
    }
}

#[cube]
pub(super) fn family_support(
    config: &EconomyConfig,
    actors: &Actors,
    household: &ActorView,
    food: u32,
) -> Code<FamilySupport> {
    let mut support = code_word::<FamilySupport>(FamilySupport::Secure);
    if comptime!(config.economy == Economy::Industrial) {
        support = select(
            Upkeep::of(config, actors, household, food).covered(household.cash()),
            support,
            code_word::<FamilySupport>(FamilySupport::Unfunded),
        );
        let arrears = household.rent_arrears();
        let housing = household.code::<HousingState>();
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
pub(super) fn medical_care(household: &ActorView) -> u32 {
    let full = times32(
        CARE_MINUTES_PER_HEAD,
        max(household.living_members().extract(LOW_WORD), 1),
    );
    let cover = minimum(
        bounded_product_ratio(household.medical_care(), ticks(POLICY_SCALE, 0), full),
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
    let mut risk = zero();
    if severity > 0 {
        let base = ratio_fixed(times32(daily_ppm, 1_000_000), severity, reference).value;
        let duration = ratio_fixed(base, severity, reference).value;
        risk = ratio_fixed(duration, vulnerability, POLICY_SCALE).value;
    }
    risk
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

#[derive(CubeType)]
pub(super) struct HouseholdDay<'a> {
    config: &'a EconomyConfig,
    actors: &'a Actors,
    row: ActorRow,
    residents: &'a Residents,
    residence: ResidenceRow,
    policy: &'a PolicyTables,
    means: &'a Means,
    day: u32,
    household: u32,
    members: MemberSpan,
}

#[cube]
impl<'a> HouseholdDay<'a> {
    pub fn new(homes: &'a Homes, row: ActorRow) -> Self {
        let household = row.id().row();
        HouseholdDay::<'a> {
            config: &homes.config,
            actors: &homes.actors,
            residents: &homes.residents,
            residence: homes
                .residences
                .claim(Unique::<Residence>::assume(Ref::<Residence>::new(
                    household,
                ))),
            policy: &homes.policy,
            means: &homes.means,
            day: homes.clock.day(),
            household,
            members: MemberSpan::of(&homes.residences, household),
            row,
        }
    }

    fn profile(&mut self, #[comptime] labor: LaborRecords) -> HouseholdProfile {
        let config = self.config;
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
        if comptime!(self.policy.population.model == PopulationModel::Cohorts) {
            profile.living = self.row.living_members().extract(LOW_WORD);
            for band in 0..AGE_BANDS {
                profile.demand +=
                    u64::cast_from(self.row.ages(At::<Ages>::new(band)).extract(LOW_WORD))
                        * u64::cast_from(self.policy.food(band));
            }
            profile.demand *= u64::cast_from(config.household_need);
            profile.workers =
                super::cohorts::CohortWorkforce::of(&self.row.view(), &self.policy.parameters)
                    .total();
            profile.shortest_day = daily_capacity(config, self.row.fatigue().extract(LOW_WORD));
            profile.household_time = profile.workers * profile.shortest_day;
            profile.household_work = profile.workers * working_capacity(profile.shortest_day);
            profile.worker = select(profile.workers > 0, self.household, NO_WORKER);
            profile.workers = select(profile.shortest_day > 0, profile.workers, 0);
        }
        for offset in 0..self.members.count {
            let index = self.members.start
                + (offset + self.day % max(self.members.count, 1)) % max(self.members.count, 1);
            if comptime!(labor == LaborRecords::Cleared) {
                let mut worker = member(self.residents, index);
                worker.set_employer(Link::<Actor>::none());
                worker.set_work(0);
            }
            let person = self.residents.live(Ref::<Resident>::new(index));
            if person.cause() == LIVING {
                let age = person.age();
                profile.living += 1;
                profile.pensioners += u32::cast_from(age >= self.policy.parameters.retirement_age);
                profile.demand +=
                    u64::cast_from(self.policy.food(band(age)) * config.household_need);
                let eligible = self.policy.parameters.is_working_age(age);
                let capacity = daily_capacity(config, person.fatigue());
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

    pub fn observe(&mut self) {
        let config = self.config;
        self.residence.set_birth(0);
        self.row.set_split_person(ticks(0, 0));
        let profile = self.profile(LaborRecords::Cleared);
        self.row.set_living_members(ticks(profile.living, 0));
        self.row
            .set_heating_need(ticks(profile.living * config.heating_per_person, 0));
        self.row.set_heating_served(ticks(0, 0));
        self.row.set_worker(ticks(profile.worker, 0));
        if comptime!(self.policy.population.model == PopulationModel::Individuals) {
            self.row.set_seniors(ticks(profile.pensioners, 0));
        }
        let mut workers = u32::cast_from(profile.available > 0);
        let mut capacity = profile.available;
        if comptime!(config.household_members == HouseholdMembers::Multiple) {
            workers = profile.workers;
            capacity = profile.shortest_day;
        }
        let officers = officers_in_post(config, &self.row.view(), workers);
        let practice = practice_day(config, capacity);
        let duty = officers * practice;
        let work = working_capacity(capacity);
        let available = capacity * (workers - officers);
        self.row.set_medical_officers(ticks(officers, 0));
        if comptime!(config.household_members == HouseholdMembers::Multiple) {
            self.row.set_eligible_workers(ticks(workers - officers, 0));
        }
        let moving = self.row.move_due().extract(LOW_WORD) > 0;
        self.row
            .set_medical_minutes(ticks(select(moving, 0, duty), 0));
        self.row
            .set_household_budget(ticks(select(moving, 0, profile.household_time), 0));
        self.row.set_time(ticks(select(moving, 0, available), 0));
        self.row.set_home_time(ticks(
            select(
                moving,
                0,
                profile.household_work - work * workers + officers * (work - practice),
            ),
            0,
        ));
        self.plan_nutrition(
            profile.living,
            quotient_up(profile.demand, WIDE_SCALE) as u32,
        );
        let gross = self.row.gross_income();
        self.row.set_opening_gross_income(gross);
    }

    pub fn plan_diet(&mut self) {
        let config = self.config;
        let profile = self.profile(LaborRecords::Kept);
        self.plan_food(profile.living, profile.living * config.household_need);
    }

    pub fn require_food(&mut self) {
        let config = self.config;
        let profile = self.profile(LaborRecords::Kept);
        let work = self.row.hours().extract(LOW_WORD)
            + self.row.medical_minutes().extract(LOW_WORD)
            + self.row.cartage_minutes().extract(LOW_WORD)
            + self.row.home_minutes().extract(LOW_WORD);
        let additional = quotient(
            u64::cast_from(work)
                * u64::cast_from(self.policy.parameters.work_food)
                * u64::cast_from(config.household_need),
            WORK_DAY,
        );
        let total = profile.demand
            + additional
            + u64::cast_from(self.row.food_fraction().extract(LOW_WORD));
        self.plan_nutrition(profile.living, quotient(total, WIDE_SCALE) as u32);
        self.row
            .set_food_fraction(ticks(remainder(total, WIDE_SCALE) as u32, 0));
    }

    fn plan_nutrition(&mut self, members: u32, minimum: u32) {
        let config = self.config;
        self.plan_food(members, minimum);
        self.row.set_nutrition_need(ticks(
            config
                .food
                .rationed(members * config.household_need, minimum),
            0,
        ));
    }

    fn plan_food(&mut self, members: u32, minimum: u32) {
        let household = self.row.view();
        let target = BreadDemand {
            gross_income: wages_earned(&household),
            daily_savings: divide(
                household.cash(),
                HomeKitchen::budget_days(self.config, &household, self.day),
            ),
            expected_income: household.income_forecast(),
            minimum,
            members,
            price: household.food_price().extract(LOW_WORD),
            fortune: self.means.look(&household),
        }
        .target(self.config);
        self.row.set_food_need(ticks(target, 0));
    }

    pub fn age_people(
        &mut self,
        control: &mut [u32],
        profiles: &Profiles<Reading>,
        samples: &Lookup<Fates>,
    ) {
        let config = self.config;
        let mut living = self.profile(LaborRecords::Kept).living;
        let consumed = consumed_food(&self.row.view(), control);
        let need = self.row.nutrition_need().extract(LOW_WORD);
        let deficit = deficit_per_mille(need, consumed);
        let freezing_need = freezing_need(config, self.row.living_members().extract(LOW_WORD));
        let served = self.row.heating_served().extract(LOW_WORD);
        let cold_deficit = deficit_per_mille(freezing_need, served);
        let mut supported_births = zero();
        if self.policy.parameters.births > 0 {
            let infant_food = config.food.rationed(
                config.household_need,
                (self.policy.food(comptime!(AgeBand::Infant as u32)) * config.household_need)
                    .div_ceil(POLICY_SCALE),
            );
            let support = family_support(config, self.actors, &self.row.view(), need + infant_food);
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
        let selected = self.row.worker().extract(LOW_WORD);
        let employer = self.row.employer().extract(LOW_WORD);
        let minutes = self.row.hours().extract(LOW_WORD);
        let practice = self.row.medical_minutes().extract(LOW_WORD);
        let research = self.row.research_minutes().extract(LOW_WORD);
        let mut officers = self.row.medical_officers().extract(LOW_WORD);
        let home = self.row.home_minutes().extract(LOW_WORD);
        let mut home_remaining = home;
        let mut cartage_remaining = self.row.cartage_minutes().extract(LOW_WORD);
        let mut paid_workers = self.row.employed().extract(LOW_WORD);
        let shift = minutes / max(paid_workers, 1);
        let mut delegate = zero();
        let mut marked = self.row.marked_workers().extract(LOW_WORD);
        let mut bereavement = Bereavement {
            workers: 0,
            lost: 0,
            murdered: 0,
        };
        for offset in 0..self.members.count {
            let first = select(selected == NO_WORKER, self.members.start, selected + 1);
            let index = self.members.start
                + (first - self.members.start + offset) % max(self.members.count, 1);
            let mut person = member(self.residents, index);
            if person.cause() == LIVING {
                let age = person.age();
                let group = band(age);
                let mut work = select(index == selected, minutes, 0);
                let eligible = self.policy.parameters.is_working_age(age);
                let capacity = daily_capacity(config, person.fatigue());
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
                let prior = person.famine_exposure();
                let exposure = famine_exposure(prior, deficit, self.policy.parameters.recovery);
                person.set_famine_exposure(exposure);
                let cold_exposure = cold_exposure(
                    person.cold_exposure(),
                    cold_deficit,
                    self.policy.parameters.recovery,
                );
                person.set_cold_exposure(cold_exposure);
                person.set_employer(Link::<Actor>::stored(select(work > 0, employer, 0)));
                person.set_work(duties + home_work + cartage);
                let background = ratio_fixed(
                    rate(self.policy.background(group)),
                    medical_care(&self.row.view()),
                    POLICY_SCALE,
                )
                .value;
                let mut occupational = zero();
                if employer > 0 && work > 0 {
                    occupational = self.policy.workplace_risk(
                        profiles,
                        &self.actors.at(Ref::<Actor>::new(employer - 1)),
                        work,
                        person.fatigue(),
                    );
                }
                if medical > 0 {
                    let medical_risk = self.policy.medical_risk(medical, person.fatigue());
                    occupational = plus(occupational, medical_risk).value;
                }
                if home_work > 0 {
                    let household_risk = self.policy.household_risk(home_work, person.fatigue());
                    occupational = plus(occupational, household_risk).value;
                }
                if cartage > 0 {
                    occupational = plus(
                        occupational,
                        self.policy.cartage_risk(cartage, person.fatigue()),
                    )
                    .value;
                }
                let famine = famine_risk(
                    exposure,
                    self.policy.parameters.famine,
                    self.policy.vulnerability(group),
                );
                let draw = fine_fate(samples, index, DEATH_DRAW);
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
                bereavement.workers += u32::cast_from(eligible);
                bereavement.murdered += u32::cast_from(killed);
                let cause = select(
                    killed,
                    code_word::<DeathCause>(DeathCause::Violence),
                    natural,
                );
                person.set_cause(cause);
                bereavement.lost += u32::cast_from(eligible && cause != LIVING);
                officers = select(index == selected && cause > 0, 0, officers);
                living -= u32::cast_from(cause > 0);
                if comptime!(config.household_members == HouseholdMembers::Multiple)
                    && eligible
                    && cause == LIVING
                {
                    delegate = person.identity();
                }
                let independent = age >= ADULTHOOD
                    && age < comptime!(INDEPENDENCE_END)
                    && index != selected
                    && cause == LIVING;
                if independent
                    && (self.day + person.identity().extract(LOW_WORD))
                        .is_multiple_of(DAYS_PER_YEAR)
                    && living > 1
                {
                    self.row.set_split_person(person.identity());
                }
                person.set_death_day(select(cause > 0, self.day + 1, 0));
                person.set_age(age + 1);
                let fatigue = config.fatigue.exerted(person.fatigue(), person.work());
                person.set_fatigue(fatigue);
                let cooldown = person.birth_cooldown();
                person.set_birth_cooldown(max(cooldown, 1) - 1);
                let fertile = age >= ADULTHOOD
                    && age < comptime!(FERTILITY_END)
                    && person.sex() == 0
                    && cooldown == 0
                    && cause == LIVING;
                let birth_draw = fine_fate(samples, index, BIRTH_DRAW);
                let fertility = select(
                    comptime!(config.economy == Economy::Industrial)
                        && max(exposure, cold_exposure) > 0,
                    zero(),
                    supported_births,
                );
                if fertile && lt(birth_draw, fertility) && self.residence.birth() == 0 {
                    self.residence
                        .set_birth(1 + u32::cast_from(fate(samples, index, TWIN_DRAW) >= 0.5));
                    person.set_birth_cooldown(self.policy.parameters.spacing);
                }
            }
        }
        if comptime!(config.household_members == HouseholdMembers::Multiple) {
            self.row.set_cohort_delegate(delegate);
            let draw = mix(self.row.id().row() ^ mix(self.day ^ mix(config.checkout_seed)));
            bereavement.leave_union(&mut self.row, draw);
        }
        self.row.set_medical_officers(ticks(officers, 0));
        self.row.set_living_members(ticks(living, 0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_core::{system, table, testing::run_cases};

    #[table]
    pub struct Peril {
        annual: u32,
        minutes: u32,
        condition: u32,
        safety: u32,
        fatigue: u32,
        method: u32,
        high: u32,
        low: u32,
        risk: Ticks,
        draw: Ticks,
        daily: Ticks,
    }

    #[system(over = Peril)]
    fn assess_peril(mut peril: PerilRow) {
        let annual = peril.annual();
        let risk = OccupationalExposure {
            minutes: peril.minutes(),
            condition: peril.condition(),
            safety: peril.safety(),
            fatigue: peril.fatigue(),
            method: peril.method(),
        }
        .risk(annual, 144_000);
        let draw = probability_draw(
            (peril.high() >> 8) as f32 / 16777216.0,
            (peril.low() >> 8) as f32 / 16777216.0,
        );
        peril.set_risk(risk);
        peril.set_draw(draw);
        peril.set_daily(rate(annual));
    }

    #[table]
    pub struct Hunger {
        prior: u32,
        deficit: u32,
        vulnerability: u32,
        draw: u32,
        exposure: u32,
        risk: Ticks,
        cause: u32,
    }

    #[system(over = Hunger)]
    fn suffer_hunger(mut hunger: HungerRow) {
        let exposure = famine_exposure(hunger.prior(), hunger.deficit(), 500);
        let risk = famine_risk(exposure, 20_000, hunger.vulnerability());
        let cause = MortalityRisks {
            background: ticks(10, 0),
            occupational: ticks(20, 0),
            famine: ticks(30, 0),
            cold: zero(),
        }
        .cause(ticks(hunger.draw(), 0));
        hunger.set_exposure(exposure);
        hunger.set_risk(risk);
        hunger.set_cause(cause);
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
        let hungers = run_cases::<Hunger, _>(
            &device,
            cases,
            |hungers, row, [prior, deficit, vulnerability, draw]| {
                hungers.set_prior(row, prior);
                hungers.set_deficit(row, deficit);
                hungers.set_vulnerability(row, vulnerability);
                hungers.set_draw(row, draw);
            },
            suffer_hunger,
        )?;
        let risk = |row: usize| hungers.risk(row);
        assert_eq!(
            std::array::from_fn(|row| hungers.exposure(row)),
            [0, 29_500, 30_250, 31_000, 61_000, 31_000, 365_000, 0]
        );
        assert_eq!(risk(0), 0);
        assert_eq!(risk(7), 0);
        assert!(risk(1) < risk(2));
        assert!(risk(2) < risk(3));
        assert!(risk(3) < risk(4));
        assert_eq!(risk(5), risk(3) * 2);
        assert_eq!(
            std::array::from_fn(|row| hungers.cause(row)),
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
        let perils = run_cases::<Peril, _>(
            &device,
            cases,
            |perils,
             row,
             [
                annual,
                minutes,
                condition,
                safety,
                fatigue,
                method,
                high,
                low,
            ]| {
                perils.set_annual(row, annual);
                perils.set_minutes(row, minutes);
                perils.set_condition(row, condition);
                perils.set_safety(row, safety);
                perils.set_fatigue(row, fatigue);
                perils.set_method(row, method);
                perils.set_high(row, high);
                perils.set_low(row, low);
            },
            assess_peril,
        )?;
        let risk = |row: usize| perils.risk(row);
        assert_eq!(risk(0), 0);
        assert_eq!(risk(1), 100 * 1_000_000 / 144_000);
        assert!(risk(1) > 0);
        assert!(risk(3) > risk(2));
        assert!(risk(4) > risk(2));
        assert!(risk(5) < risk(2));
        assert!(risk(6) > risk(2));
        assert!(risk(7) > risk(2));
        assert!(risk(8) > risk(2));
        for (row, [annual, .., high, low]) in cases.into_iter().enumerate() {
            let random = (u64::from(high >> 8) << 24) | u64::from(low >> 8);
            let expected = (u128::from(random) * u128::from(PROBABILITY_SCALE)) >> 48;
            assert_eq!(u128::from(perils.draw(row)), expected);
            let expected_rate = u128::from(annual) * 1_000_000 / u128::from(DAYS_PER_YEAR);
            assert_eq!(
                u128::from(perils.daily(row)),
                expected_rate,
                "annual rate {annual}"
            );
        }
        Ok(())
    }
}
