use crate::domain::{Economy, HiringTerm, codes::word_codes, enterprise::EnterpriseModel};
use crate::simulation::economy::*;

#[derive(CubeType)]
pub(in crate::simulation::economy) struct ShiftBudget {
    pub cash: Ticks,
    pub pay: u32,
}

#[cube]
impl ShiftBudget {
    pub fn new(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Self {
        let config = ledger.config;
        let cash = positive(
            ledger.value(Field::BusinessOpeningCash, firm),
            rent::obligation(ledger, control, firm),
        );
        let wage = match comptime!(config.bargaining.enabled) {
            Feature::Enabled => legal_grid_rate(config),
            Feature::Disabled => ledger.number(Field::Wage, firm),
        };
        ShiftBudget {
            cash,
            pay: wage * ledger.number(Field::LaborMinutes, firm),
        }
    }
}

#[derive(CubeType)]
struct StandingJob {
    employer: u32,
    days: u32,
    active: bool,
}

word_codes! {
    #[derive(Clone, Copy)]
    enum OutsideWork {
        NewContract = 0,
        Unavailable = 1,
        Temporary = 2,
    }
}

#[cube]
impl StandingJob {
    fn load(ledger: &Ledger<'_>, worker: u32) -> Self {
        let employer = ledger.number(Field::Job, worker);
        let days = ledger.number(Field::JobDaysRemaining, worker);
        let status = ledger.code::<EnterpriseState>(assigned_row(employer));
        StandingJob {
            employer,
            days,
            active: employer > 0 && days > 0 && status.before(EnterpriseState::Liquidating),
        }
    }

    fn outside_work(&self, economy: &EconomyView<'_>, control: &mut [u32]) -> Code<OutsideWork> {
        let config = economy.ledger.config;
        let firm = assigned_row(self.employer);
        let mut work = code_word::<OutsideWork>(OutsideWork::NewContract);
        if self.active && economy.ledger.number(Field::Plan, firm) == 0 {
            let budget = ShiftBudget::new(&economy.ledger, control, firm);
            let seasonal = config.home.seasonal()
                && farming::FarmSite::new(firm, economy.actors.kind(firm).bits())
                    .is_farm(&economy.ledger);
            let funded = Code::<OutsideWork>::select(
                seasonal,
                Code::<OutsideWork>::of(OutsideWork::Temporary),
                Code::<OutsideWork>::of(OutsideWork::Unavailable),
            );
            work = select(lt(budget.cash, ticks(budget.pay, 0)), work, funded.bits());
        }
        Code::<OutsideWork>::load(work)
    }
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct LaborSearch {
    pub peer: u32,
    pub quantity: Ticks,
    pub trip: u32,
    pub vacancies: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::simulation::economy) enum LaborRound {
    Retained,
    Vacancies,
}

#[cube]
impl LaborSearch {
    pub fn new(
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        actor: u32,
        #[comptime] round: LaborRound,
    ) -> Self {
        let config = economy.ledger.config;
        let retained = match comptime!(round) {
            LaborRound::Retained => true,
            LaborRound::Vacancies => false,
        };
        let job = StandingJob::load(&economy.ledger, actor);
        let available = economy.actors.kind(actor).is_household()
            && economy.ledger.number(Field::Employed, actor) == 0
            && economy.ledger.number(Field::Time, actor) > 0;
        let rural = economy.ledger.number(Field::LandPlots, actor) > 0;
        let industrial = comptime!(config.economy == Economy::Industrial);
        let open = available
            && !retained
            && (!industrial || !rural || parameters.matching_round + 1 == MATCHING_ROUNDS as u32);
        let firm = assigned_row(job.employer);
        let vacancies = if open {
            job.outside_work(economy, control)
                .is_not(OutsideWork::Unavailable)
        } else {
            false
        };
        let mut result = LaborSearch {
            peer: no_actor(),
            quantity: zero(),
            trip: 0,
            vacancies,
        };
        if retained && available && job.active && economy.ledger.number(Field::Slots, firm) > 0 {
            let offer = search::OfferRequest::labor(economy, actor, firm)
                .evaluate(tables, economy, control, parameters);
            result.peer = select(offer.eligible, firm, result.peer);
            result.quantity = offer.quantity;
            result.trip = offer.trip;
        }
        result
    }
}

#[cube]
pub(in crate::simulation::economy) fn finish_day(
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    actor: u32,
) {
    let employer = economy.ledger.number(Field::Employer, actor);
    let job = StandingJob::load(&economy.ledger, actor);
    let living = economy.ledger.number(Field::LivingMembers, actor) > 0;
    let continuing = job.active
        && (employer == 0
            || employer == job.employer
            || job
                .outside_work(&*economy, control)
                .is(OutsideWork::Temporary));
    let mut days = select(continuing, job.days, 0);
    if employer > 0 && !continuing {
        let firm = employer - 1;
        let good = economy.actors.kind(firm).bits();
        let producer = economy
            .ledger
            .code::<EnterpriseModel>(firm)
            .is(EnterpriseModel::Producer);
        let farm_term = select(
            economy.ledger.number(Field::LandPlots, actor) > 0,
            term_days(HiringTerm::Day),
            term_days(HiringTerm::Year),
        );
        let regular_term = select(
            producer && good == good_word(Good::Coal),
            term_days(HiringTerm::Month),
            term_days(HiringTerm::Fortnight),
        );
        days = select(
            farming::FarmSite::new(firm, good).is_farm(&economy.ledger),
            farm_term,
            regular_term,
        );
    }
    let remaining = select(living, max(days, 1) - 1, 0);
    let renewal = living && continuing;
    let current = select(continuing, job.employer, employer);
    economy.ledger.set_number(
        Field::Job,
        actor,
        select(remaining > 0 || renewal, current, 0),
    );
    economy
        .ledger
        .set_number(Field::JobDaysRemaining, actor, remaining);
}

#[cube]
pub(in crate::simulation::economy) fn team(ledger: &Ledger<'_>, actor: u32) -> u32 {
    let config = ledger.config;
    match comptime!(config.cohorts) {
        Feature::Enabled => max(ledger.number(Field::EligibleWorkers, actor), 1),
        Feature::Disabled => u32::new(1),
    }
}

#[cube]
pub(in crate::simulation::economy) fn shifts(config: &EconomyConfig, quantity: Ticks) -> u32 {
    match comptime!(config.cohorts) {
        Feature::Enabled => max(quantity.extract(HIGH_WORD), 1),
        Feature::Disabled => u32::new(1),
    }
}

#[cube]
pub(in crate::simulation::economy) fn payroll_members(
    actors: &ActorTable,
    config: &EconomyConfig,
    actor: u32,
) -> u32 {
    match comptime!(config.cohorts) {
        Feature::Enabled => max(actors.capacity(actor), 1),
        Feature::Disabled => u32::new(1),
    }
}

#[cube]
fn term_days(#[comptime] term: HiringTerm) -> u32 {
    comptime!(term as u32)
}

word_codes! {
    #[derive(Clone, Copy)]
    enum WageChange {
        Hold = 0,
        Cut = 1 => CUT_WORD,
        Raise = 2 => RAISE_WORD,
    }
}

#[cube]
fn spendable_cash(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
    positive(
        ledger.value(Field::Cash, firm),
        rent::obligation(ledger, control, firm),
    )
}

#[cube]
fn standing_wage(ledger: &Ledger<'_>, firm: u32) -> u32 {
    max(
        ledger.number(Field::UncappedWage, firm),
        ledger.number(Field::Wage, firm),
    )
}

#[cube]
fn offer_wage(ledger: &mut Ledger<'_>, firm: u32, rate: u32, cap: Ticks) {
    let offered = max(minimum(ticks(rate, 0), cap).extract(LOW_WORD), MINIMUM_WAGE);
    if comptime!(ledger.config.economy == Economy::Industrial) {
        ledger.set_number(Field::UncappedWage, firm, select(offered < rate, rate, 0));
    }
    ledger.set_number(Field::Wage, firm, offered);
}

#[cube]
pub(in crate::simulation::economy) fn post_wage(
    ledger: &mut Ledger<'_>,
    control: &mut [u32],
    firm: u32,
) {
    let config = ledger.config;
    let minutes = ledger.number(Field::LaborMinutes, firm);
    if comptime!(config.economy == Economy::Industrial) && config.wage_increment > 0 && minutes > 0
    {
        let cash = spendable_cash(&*ledger, control, firm);
        let rate = standing_wage(&*ledger, firm);
        offer_wage(ledger, firm, rate, divide(cash, minutes));
    }
}

#[cube]
pub(in crate::simulation::economy) fn bid_for_vacancies(
    ledger: &mut Ledger<'_>,
    control: &mut [u32],
    firm: u32,
    good: u32,
    day: u32,
    previous_plan: u32,
    previous_vacancies: u32,
) {
    let config = ledger.config;
    let plan = ledger.number(Field::Plan, firm);
    let increment = config.wage_increment;
    if comptime!(config.economy == Economy::Industrial)
        && increment > 0
        && previous_vacancies > 0
        && plan > previous_plan - previous_vacancies
    {
        let minutes = ledger.number(Field::LaborMinutes, firm);
        let wage = min(standing_wage(&*ledger, firm) + increment, MAXIMUM_WAGE);
        let budget = ShiftBudget {
            cash: spendable_cash(&*ledger, control, firm),
            pay: wage * minutes,
        };
        let funded = farming::FarmPlan::new(&*ledger, farming::FarmSite::new(firm, good), day)
            .funded_shifts(control, &budget);
        let rise = times32(increment * minutes, plan);
        let spare = positive(
            ledger.value(Field::Cash, firm),
            ledger.value(Field::OperatingReserve, firm),
        );
        if !lt(spare, rise) && !lt(funded, ticks(plan, 0)) {
            ledger.set_number(Field::UncappedWage, firm, 0);
            ledger.set_number(Field::Wage, firm, wage);
        }
    }
}

#[allow(
    clippy::manual_is_multiple_of,
    reason = "CubeCL lowers explicit integer remainder"
)]
#[cube]
pub(in crate::simulation::economy) fn adjust_wage(
    ledger: &mut Ledger<'_>,
    control: &mut [u32],
    firm: u32,
    good: u32,
    day: u32,
    excess: Ticks,
) {
    let config = ledger.config;
    let increment = config.wage_increment;
    if increment > 0 {
        let plan = ledger.number(Field::Plan, firm);
        let industrial = comptime!(config.economy == Economy::Industrial);
        let mut cash = ledger.value(Field::Cash, firm);
        let mut cut = true;
        if comptime!(config.economy == Economy::Industrial) {
            cash = positive(cash, rent::obligation(&*ledger, control, firm));
            let seasonal_idle = plan == 0
                && config.home.seasonal()
                && farming::FarmSite::new(firm, good).is_farm(&*ledger);
            let batch = ledger.value(Field::OutputTicks, firm);
            cut = ledger.number(Field::Slots, firm) == 0
                && (day + firm) % REVIEW_DAYS == 0
                && !seasonal_idle
                && !equal(excess, zero())
                && equal(ledger.value(Field::Unfilled, firm), zero())
                && lt(ledger.value(Field::Sales, firm), batch)
                && lt(ledger.value(Field::Demand, firm), batch);
        }
        let cap = divide(
            divide(cash, ledger.number(Field::LaborMinutes, firm)),
            select(industrial, 1, max(plan, 1)),
        );
        let wage = if comptime!(config.economy == Economy::Industrial) {
            standing_wage(&*ledger, firm)
        } else {
            ledger.number(Field::Wage, firm)
        };
        let change = Code::<WageChange>::select(
            !industrial && ledger.number(Field::Slots, firm) > 0,
            Code::<WageChange>::of(WageChange::Raise),
            Code::<WageChange>::select(
                cut,
                Code::<WageChange>::of(WageChange::Cut),
                Code::<WageChange>::of(WageChange::Hold),
            ),
        );
        let offered = match change.bits() {
            WageChange::CUT_WORD => max(wage, increment + MINIMUM_WAGE) - increment,
            WageChange::RAISE_WORD => wage + increment,
            _ => wage,
        };
        let rate = min(offered, MAXIMUM_WAGE);
        offer_wage(ledger, firm, rate, cap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Checkpoint, Experiment, Market, Scenario};
    use crate::{simulation::Simulation, tests::support::device};
    use anyhow::{Context, Result};

    #[derive(Clone, Copy, Debug)]
    enum WageDecision {
        Hiring,
        Review { days_late: u32 },
    }

    #[derive(Clone, Copy, Debug)]
    struct WageCase {
        decision: WageDecision,
        good: Good,
        changes: &'static [(Field, u64)],
        wage: u32,
    }

    #[test]
    fn industrial_wage_recovers_from_a_temporary_cash_shortfall_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(24, 42, Experiment::Concentrated)?;
        let device = device(64)?;
        let mut initial = scenario.initial()?;
        let mill = initial
            .actors
            .iter()
            .position(|actor| actor.kind == crate::domain::ActorKind::Firm(Good::Steel))
            .context("generated steel mill is missing")?;
        let minutes = initial.get(Field::LaborMinutes, mill);
        let initial_cash = initial.get(Field::Cash, mill);
        let arrears = 30;
        let cash = minutes * 5
            + u64::from(scenario.config().rent.map_or(0, |rent| rent.firm_daily))
            + arrears;
        let transferred = initial_cash - cash;
        initial.set(Field::Wage, mill, 17);
        initial.set(Field::Cash, mill, cash);
        initial.set(Field::Cash, 0, initial.get(Field::Cash, 0) + transferred);
        initial.set(Field::RentArrears, mill, arrears);
        let mut sim =
            Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, device.clone())?;
        let posting =
            sim.first_round_parameters(Phase::Proposal, Market::Labor, initial.actors.len())?;
        sim.run_stage(
            EconomyStage::Local,
            initial.actors.len(),
            &posting,
            &sim.market.work.proposals,
        );
        sim.fault_check()?;
        let mut stressed = sim.download()?;
        assert_eq!(stressed.get(Field::Wage, mill), 5);
        assert_eq!(stressed.get(Field::UncappedWage, mill), 17);
        stressed.set(Field::Cash, mill, initial_cash);
        stressed.set(Field::Cash, 0, stressed.get(Field::Cash, 0) - transferred);
        stressed.set(Field::Slots, mill, 0);
        let saved = serde_json::to_vec(&Checkpoint::new(&scenario, &stressed)?)?;
        let mut restored = Simulation::from_checkpoint(serde_json::from_slice(&saved)?, device)?;
        restored.run_stage(
            EconomyStage::Local,
            initial.actors.len(),
            &posting,
            &restored.market.work.proposals,
        );
        restored.fault_check()?;
        let recovered = restored.download()?;
        assert_eq!(recovered.get(Field::Wage, mill), 17);
        assert_eq!(recovered.get(Field::UncappedWage, mill), 0);
        Ok(())
    }

    #[test]
    fn industrial_wage_reviews_respect_orders_seasons_and_saved_increments_on_gpu() -> Result<()> {
        let generated = Scenario::industrial(24, 42, Experiment::Concentrated)?;
        assert_eq!(generated.config().behavior.wage_increment, 1);
        let device = device(64)?;
        for increment in [1, 0, 3] {
            let mut config = generated.config().clone();
            config.behavior.wage_increment = increment;
            config.forecast_weight = crate::domain::PerMille::ZERO;
            let scenario = Scenario::new(config)?;
            let opening = scenario.initial()?;
            let mut sim =
                Simulation::from_checkpoint(Checkpoint::new(&scenario, &opening)?, device.clone())?;
            let funded = WageCase {
                decision: WageDecision::Hiring,
                good: Good::Steel,
                changes: &[],
                wage: 12 + increment,
            };
            let cut = WageCase {
                decision: WageDecision::Review { days_late: 0 },
                wage: 12 - increment,
                ..funded
            };
            let shortfall = WageCase {
                changes: &[
                    (Field::Plan, 0),
                    (Field::Cash, 140),
                    (Field::RentArrears, 30),
                ],
                wage: if increment == 0 { 12 } else { 5 },
                ..cut
            };
            let hiring_hold = WageCase { wage: 12, ..funded };
            let review_hold = WageCase { wage: 12, ..cut };
            let mut cases = vec![funded, cut];
            match increment {
                1 => cases.extend([
                    shortfall,
                    WageCase {
                        changes: &[(Field::Slots, 0)],
                        ..hiring_hold
                    },
                    WageCase {
                        changes: &[(Field::Steel, 10_000)],
                        ..hiring_hold
                    },
                    WageCase {
                        changes: &[(Field::Plan, 1000)],
                        ..hiring_hold
                    },
                    WageCase {
                        changes: &[(Field::OperatingReserve, 1_000_000)],
                        ..hiring_hold
                    },
                    WageCase {
                        decision: WageDecision::Review { days_late: 1 },
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Slots, 1)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Sales, 10)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Demand, 10)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Unfilled, 1)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Steel, 0)],
                        ..review_hold
                    },
                    WageCase {
                        good: Good::Flax,
                        changes: &[(Field::Plan, 0)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[
                            (Field::Slots, 1),
                            (Field::Cash, 300),
                            (Field::RentArrears, 90),
                        ],
                        wage: 10,
                        ..review_hold
                    },
                ]),
                0 => cases.push(shortfall),
                _ => (),
            }
            for case in cases {
                let mut initial = opening.clone();
                let firm = initial
                    .actors
                    .iter()
                    .position(|actor| actor.kind == crate::domain::ActorKind::Firm(case.good))
                    .context("generated wage-test firm is missing")?;
                let defaults: &[(Field, u64)] = match case.decision {
                    WageDecision::Hiring => &[
                        (Field::Slots, 1),
                        (Field::Plan, 1),
                        (Field::Cash, 1_000_000),
                        (Field::OperatingReserve, 0),
                        (Field::Steel, 0),
                        (Field::Demand, 10),
                        (Field::Iron, 1000),
                        (Field::Coal, 1000),
                    ],
                    WageDecision::Review { .. } => &[
                        (Field::Cash, 100_000),
                        (Field::Plan, 2),
                        (Field::Slots, 0),
                        (Field::Demand, 0),
                        (Field::OutputTicks, 10),
                        (Field::LaborMinutes, 20),
                        (Field::inventory(case.good), 10_000),
                    ],
                };
                initial.set(Field::Wage, firm, 12);
                for &(field, value) in defaults.iter().chain(case.changes) {
                    initial.set(field, firm, value);
                }
                let rows = initial.actors.len();
                let stride = sim.economy.config.state_stride as usize;
                let values =
                    crate::simulation::gpu::tensor::state_values(&initial.values, rows, stride);
                sim.device
                    .write(&sim.economy.state, bytemuck::cast_slice(&values));
                let params = match case.decision {
                    WageDecision::Hiring => {
                        sim.first_round_parameters(Phase::Proposal, Market::Labor, rows)?
                    }
                    WageDecision::Review { days_late } => {
                        let mut params = sim.first_round_parameters(
                            Phase::AccountsDecisions,
                            Market::Labor,
                            rows,
                        )?;
                        params.day = 330 - firm as u32 % 30 + days_late;
                        params
                    }
                };
                sim.run_stage(
                    EconomyStage::Local,
                    rows,
                    &params,
                    &sim.market.work.proposals,
                );
                sim.fault_check()?;
                let word = (Field::Wage as usize * stride + firm) * TICK_WORDS + LOW_WORD;
                assert_eq!(
                    sim.device.read_range(&sim.economy.state, word, 1)?[0],
                    case.wage,
                    "{case:?}, increment {increment}"
                );
            }
        }
        Ok(())
    }
}
