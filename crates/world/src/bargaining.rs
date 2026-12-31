use crate::{configuration::EconomyConfig, policy::MAXIMUM_WAGE};
use bad_econ_core::fault;
use bad_econ_core::model::prelude::*;
use bad_econ_core::parameters;
use bad_econ_core::storage::{codes::Code, layout::LOW_WORD, words::*};
use bad_econ_domain::{
    PAYROLL_SCALE, Statute,
    bargaining::{BargainingPolicy, REFUSAL_SCALE},
    codes::word_codes,
};

const BARGAINING_SCALE: u32 = 1000;
const UNFUNDED_REFUSAL: u32 = 42_000;
const BASE_REFUSAL: u32 = 21_000;
const MAXIMUM_COVER_MILLIDAYS: u32 = 10_500;

#[calculation]
fn ceil_ratio(value: Ticks, numerator: u32, denominator: u32) -> Ticks {
    fault::checked(CheckedTicks::ceiling_ratio(value, numerator, denominator))
}

#[calculation]
fn grid_floor(value: Ticks, quantum: u32) -> Ticks {
    fault::checked(times(divide(value, quantum), quantum))
}

#[calculation]
fn grid_ceil(value: Ticks, quantum: u32) -> Ticks {
    let ceiling = ceil_ratio(value, 1, quantum);
    fault::checked(times(ceiling, quantum))
}

#[value]
#[derive(Clone, Copy)]
struct WageBounds {
    legal: Ticks,
    gross_needed: Ticks,
    funded: Ticks,
    payable_hours: u32,
    quantum: u32,
}

#[value]
#[derive(Clone, Copy)]
struct WageQuote {
    minimum: Ticks,
    maximum: Ticks,
}

#[calculation]
impl WageBounds {
    fn quote(&self) -> WageQuote {
        let hourly = ceil_ratio(self.gross_needed, 1, self.payable_hours);
        let floor = grid_ceil(maximum(self.legal, hourly), self.quantum);
        WageQuote {
            minimum: floor,
            maximum: grid_floor(divide(self.funded, self.payable_hours), self.quantum),
        }
    }
}

#[calculation]
impl WageQuote {
    fn second_offer(&self, first: Ticks, desired: Ticks, weight: u32, quantum: u32) -> Ticks {
        let difference = minus(maximum(first, desired), minimum(first, desired));
        let upward = fault::checked(ratio(difference, weight, BARGAINING_SCALE));
        let downward = ceil_ratio(difference, weight, BARGAINING_SCALE);
        let blended = if lt(desired, first) {
            minus(first, downward)
        } else {
            fault::checked(plus(first, upward))
        };
        minimum(
            maximum(grid_floor(blended, quantum), self.minimum),
            self.maximum,
        )
    }
}

#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub enum WageSetting {
    #[default]
    Posted,
    Bargained,
}

#[parameters]
#[derive(Default)]
pub struct BargainingConfig {
    #[fixed]
    wages: WageSetting,
    legal_minimum: u32,
    quantum: u32,
    daily_cash_cost: u32,
    funded_other: u32,
    participating_adults: u32,
    normal_day_minutes: u32,
    work_cost_per_minute: u32,
    desired_wage: u32,
    mandate: u32,
    withdrawal: u32,
    alternatives: u32,
    concentration: u32,
    replacements: u32,
}
impl BargainingConfig {
    pub fn new(policy: Option<&BargainingPolicy>) -> Self {
        match policy {
            None => Self::default(),
            Some(policy) => Self {
                wages: WageSetting::Bargained,
                legal_minimum: policy.legal_minimum,
                quantum: policy.quantum,
                daily_cash_cost: policy.daily_cash_cost,
                funded_other: policy.funded_other,
                participating_adults: policy.participating_adults,
                normal_day_minutes: policy.normal_day_minutes,
                work_cost_per_minute: policy.work_cost_per_minute,
                desired_wage: policy.desired_wage,
                mandate: policy.mandate.get(),
                withdrawal: policy.withdrawal.get(),
                alternatives: policy.alternatives.get(),
                concentration: policy.concentration.get(),
                replacements: policy.replacements.get(),
            },
        }
    }
}

#[calculation]
impl BargainingConfig {
    fn weight(&self) -> u32 {
        let positive_score =
            7 * BARGAINING_SCALE + 5 * self.mandate + 4 * self.withdrawal + 3 * self.alternatives;
        let negative_score = 4 * self.concentration + 3 * self.replacements;
        max(
            BARGAINING_SCALE,
            positive_score - min(positive_score, negative_score),
        ) / 20
    }
}

#[value]
#[derive(Clone, Copy)]
pub struct NegotiationRequest {
    pub prior_gross: Ticks,
    pub household_cash: Ticks,
    pub funded_per_packet: Ticks,
    pub candidate_wage: u32,
    pub payable_minutes: u32,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NegotiationStatus {
    Unavailable = 0,
    Agreed = 1,
}
}

#[value]
#[derive(Clone, Copy)]
pub struct NegotiationQuote {
    pub wage: Ticks,
    pub status: Code<NegotiationStatus>,
}

#[value]
#[derive(Clone, Copy)]
struct NetAmount {
    whole: Ticks,
    remainder: u32,
}

#[calculation]
impl NetAmount {
    fn ratio(numerator: Ticks, denominator: u32) -> Self {
        let whole = divide(numerator, denominator);
        NetAmount {
            whole,
            remainder: minus(numerator, times(whole, denominator).value).extract(LOW_WORD),
        }
    }

    fn accrued(gross: Ticks, slope: u32, denominator: u32) -> Self {
        let units = divide(gross, PAYROLL_SCALE);
        let remainder = minus(gross, times(units, PAYROLL_SCALE).value).extract(LOW_WORD);
        let numerator = remainder * slope;
        let product = times(units, slope);
        let whole = plus(product.value, ticks(numerator / PAYROLL_SCALE, 0));
        NetAmount {
            whole: fault::checked(whole.including(product)),
            remainder: (numerator % PAYROLL_SCALE) * (denominator / PAYROLL_SCALE),
        }
    }

    fn covered_by(&self, other: &NetAmount) -> bool {
        lt(self.whole, other.whole)
            || (equal(self.whole, other.whole) && self.remainder <= other.remainder)
    }

    fn deduct(&mut self, other: &NetAmount, denominator: u32) {
        let borrow = (self.remainder < other.remainder) as u32;
        self.whole = minus(minus(self.whole, other.whole), ticks(borrow, 0));
        self.remainder = select(
            self.remainder < other.remainder,
            denominator - (other.remainder - self.remainder),
            self.remainder - other.remainder,
        );
    }

    fn gross(&self, slope: u32, denominator: u32) -> Ticks {
        let coefficient = slope * (denominator / PAYROLL_SCALE);
        let units = divide(self.whole, coefficient);
        let remainder = minus(self.whole, times(units, coefficient).value).extract(LOW_WORD);
        let numerator = plus(times32(remainder, denominator), ticks(self.remainder, 0));
        let fraction = divide(numerator.value, coefficient);
        let residual = minus(numerator.value, times(fraction, coefficient).value);
        let product = times(units, denominator);
        let sum = plus(product.value, fraction);
        let result = plus(sum.value, ticks((!equal(residual, zero())) as u32, 0));
        fault::checked(
            result
                .including(numerator)
                .including(product)
                .including(sum),
        )
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IncomeSearch {
    Pending = 0,
    Resolved = 1,
}
}

#[calculation]
fn required_gross(
    prior: Ticks,
    mut need: NetAmount,
    denominator: u32,
    config: &EconomyConfig,
) -> Ticks {
    let mut result = zero();
    let mut lower = zero();
    let mut rate = config.tax_base_rate;
    let charge = config.employee_charge;
    let mut status = Code::<IncomeSearch>::of(IncomeSearch::Pending);
    for bracket in const { 0..config.tax_brackets.len() } {
        let bracket = config.tax_brackets.index(bracket);
        let upper = ticks(bracket.low, bracket.high);
        let start = maximum(prior, lower);
        if status.is(IncomeSearch::Pending) && lt(start, upper) {
            let span = minus(upper, start);
            let slope = PAYROLL_SCALE - rate - charge;
            let available = NetAmount::accrued(span, slope, denominator);
            let mut used = span;
            if need.covered_by(&available) {
                used = need.gross(slope, denominator);
                status.set(IncomeSearch::Resolved);
            }
            if status.is(IncomeSearch::Pending) {
                need.deduct(&available, denominator);
            }
            result = fault::checked(plus(result, used));
        }
        lower = upper;
        rate = bracket.rate;
    }
    if status.is(IncomeSearch::Pending) {
        let remaining = need.gross(PAYROLL_SCALE - rate - charge, denominator);
        result = fault::checked(plus(result, remaining));
    }
    fault::checked(plus(prior, result));
    result
}

#[calculation]
pub fn legal_grid_rate(config: &EconomyConfig) -> u32 {
    let quantum = config.bargaining.quantum;
    ceildiv(legal_minimum(config), quantum) * quantum
}

#[calculation]
fn legal_minimum(config: &EconomyConfig) -> u32 {
    max(
        config.bargaining.legal_minimum,
        config.statutes.setting(Statute::MinimumWage),
    )
}

#[calculation]
pub fn negotiate(request: NegotiationRequest, config: &EconomyConfig) -> NegotiationQuote {
    let cash_cost = config.bargaining.daily_cash_cost;
    let mut cover = const { MAXIMUM_COVER_MILLIDAYS };
    if cash_cost > 0 {
        let bounded_cash = minimum(request.household_cash, times32(cash_cost, 11));
        let scaled = fault::checked(ratio(bounded_cash, 1000, cash_cost));
        cover = min(scaled.extract(LOW_WORD), MAXIMUM_COVER_MILLIDAYS);
    }
    let base = cash_cost - min(cash_cost, config.bargaining.funded_other);
    let refusal = select(cash_cost == 0, UNFUNDED_REFUSAL, BASE_REFUSAL + 2 * cover);
    let denominator = REFUSAL_SCALE
        * config.bargaining.participating_adults
        * config.bargaining.normal_day_minutes;
    let rate_numerator = times32(base, refusal);
    let rate = NetAmount::ratio(rate_numerator, denominator);
    let displayed = plus(
        rate.whole,
        ticks(
            ((rate.remainder > 0) as u32) + config.bargaining.work_cost_per_minute,
            0,
        ),
    );
    let numerator = times(rate_numerator, request.payable_minutes);
    let mut payment = NetAmount::ratio(numerator.value, denominator);
    let required = plus(
        payment.whole,
        times32(
            config.bargaining.work_cost_per_minute,
            request.payable_minutes,
        ),
    );
    payment.whole = fault::checked(required.including(displayed).including(numerator));
    let gross = required_gross(request.prior_gross, payment, denominator, config);
    let mut quote = WageBounds {
        legal: ticks(legal_minimum(config), 0),
        gross_needed: gross,
        funded: request.funded_per_packet,
        payable_hours: request.payable_minutes,
        quantum: config.bargaining.quantum,
    }
    .quote();
    let quantum = config.bargaining.quantum;
    quote.maximum = minimum(quote.maximum, ticks(MAXIMUM_WAGE / quantum * quantum, 0));
    let weight = config.bargaining.weight();
    let desired = maximum(
        quote.minimum,
        ticks(
            select(
                config.bargaining.desired_wage == 0,
                request.candidate_wage,
                config.bargaining.desired_wage,
            ),
            0,
        ),
    );
    let available = !lt(quote.maximum, quote.minimum);
    let wage = if available {
        quote.second_offer(ticks(request.candidate_wage, 0), desired, weight, quantum)
    } else {
        zero()
    };
    let status = Code::<NegotiationStatus>::select(
        available,
        Code::<NegotiationStatus>::of(NegotiationStatus::Agreed),
        Code::<NegotiationStatus>::of(NegotiationStatus::Unavailable),
    );
    NegotiationQuote { wage, status }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        configuration::{Configured, TaxBracket},
        world::{Opening, World},
    };
    use anyhow::Result;
    use bad_econ_core::Device;
    use bad_econ_core::{model, table, world::TableStore};

    #[derive(Debug)]
    struct IncomeCase {
        prior: u64,
        whole: u64,
        remainder: u32,
        denominator: u32,
    }

    #[table]
    pub struct Income {
        prior: Ticks,
        whole: Ticks,
        remainder: u32,
        denominator: u32,
        gross: Ticks,
    }

    #[model]
    fn gross_up(income: &mut Income, config: EconomyConfig) {
        let need = NetAmount {
            whole: income.whole,
            remainder: income.remainder,
        };
        let gross = required_gross(income.prior, need, income.denominator, &config);
        income.gross = gross;
    }

    struct TaxFixture {
        thresholds: [u64; 4],
        rates: [u32; 5],
        employee_charge: u32,
    }
    impl TaxFixture {
        fn numerator(&self, gross: u64) -> u128 {
            let base = u128::from(gross) * u128::from(1000 - self.rates[0] - self.employee_charge);
            self.thresholds.iter().zip(self.rates.windows(2)).fold(
                base as i128,
                |net, (threshold, rates)| {
                    net - i128::from(gross.saturating_sub(*threshold))
                        * (i128::from(rates[1]) - i128::from(rates[0]))
                },
            ) as u128
        }

        fn world(&self, device: &Device) -> Result<World> {
            let scenario =
                bad_econ_domain::Scenario::baseline(1, 42, bad_econ_domain::Experiment::Baseline)?;
            let state = scenario.initial()?;
            let mut config = Configured::new(device, &scenario, &state);
            config.config.tax_base_rate = self.rates[0];
            config.config.employee_charge = self.employee_charge;
            config.config.tax_brackets = self
                .thresholds
                .iter()
                .zip(&self.rates[1..])
                .map(|(&threshold, &rate)| TaxBracket {
                    low: threshold as u32,
                    high: (threshold >> 32) as u32,
                    rate,
                })
                .collect();
            World::new(
                device,
                Opening {
                    scenario,
                    capacity: state.actors.len(),
                    state,
                    config,
                    balances: Vec::new(),
                },
            )
        }

        fn expected(&self, case: &IncomeCase) -> u64 {
            let denominator = u128::from(case.denominator);
            let required =
                (u128::from(case.whole) * denominator + u128::from(case.remainder)) * 1000;
            (0..=1000)
                .find(|gross| {
                    (self.numerator(case.prior + gross) - self.numerator(case.prior)) * denominator
                        >= required
                })
                .expect("fixture target has an affordable result")
        }
    }

    #[test]
    fn exact_bracket_and_fraction_inversion_on_gpu() -> Result<()> {
        let device = bad_econ_core::testing::device(64)?;
        let fixture = TaxFixture {
            thresholds: [100, 500, u64::from(u32::MAX) + 100, u64::MAX - 1000],
            rates: [100, 300, 200, 900, 100],
            employee_charge: 50,
        };
        let priors = (0..=110)
            .chain(490..=510)
            .chain([
                u64::from(u32::MAX) + 90,
                u64::from(u32::MAX) + 100,
                u64::MAX - 1010,
                u64::MAX - 1000,
            ])
            .collect::<Vec<_>>();
        let mut cases = Vec::new();
        for prior in priors {
            for whole in 0..=25u64 {
                for denominator in [1000, 35_000, 4_294_955_000u32] {
                    for remainder in [0, denominator / 3, denominator - 1] {
                        cases.push(IncomeCase {
                            prior,
                            whole,
                            remainder,
                            denominator,
                        });
                    }
                }
            }
        }
        let incomes =
            TableStore::filled::<Income, IncomeMirror, _>(&device, &cases, |incomes, row, case| {
                incomes.set_prior(row, case.prior);
                incomes.set_whole(row, case.whole);
                incomes.set_remainder(row, case.remainder);
                incomes.set_denominator(row, case.denominator);
            });
        let world = fixture.world(&device)?;
        world.beside([incomes.clone()]).play().run(gross_up);
        let incomes = IncomeMirror::from(incomes.download(&device)?);
        world.check()?;
        for (row, case) in cases.iter().enumerate() {
            assert_eq!(incomes.gross(row), fixture.expected(case), "{case:?}");
        }
        Ok(())
    }

    struct WageCase {
        legal: u64,
        gross: u64,
        funded: u64,
        hours: u32,
        quantum: u32,
    }

    #[table]
    pub struct Wage {
        legal: Ticks,
        gross: Ticks,
        funded: Ticks,
        hours: u32,
        quantum: u32,
        minimum: Ticks,
        maximum: Ticks,
    }

    #[model]
    fn quote_wage(wage: &mut Wage) {
        let quote = WageBounds {
            legal: wage.legal,
            gross_needed: wage.gross,
            funded: wage.funded,
            payable_hours: wage.hours,
            quantum: wage.quantum,
        }
        .quote();
        wage.minimum = quote.minimum;
        wage.maximum = quote.maximum;
    }

    #[test]
    fn wage_caps_divide_funding_by_payable_minutes_without_overflow_on_gpu() -> Result<()> {
        let device = bad_econ_core::testing::device(64)?;
        let cases = [
            WageCase {
                legal: 10,
                gross: 1000,
                funded: 100_000,
                hours: 480,
                quantum: 5,
            },
            WageCase {
                legal: 0,
                gross: 0,
                funded: 1_000_000_000_000,
                hours: 5_000_000,
                quantum: 1,
            },
            WageCase {
                legal: 0,
                gross: 0,
                funded: u64::MAX,
                hours: u32::MAX,
                quantum: 1,
            },
        ];
        let table =
            TableStore::filled::<Wage, WageMirror, _>(&device, &cases, |wages, row, case| {
                wages.set_legal(row, case.legal);
                wages.set_gross(row, case.gross);
                wages.set_funded(row, case.funded);
                wages.set_hours(row, case.hours);
                wages.set_quantum(row, case.quantum);
            });
        let world = bad_econ_core::world::World::holding(&device, [table]);
        world.play().run(quote_wage);
        world.check()?;
        let wages = world.read::<Wage>()?;
        for (row, case) in cases.iter().enumerate() {
            let hours = u64::from(case.hours);
            let quantum = u64::from(case.quantum);
            let hourly = case.gross.div_ceil(hours);
            assert_eq!(
                wages.minimum(row),
                case.legal.max(hourly).div_ceil(quantum) * quantum
            );
            assert_eq!(wages.maximum(row), case.funded / hours / quantum * quantum);
        }
        Ok(())
    }
}
