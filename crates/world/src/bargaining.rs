use crate::{configuration::EconomyConfig, policy::MAXIMUM_WAGE};
use bad_econ_compute::storage::{codes::Code, flags::KernelFaults, layout::LOW_WORD, words::*};
use bad_econ_core::parameters;
use bad_econ_domain::{
    PAYROLL_SCALE, Statute,
    bargaining::{BargainingPolicy, REFUSAL_SCALE},
    codes::word_codes,
};
use cubecl::prelude::*;

const BARGAINING_SCALE: u32 = 1000;
const UNFUNDED_REFUSAL: u32 = 42_000;
const BASE_REFUSAL: u32 = 21_000;
const MAXIMUM_COVER_MILLIDAYS: u32 = 10_500;

#[cube]
fn ceil_ratio(value: Ticks, numerator: u32, denominator: u32, faults: &mut KernelFaults) -> Ticks {
    CheckedTicks::ceiling_ratio(value, numerator, denominator).accumulate(faults)
}

#[cube]
fn grid_floor(value: Ticks, quantum: u32, faults: &mut KernelFaults) -> Ticks {
    times(divide(value, quantum), quantum).accumulate(faults)
}

#[cube]
fn grid_ceil(value: Ticks, quantum: u32, faults: &mut KernelFaults) -> Ticks {
    let ceiling = ceil_ratio(value, 1, quantum, faults);
    times(ceiling, quantum).accumulate(faults)
}

#[derive(CubeType, Clone, Copy)]
struct KernelWageBounds {
    legal: Ticks,
    gross_needed: Ticks,
    funded: Ticks,
    payable_hours: u32,
    quantum: u32,
}

#[derive(CubeType, Clone, Copy)]
struct WageQuote {
    minimum: Ticks,
    maximum: Ticks,
}

#[cube]
impl KernelWageBounds {
    fn quote(&self, faults: &mut KernelFaults) -> WageQuote {
        let hourly = ceil_ratio(self.gross_needed, 1, self.payable_hours, faults);
        let floor = grid_ceil(maximum(self.legal, hourly), self.quantum, faults);
        WageQuote {
            minimum: floor,
            maximum: grid_floor(
                divide(self.funded, self.payable_hours),
                self.quantum,
                faults,
            ),
        }
    }
}

#[cube]
impl WageQuote {
    fn second_offer(
        &self,
        first: Ticks,
        desired: Ticks,
        weight: u32,
        quantum: u32,
        faults: &mut KernelFaults,
    ) -> Ticks {
        let difference = minus(maximum(first, desired), minimum(first, desired));
        let upward = ratio(difference, weight, BARGAINING_SCALE).accumulate(faults);
        let downward = ceil_ratio(difference, weight, BARGAINING_SCALE, faults);
        let rising = plus(first, upward);
        faults.insert(KernelFaults::when(!lt(desired, first), rising.faults));
        let blended = select(lt(desired, first), minus(first, downward), rising.value);
        minimum(
            maximum(grid_floor(blended, quantum, faults), self.minimum),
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
    #[cube(comptime)]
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

#[cube]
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

#[derive(CubeType, Clone, Copy)]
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

#[derive(CubeType, Clone, Copy)]
pub struct NegotiationQuote {
    pub wage: Ticks,
    pub status: Code<NegotiationStatus>,
}

#[derive(CubeType, Clone, Copy)]
struct NetAmount {
    whole: Ticks,
    remainder: u32,
}

#[cube]
impl NetAmount {
    fn ratio(numerator: Ticks, denominator: u32) -> Self {
        let whole = divide(numerator, denominator);
        NetAmount {
            whole,
            remainder: minus(numerator, times(whole, denominator).value).extract(LOW_WORD),
        }
    }

    fn accrued(gross: Ticks, slope: u32, denominator: u32, control: &mut [u32]) -> Self {
        let units = divide(gross, PAYROLL_SCALE);
        let remainder = minus(gross, times(units, PAYROLL_SCALE).value).extract(LOW_WORD);
        let numerator = remainder * slope;
        let product = times(units, slope);
        let whole = plus(product.value, ticks(numerator / PAYROLL_SCALE, 0));
        product.faults.union(whole.faults).record(control);
        NetAmount {
            whole: whole.value,
            remainder: (numerator % PAYROLL_SCALE) * (denominator / PAYROLL_SCALE),
        }
    }

    fn covered_by(&self, other: &NetAmount) -> bool {
        lt(self.whole, other.whole)
            || (equal(self.whole, other.whole) && self.remainder <= other.remainder)
    }

    fn deduct(&mut self, other: &NetAmount, denominator: u32) {
        let borrow = u32::cast_from(self.remainder < other.remainder);
        self.whole = minus(minus(self.whole, other.whole), ticks(borrow, 0));
        self.remainder = select(
            self.remainder < other.remainder,
            denominator - (other.remainder - self.remainder),
            self.remainder - other.remainder,
        );
    }

    fn gross(&self, slope: u32, denominator: u32, control: &mut [u32]) -> Ticks {
        let coefficient = slope * (denominator / PAYROLL_SCALE);
        let units = divide(self.whole, coefficient);
        let remainder = minus(self.whole, times(units, coefficient).value).extract(LOW_WORD);
        let numerator = plus(times32(remainder, denominator), ticks(self.remainder, 0));
        let fraction = divide(numerator.value, coefficient);
        let residual = minus(numerator.value, times(fraction, coefficient).value);
        let product = times(units, denominator);
        let sum = plus(product.value, fraction);
        let result = plus(
            sum.value,
            ticks(u32::cast_from(!equal(residual, zero())), 0),
        );
        numerator
            .faults
            .union(product.faults)
            .union(sum.faults)
            .union(result.faults)
            .record(control);
        result.value
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IncomeSearch {
    Pending = 0,
    Resolved = 1,
}
}

#[cube]
fn required_gross(
    prior: Ticks,
    mut need: NetAmount,
    denominator: u32,
    config: &EconomyConfig,
    control: &mut [u32],
) -> Ticks {
    let mut result = zero();
    let mut lower = zero();
    let mut rate = config.tax_base_rate;
    let charge = config.employee_charge;
    let mut status = Code::<IncomeSearch>::of(IncomeSearch::Pending);
    #[unroll]
    for bracket in 0..config.tax_brackets.len() {
        let bracket = config.tax_brackets.index(bracket);
        let upper = ticks(bracket.low, bracket.high);
        let start = maximum(prior, lower);
        if status.is(IncomeSearch::Pending) && lt(start, upper) {
            let span = minus(upper, start);
            let slope = PAYROLL_SCALE - rate - charge;
            let available = NetAmount::accrued(span, slope, denominator, control);
            let mut used = span;
            if need.covered_by(&available) {
                used = need.gross(slope, denominator, control);
                status.set(IncomeSearch::Resolved);
            }
            if status.is(IncomeSearch::Pending) {
                need.deduct(&available, denominator);
            }
            result = plus(result, used).record(control);
        }
        lower = upper;
        rate = bracket.rate;
    }
    if status.is(IncomeSearch::Pending) {
        let remaining = need.gross(PAYROLL_SCALE - rate - charge, denominator, control);
        result = plus(result, remaining).record(control);
    }
    plus(prior, result).faults.record(control);
    result
}

#[cube]
pub fn legal_grid_rate(config: &EconomyConfig) -> u32 {
    let quantum = config.bargaining.quantum;
    ceildiv(legal_minimum(config), quantum) * quantum
}

#[cube]
fn legal_minimum(config: &EconomyConfig) -> u32 {
    max(
        config.bargaining.legal_minimum,
        config.statutes.setting(Statute::MinimumWage),
    )
}

#[cube]
pub fn negotiate(
    request: NegotiationRequest,
    config: &EconomyConfig,
    control: &mut [u32],
) -> NegotiationQuote {
    let cash_cost = config.bargaining.daily_cash_cost;
    let mut cover = u32::new(comptime!(MAXIMUM_COVER_MILLIDAYS as i64));
    if cash_cost > 0 {
        let bounded_cash = minimum(request.household_cash, times32(cash_cost, 11));
        let scaled = ratio(bounded_cash, 1000, cash_cost).record(control);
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
            u32::cast_from(rate.remainder > 0) + config.bargaining.work_cost_per_minute,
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
    displayed
        .faults
        .union(numerator.faults)
        .union(required.faults)
        .record(control);
    payment.whole = required.value;
    let gross = required_gross(request.prior_gross, payment, denominator, config, control);
    let mut faults = KernelFaults::none();
    let mut quote = KernelWageBounds {
        legal: ticks(legal_minimum(config), 0),
        gross_needed: gross,
        funded: request.funded_per_packet,
        payable_hours: request.payable_minutes,
        quantum: config.bargaining.quantum,
    }
    .quote(&mut faults);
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
    let mut offer_faults = KernelFaults::none();
    let offer = quote.second_offer(
        ticks(request.candidate_wage, 0),
        desired,
        weight,
        quantum,
        &mut offer_faults,
    );
    faults.insert(KernelFaults::when(available, offer_faults));
    faults.record(control);
    let wage = select(available, offer, zero());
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
        host::Control,
        world::{Opening, World},
    };
    use anyhow::Result;
    use bad_econ_compute::{Device, storage::flags::FaultFlags};
    use bad_econ_core::{system, table, testing::run_cases, world::TableStore};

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

    #[system(over = Income)]
    fn gross_up(mut income: IncomeRow, config: EconomyConfig, mut control: Control) {
        let need = NetAmount {
            whole: income.whole(),
            remainder: income.remainder(),
        };
        let gross = required_gross(
            income.prior(),
            need,
            income.denominator(),
            &config,
            &mut control.words,
        );
        income.set_gross(gross);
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
            let mut config =
                Configured::new(device, &scenario, &state, &crate::transport::NoTransport);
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
        let device = bad_econ_compute::testing::device(64)?;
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
        faults: u32,
    }

    #[system(over = Wage)]
    fn quote_wage(mut wage: WageRow) {
        let mut faults = KernelFaults::none();
        let quote = KernelWageBounds {
            legal: wage.legal(),
            gross_needed: wage.gross(),
            funded: wage.funded(),
            payable_hours: wage.hours(),
            quantum: wage.quantum(),
        }
        .quote(&mut faults);
        wage.set_minimum(quote.minimum);
        wage.set_maximum(quote.maximum);
        wage.set_faults(faults.bits());
    }

    #[test]
    fn wage_caps_divide_funding_by_payable_minutes_without_overflow_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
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
        let wages = run_cases::<Wage, _>(
            &device,
            &cases,
            |wages, row, case| {
                wages.set_legal(row, case.legal);
                wages.set_gross(row, case.gross);
                wages.set_funded(row, case.funded);
                wages.set_hours(row, case.hours);
                wages.set_quantum(row, case.quantum);
            },
            quote_wage,
        )?;
        for (row, case) in cases.iter().enumerate() {
            let hours = u64::from(case.hours);
            let quantum = u64::from(case.quantum);
            let hourly = case.gross.div_ceil(hours);
            assert_eq!(
                wages.minimum(row),
                case.legal.max(hourly).div_ceil(quantum) * quantum
            );
            assert_eq!(wages.maximum(row), case.funded / hours / quantum * quantum);
            assert_eq!(wages.faults(row), FaultFlags::empty().bits());
        }
        Ok(())
    }
}
