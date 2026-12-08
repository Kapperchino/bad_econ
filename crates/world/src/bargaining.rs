use crate::{configuration::EconomyConfig, policy::MAXIMUM_WAGE};
use bad_econ_compute::storage::{codes::Code, flags::KernelFaults, layout::LOW_WORD, words::*};
use bad_econ_domain::{
    PAYROLL_SCALE,
    bargaining::{BargainingPolicy, REFUSAL_SCALE},
    codes::word_codes,
};
use cubecl::prelude::*;

const BARGAINING_SCALE: u32 = 1000;
const UNFUNDED_REFUSAL: u32 = 42_000;
const BASE_REFUSAL: u32 = 21_000;
const MAXIMUM_COVER_MILLIDAYS: u32 = 10_500;

#[cube]
fn kept(checked: CheckedTicks, faults: &mut KernelFaults) -> Ticks {
    faults.insert(checked.faults);
    checked.value
}

#[cube]
fn ceil_ratio(value: Ticks, numerator: u32, denominator: u32, faults: &mut KernelFaults) -> Ticks {
    kept(
        CheckedTicks::ceiling_ratio(value, numerator, denominator),
        faults,
    )
}

#[cube]
fn grid_floor(value: Ticks, quantum: u32, faults: &mut KernelFaults) -> Ticks {
    kept(times(divide(value, quantum), quantum), faults)
}

#[cube]
fn grid_ceil(value: Ticks, quantum: u32, faults: &mut KernelFaults) -> Ticks {
    let ceiling = ceil_ratio(value, 1, quantum, faults);
    kept(times(ceiling, quantum), faults)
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
        let upward = kept(ratio(difference, weight, BARGAINING_SCALE), faults);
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

#[derive(CubeType, CubeLaunch, Clone, Copy, Default)]
pub struct BargainingConfig {
    #[cube(comptime)]
    pub wages: WageSetting,
    pub legal_minimum: u32,
    pub quantum: u32,
    pub daily_cash_cost: u32,
    pub funded_other: u32,
    pub participating_adults: u32,
    pub normal_day_minutes: u32,
    pub work_cost_per_minute: u32,
    pub desired_wage: u32,
    pub mandate: u32,
    pub withdrawal: u32,
    pub alternatives: u32,
    pub concentration: u32,
    pub replacements: u32,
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
    pub fn launch(self) -> BargainingConfigLaunch {
        BargainingConfigLaunch {
            wages: self.wages,
            legal_minimum: self.legal_minimum,
            quantum: self.quantum,
            daily_cash_cost: self.daily_cash_cost,
            funded_other: self.funded_other,
            participating_adults: self.participating_adults,
            normal_day_minutes: self.normal_day_minutes,
            work_cost_per_minute: self.work_cost_per_minute,
            desired_wage: self.desired_wage,
            mandate: self.mandate,
            withdrawal: self.withdrawal,
            alternatives: self.alternatives,
            concentration: self.concentration,
            replacements: self.replacements,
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
            let sum = plus(result, used);
            sum.faults.record(control);
            result = sum.value;
        }
        lower = upper;
        rate = bracket.rate;
    }
    if status.is(IncomeSearch::Pending) {
        let remaining = need.gross(PAYROLL_SCALE - rate - charge, denominator, control);
        let sum = plus(result, remaining);
        sum.faults.record(control);
        result = sum.value;
    }
    plus(prior, result).faults.record(control);
    result
}

#[cube]
pub fn legal_grid_rate(config: &EconomyConfig) -> u32 {
    let quantum = config.bargaining.quantum;
    ceildiv(config.bargaining.legal_minimum, quantum) * quantum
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
        let scaled = ratio(bounded_cash, 1000, cash_cost);
        scaled.faults.record(control);
        cover = min(scaled.value.extract(LOW_WORD), MAXIMUM_COVER_MILLIDAYS);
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
        legal: ticks(config.bargaining.legal_minimum, 0),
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
    use crate::configuration::{Configuration, TaxBracket};
    use anyhow::Result;
    use bad_econ_compute::storage::layout::TICK_WORDS;
    use bad_econ_compute::storage::rows::{RecordView, word_layout};
    use bad_econ_compute::storage::tiles::Words;
    use bad_econ_compute::system::{
        AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling,
    };
    use bad_econ_compute::{Device, gpu::control::ControlBuffer, storage::flags::FaultFlags};
    use bad_econ_domain::ledger::TickLayout;

    word_layout!(#[derive(Debug)] struct IncomeCase {
        prior: TickLayout => PRIOR,
        whole: TickLayout => WHOLE,
        remainder: u32 => REMAINDER,
        denominator: u32 => DENOMINATOR,
    });

    #[derive(CubeType, CubeLaunch)]
    struct IncomeProbeInput {
        input: Words,
        output: Words,
        config: EconomyConfig,
        control: Box<[u32]>,
    }

    struct IncomeProbe;

    #[cube]
    impl Kernel for IncomeProbe {
        type Input = IncomeProbeInput;

        fn execute(mut probe: IncomeProbeInput, space: &Partitioning) {
            let cases = probe.input.len() as usize / IncomeCase::WORDS;
            for group in space {
                for unit in &group {
                    let id = Members::of(space, &unit).item as usize;
                    if id < cases {
                        let case = RecordView::at(&probe.input, id * IncomeCase::WORDS);
                        let prior = case.amount(IncomeCase::PRIOR);
                        let need = NetAmount {
                            whole: case.amount(IncomeCase::WHOLE),
                            remainder: case.number(IncomeCase::REMAINDER),
                        };
                        let gross = required_gross(
                            prior,
                            need,
                            case.number(IncomeCase::DENOMINATOR),
                            &probe.config,
                            &mut probe.control,
                        );
                        probe.output.set_amount((id * TICK_WORDS) as u32, gross);
                    }
                }
            }
        }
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

        fn configuration(&self, device: &Device) -> Result<Configuration> {
            let scenario =
                bad_econ_domain::Scenario::baseline(1, 42, bad_econ_domain::Experiment::Baseline)?;
            let mut config = Configuration::new(
                device,
                &scenario,
                &scenario.initial()?,
                &crate::transport::NoTransport,
            );
            config.tax_base_rate = self.rates[0];
            config.employee_charge = self.employee_charge;
            config.tax_brackets = self
                .thresholds
                .iter()
                .zip(&self.rates[1..])
                .map(|(&threshold, &rate)| TaxBracket {
                    low: threshold as u32,
                    high: (threshold >> 32) as u32,
                    rate,
                })
                .collect();
            Ok(config)
        }

        fn expected(&self, case: &IncomeCase) -> u64 {
            let prior = u64::from(case.prior);
            let denominator = u128::from(case.denominator);
            let required = (u128::from(u64::from(case.whole)) * denominator
                + u128::from(case.remainder))
                * 1000;
            (0..=1000)
                .find(|gross| {
                    (self.numerator(prior + gross) - self.numerator(prior)) * denominator
                        >= required
                })
                .expect("fixture target has an affordable result")
        }
    }

    fn check(device: Device) -> Result<()> {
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
                            prior: prior.into(),
                            whole: whole.into(),
                            remainder,
                            denominator,
                        });
                    }
                }
            }
        }
        let input = device.tensor(bytemuck::cast_slice(&cases));
        let output = device.empty(cases.len() * 2);
        let config = fixture.configuration(&device)?;
        let control = ControlBuffer::new(&device);
        IncomeProbe::launch_tiled(
            &device,
            Tiling::whole(ITEMS, cases.len(), device.workgroup()),
            |_| IncomeProbeInputLaunch {
                input: input.buffer_arg(),
                output: output.buffer_arg(),
                config: config.launch(),
                control: control.tensor().buffer_arg(),
            },
        );
        let actual = device.read(&output)?;
        assert_eq!(control.read(&device)?.fault_flags()?, FaultFlags::empty());
        for (case, words) in cases.iter().zip(actual.chunks_exact(2)) {
            let value = u64::from(words[0]) | (u64::from(words[1]) << 32);
            assert_eq!(value, fixture.expected(case), "{case:?}");
        }
        Ok(())
    }

    #[test]
    fn exact_bracket_and_fraction_inversion_on_gpu() -> Result<()> {
        check(bad_econ_compute::testing::device(64)?)
    }

    word_layout!(#[derive(Debug)] struct WageCase {
        legal: TickLayout => LEGAL,
        gross: TickLayout => GROSS,
        funded: TickLayout => FUNDED,
        hours: u32 => HOURS,
        quantum: u32 => QUANTUM,
    });

    #[derive(CubeType, CubeLaunch)]
    struct WageProbeInput {
        input: Words,
        output: Words,
        control: Box<[u32]>,
    }

    struct WageProbe;

    #[cube]
    impl Kernel for WageProbe {
        type Input = WageProbeInput;

        fn execute(mut probe: WageProbeInput, space: &Partitioning) {
            let cases = probe.input.len() as usize / WageCase::WORDS;
            for group in space {
                for unit in &group {
                    let id = Members::of(space, &unit).item as usize;
                    if id < cases {
                        let case = RecordView::at(&probe.input, id * WageCase::WORDS);
                        let mut faults = KernelFaults::none();
                        let quote = KernelWageBounds {
                            legal: case.amount(WageCase::LEGAL),
                            gross_needed: case.amount(WageCase::GROSS),
                            funded: case.amount(WageCase::FUNDED),
                            payable_hours: case.number(WageCase::HOURS),
                            quantum: case.number(WageCase::QUANTUM),
                        }
                        .quote(&mut faults);
                        faults.record(&mut probe.control);
                        probe
                            .output
                            .set_amount((id * 2 * TICK_WORDS) as u32, quote.minimum);
                        probe
                            .output
                            .set_amount(((id * 2 + 1) * TICK_WORDS) as u32, quote.maximum);
                    }
                }
            }
        }
    }

    #[test]
    fn wage_caps_divide_funding_by_payable_minutes_without_overflow_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let cases = [
            WageCase {
                legal: 10.into(),
                gross: 1000.into(),
                funded: 100_000.into(),
                hours: 480,
                quantum: 5,
            },
            WageCase {
                legal: 0.into(),
                gross: 0.into(),
                funded: 1_000_000_000_000.into(),
                hours: 5_000_000,
                quantum: 1,
            },
            WageCase {
                legal: 0.into(),
                gross: 0.into(),
                funded: u64::MAX.into(),
                hours: u32::MAX,
                quantum: 1,
            },
        ];
        let input = device.tensor(bytemuck::cast_slice(&cases));
        let output = device.empty(cases.len() * 2 * TICK_WORDS);
        let control = ControlBuffer::new(&device);
        WageProbe::launch_tiled(
            &device,
            Tiling::whole(ITEMS, cases.len(), device.workgroup()),
            |_| WageProbeInputLaunch {
                input: input.buffer_arg(),
                output: output.buffer_arg(),
                control: control.tensor().buffer_arg(),
            },
        );
        let quotes = device
            .read(&output)?
            .chunks_exact(TICK_WORDS)
            .map(|words| u64::from(words[0]) | (u64::from(words[1]) << 32))
            .collect::<Vec<_>>();
        let expected = cases
            .iter()
            .flat_map(|case| {
                let hours = u64::from(case.hours);
                let quantum = u64::from(case.quantum);
                let hourly = u64::from(case.gross).div_ceil(hours);
                [
                    u64::from(case.legal).max(hourly).div_ceil(quantum) * quantum,
                    u64::from(case.funded) / hours / quantum * quantum,
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(quotes, expected);
        assert_eq!(control.read(&device)?.fault_flags()?, FaultFlags::empty());
        Ok(())
    }
}
