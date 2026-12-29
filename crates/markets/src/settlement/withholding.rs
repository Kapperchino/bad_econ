use crate::configuration::EconomyConfig;
use bad_econ_compute::storage::{layout::*, words::*};
use bad_econ_core::proven;
use bad_econ_domain::PAYROLL_SCALE;
use cubecl::prelude::*;

const _: () = {
    assert!(PAYROLL_SCALE > 0);
    let largest_remainder = PAYROLL_SCALE as u64 - 1;
    assert!(largest_remainder * largest_remainder <= u32::MAX as u64);
    assert!(2 * largest_remainder <= u32::MAX as u64);
    assert!((2 * largest_remainder).div_ceil(PAYROLL_SCALE as u64) <= 2);
};

#[derive(CubeType, Clone, Copy)]
struct ScaledAmount {
    whole: Ticks,
    remainder: u32,
}

#[cube]
impl ScaledAmount {
    fn new(amount: Ticks, rate: u32, control: &mut [u32]) -> Self {
        let whole = ratio(amount, rate, PAYROLL_SCALE);
        whole.faults.record(control);
        let units = divide(amount, PAYROLL_SCALE);
        let remaining = minus(amount, times(units, PAYROLL_SCALE).value);
        ScaledAmount {
            whole: whole.value,
            remainder: remaining.extract(LOW_WORD) * rate % PAYROLL_SCALE,
        }
    }

    fn add(&mut self, other: ScaledAmount, control: &mut [u32]) {
        let fraction = self.remainder + other.remainder;
        let sum = plus(self.whole, other.whole);
        let carried = plus(sum.value, ticks(fraction / PAYROLL_SCALE, 0));
        sum.faults.union(carried.faults).record(control);
        self.whole = carried.value;
        self.remainder = fraction % PAYROLL_SCALE;
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct PayrollAccrual {
    pub net: Ticks,
    pub tax: Ticks,
    pub charge: Ticks,
    pub reserve: Ticks,
}

#[proven(
    gross == result.net + result.tax + result.charge + result.reserve,
    result.net <= gross,
    result.tax == tax,
    result.charge == charge,
    result.reserve == reserve
)]
fn distribute(
    gross: Ticks,
    tax: Ticks,
    charge: Ticks,
    reserve: Ticks,
    control: &mut [u32],
) -> PayrollAccrual {
    let retained = checked_add(tax, charge, control);
    let withheld = checked_add(retained, reserve, control);
    let net = checked_sub(gross, withheld, control, PAYROLL_MISMATCH);
    PayrollAccrual {
        net,
        tax,
        charge,
        reserve,
    }
}

#[cube]
impl PayrollAccrual {
    pub fn new(gross: Ticks, members: u32, config: &EconomyConfig, control: &mut [u32]) -> Self {
        let mut tax = ScaledAmount {
            whole: zero(),
            remainder: 0,
        };
        let mut lower = zero();
        let mut rate = config.tax_base_rate;
        #[unroll]
        for bracket in 0..config.tax_brackets.len() {
            let bracket = config.tax_brackets.index(bracket);
            let threshold = times(ticks(bracket.low, bracket.high), members);
            let upper = select(
                threshold.faults.is_empty(),
                threshold.value,
                ticks(u32::MAX, u32::MAX),
            );
            let taxable = positive(minimum(gross, upper), lower);
            tax.add(ScaledAmount::new(taxable, rate, control), control);
            lower = upper;
            rate = bracket.rate;
        }
        tax.add(
            ScaledAmount::new(positive(gross, lower), rate, control),
            control,
        );
        let charge = ScaledAmount::new(gross, config.employee_charge, control);
        let fractional = tax.remainder + charge.remainder;
        let reserve = ticks(ceildiv(fractional, PAYROLL_SCALE), 0);
        distribute(gross, tax.whole, charge.whole, reserve, control)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configuration::{Configured, TaxBracket};
    use crate::policy::{KernelStarts, proposed_starts};
    use anyhow::Result;
    use bad_econ_core::{system, table, world::TableStore};
    use bad_econ_world::{
        host::Control,
        world::{Opening, World},
    };

    #[table]
    pub struct Paycheck {
        gross: Ticks,
        net: Ticks,
    }

    #[table]
    pub struct Backlog {
        coverage: u32,
        demand: Ticks,
        finished: Ticks,
        pipeline: Ticks,
        starts: Ticks,
    }

    #[system(over = Paycheck)]
    fn withhold(mut paycheck: PaycheckRow, config: EconomyConfig, mut control: Control) {
        let accrual = PayrollAccrual::new(paycheck.gross(), 1, &config, &mut control.words);
        paycheck.set_net(accrual.net);
    }

    #[system(over = Backlog)]
    fn propose_starts(mut backlog: BacklogRow, mut control: Control) {
        let starts = proposed_starts(
            KernelStarts {
                coverage: backlog.coverage(),
                demand: backlog.demand(),
                finished: backlog.finished(),
                pipeline: backlog.pipeline(),
            },
            &mut control.words,
        );
        backlog.set_starts(starts);
    }

    #[test]
    fn lean_payroll_and_proposed_starts_teaching_values_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let scenario =
            bad_econ_domain::Scenario::baseline(1, 42, bad_econ_domain::Experiment::Baseline)?;
        let state = scenario.initial()?;
        let mut config = Configured::new(&device, &scenario, &state);
        config.config.tax_base_rate = 100;
        config.config.employee_charge = 50;
        config.config.tax_brackets = vec![TaxBracket {
            low: 10_000,
            high: 0,
            rate: 300,
        }];
        let paychecks = TableStore::filled::<Paycheck, PaycheckMirror, _>(
            &device,
            [8000, 10_000, 11_080],
            PaycheckMirror::set_gross,
        );
        let backlogs =
            TableStore::filled::<Backlog, BacklogMirror, _>(&device, [()], |backlogs, row, ()| {
                backlogs.set_coverage(row, 4);
                backlogs.set_demand(row, 10);
                backlogs.set_finished(row, 20);
                backlogs.set_pipeline(row, 5);
            });
        let opening = Opening {
            scenario,
            capacity: state.actors.len(),
            state,
            config,
            balances: Vec::new(),
        };
        let world = World::new(&device, opening)?;
        world
            .beside([paychecks.clone(), backlogs.clone()])
            .play()
            .run(withhold)
            .run(propose_starts);
        let paychecks = PaycheckMirror::from(paychecks.download(&device)?);
        let backlogs = BacklogMirror::from(backlogs.download(&device)?);
        assert_eq!(
            std::array::from_fn(|row| paychecks.net(row)),
            [6800, 8500, 9202]
        );
        assert_eq!(paychecks.net(2) - paychecks.net(0), 2402);
        assert_eq!(backlogs.starts(0), 15);
        world.check()
    }
}
