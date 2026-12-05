use crate::domain::PAYROLL_SCALE;
use crate::simulation::economy::configuration::EconomyConfig;
use crate::simulation::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::*,
    words::*,
};
use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
struct ScaledAmount {
    whole: Ticks,
    remainder: u32,
}

#[cube]
impl ScaledAmount {
    fn new(amount: Ticks, rate: u32, control: &[Atomic<u32>]) -> Self {
        let whole = ratio(amount, rate, PAYROLL_SCALE);
        whole.faults.record(control);
        let units = divide(amount, PAYROLL_SCALE);
        let remaining = minus(amount, times(units, PAYROLL_SCALE).value);
        ScaledAmount {
            whole: whole.value,
            remainder: remaining.extract(LOW_WORD) * rate % PAYROLL_SCALE,
        }
    }

    fn add(&mut self, other: ScaledAmount, control: &[Atomic<u32>]) {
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

#[cube]
impl PayrollAccrual {
    pub fn new(
        gross: Ticks,
        members: u32,
        config: &EconomyConfig,
        control: &[Atomic<u32>],
    ) -> Self {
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
        let retained = plus(tax.whole, charge.whole);
        let withheld = plus(retained.value, reserve);
        retained.faults.union(withheld.faults).record(control);
        if lt(gross, withheld.value) {
            KernelFaults::new(comptime!(FaultFlags::PAYROLL_MISMATCH)).record(control);
        }
        PayrollAccrual {
            net: minus(gross, withheld.value),
            tax: tax.whole,
            charge: charge.whole,
            reserve,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::economy::configuration::{Configuration, EconomySettings, TaxBracket};
    use crate::simulation::storage::tiles::Words;
    use crate::simulation::system::{
        AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling,
    };
    use crate::simulation::{
        economy::policy::{KernelStarts, proposed_starts},
        storage::flags::{CONTROL_WORDS, FAULT_WORD},
    };
    use anyhow::Result;

    #[derive(CubeType, CubeLaunch)]
    struct TeachingInput {
        gross: Box<[u32]>,
        output: Box<[u32]>,
        config: EconomySettings,
        control: Box<[Atomic<u32>]>,
    }

    #[derive(CubeType)]
    struct TeachingTiles {
        gross: Words,
        output: Words,
        config: EconomyConfig,
        control: Box<[Atomic<u32>]>,
    }

    #[cube]
    impl TeachingTiles {
        fn of(input: TeachingInput) -> TeachingTiles {
            TeachingTiles {
                gross: Words::buffer(&input.gross),
                output: Words::buffer(&input.output),
                config: EconomyConfig::of(input.config),
                control: input.control,
            }
        }
    }

    struct TeachingCases;

    #[cube]
    impl Kernel for TeachingCases {
        type Input = TeachingInput;

        fn execute(input: TeachingInput, space: &Partitioning) {
            let mut input = TeachingTiles::of(input);
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    teaching_cases(
                        &input.gross,
                        &mut input.output,
                        &input.config,
                        &input.control,
                        &members,
                    );
                }
            }
        }
    }

    #[cube]
    fn teaching_cases(
        gross: &Words,
        output: &mut Words,
        config: &EconomyConfig,
        control: &[Atomic<u32>],
        members: &Members,
    ) {
        let id = members.item;
        if id < gross.len() / TICK_WORDS as u32 {
            store(
                output,
                id as u32,
                PayrollAccrual::new(read_ticks(gross, id as u32), 1, config, control).net,
            );
        }
        if id == 0 {
            let starts = proposed_starts(
                KernelStarts {
                    coverage: 4,
                    demand: ticks(10, 0),
                    finished: ticks(20, 0),
                    pipeline: ticks(5, 0),
                },
                control,
            );
            store(output, 3, starts);
        }
    }

    #[test]
    fn lean_payroll_and_proposed_starts_teaching_values_on_gpu() -> Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let scenario =
            crate::domain::Scenario::baseline(1, 42, crate::domain::Experiment::Baseline)?;
        let mut config = Configuration::new(&device, &scenario, &scenario.initial()?);
        config.tax_base_rate = 100;
        config.employee_charge = 50;
        config.tax_brackets = vec![TaxBracket {
            low: 10_000,
            high: 0,
            rate: 300,
        }];
        let gross = device.tensor(&[8000, 0, 10_000, 0, 11_080, 0]);
        let output = device.empty(4 * TICK_WORDS);
        let control = device.tensor(&[0; CONTROL_WORDS]);
        TeachingCases::launch_tiled(
            &device,
            Tiling::whole(ITEMS, device.workgroup as usize, device.workgroup),
            |_| TeachingInputLaunch {
                gross: gross.buffer_arg(),
                output: output.buffer_arg(),
                config: config.launch(),
                control: control.buffer_arg(),
            },
        );
        let actual = device.read(&output)?;
        assert_eq!(actual, [6800, 0, 8500, 0, 9202, 0, 15, 0]);
        assert_eq!(actual[4] - actual[0], 2402);
        assert_eq!(device.read(&control)?[FAULT_WORD], 0);
        Ok(())
    }
}
