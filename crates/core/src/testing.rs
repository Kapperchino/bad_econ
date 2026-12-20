use crate::{
    play::Play,
    system::System,
    table::Table,
    world::{TableStore, World},
};
use anyhow::Result;
use bad_econ_compute::Device;

pub fn run_cases<T: Table, C>(
    device: &Device,
    cases: impl IntoIterator<Item = C, IntoIter: ExactSizeIterator>,
    fill: impl Fn(&mut T::Mirror, usize, C),
    rule: impl System,
) -> Result<T::Mirror> {
    let cases = TableStore::filled::<T, T::Mirror, C>(device, cases, fill);
    let world = World::holding(device, [cases]);
    Play::new(&world).run(rule);
    world.read::<T>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{system, table};
    use bad_econ_compute::testing::device;
    use cubecl::prelude::*;

    #[table]
    pub struct Division {
        dividend: u32,
        divisor: u32,
        quotient: u32,
        remainder: u32,
    }

    #[system(over = Division)]
    fn divide_case(mut division: DivisionRow) {
        let dividend = division.dividend();
        let divisor = division.divisor();
        division.set_quotient(dividend / divisor);
        division.set_remainder(dividend % divisor);
    }

    #[test]
    fn every_case_comes_back_with_its_answer_on_gpu() -> Result<()> {
        let device = device(64)?;
        for cases in [0u32, 1, 65, 300] {
            let dividend = |case: u32| case * 7919 + 13;
            let divisor = |case: u32| case % 11 + 1;
            let answers = run_cases::<Division, _>(
                &device,
                (0..cases).collect::<Vec<_>>(),
                |divisions, row, case| {
                    divisions.set_dividend(row, dividend(case));
                    divisions.set_divisor(row, divisor(case));
                },
                divide_case,
            )?;
            for (row, case) in (0..cases).enumerate() {
                assert_eq!(answers.quotient(row), dividend(case) / divisor(case));
                assert_eq!(answers.remainder(row), dividend(case) % divisor(case));
            }
        }
        Ok(())
    }
}
