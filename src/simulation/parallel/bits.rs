use cubecl::prelude::*;

#[cube]
pub(in crate::simulation) fn next_power_of_two(count: u32) -> u32 {
    1u32 << (32 - (max(count, 1) - 1).leading_zeros())
}

#[cube]
pub(in crate::simulation) fn pack_pair(high: u32, low: u32) -> u64 {
    (u64::cast_from(high) << 32) | u64::cast_from(low)
}

#[cube]
pub(in crate::simulation) fn pair_high(key: u64) -> u32 {
    u32::cast_from(key >> 32)
}

#[cube]
pub(in crate::simulation) fn pair_low(key: u64) -> u32 {
    u32::cast_from(key)
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation) struct SetBits {
    mask: u32,
}

#[cube]
impl SetBits {
    pub fn new(mask: u32) -> SetBits {
        SetBits { mask }
    }

    pub fn any(&self) -> bool {
        self.mask != 0
    }

    pub fn next(&mut self) -> u32 {
        let bit = self.mask.trailing_zeros();
        self.mask &= self.mask - 1;
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::storage::tiles::{Row, RowMut};
    use crate::simulation::system::{Kernel, Partitioning, System, Tiling};
    use cubecl::tile::{Dimension, TileTensor};

    const VALUE: Dimension = Dimension(2);
    const VALUE_WORD: Dimension = Dimension(3);
    const RESULT_WORD: Dimension = Dimension(4);
    const RESULT_WORDS: usize = 5;

    #[derive(CubeType, CubeLaunch)]
    struct BitsTiles {
        values: TileTensor<'static>,
        output: TileTensor<'static>,
        count: u32,
    }

    struct BitsProbe;

    #[cube]
    impl Kernel for BitsProbe {
        type Input = BitsTiles;

        fn execute(mut probe: BitsTiles, space: &Partitioning) {
            let values = probe.values.tile(space);
            let output = probe.output.tile_mut(space);
            for group in space {
                for unit in &group {
                    let index = unit.origin(VALUE) as u32;
                    if index < probe.count {
                        let value = Row::of(&values.at(&unit), VALUE_WORD).number(0usize);
                        let mut result = RowMut::of(output.at(&unit));
                        result.set_number(0usize, next_power_of_two(value));
                        let key = pack_pair(value, index);
                        result.set_number(1usize, pair_high(key));
                        result.set_number(2usize, pair_low(key));
                        let mut bits = SetBits::new(value);
                        let mut sum = 0u32;
                        let mut count = 0u32;
                        while bits.any() {
                            sum += bits.next();
                            count += 1;
                        }
                        result.set_number(3usize, sum);
                        result.set_number(4usize, count);
                    }
                }
            }
        }
    }

    #[test]
    fn bit_helpers_match_host_integer_operations_on_gpu() -> anyhow::Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let values = [0u32, 1, 2, 3, 5, 64, 65, 0x8000_0000, 0x0f0f_0f0f];
        let output = device.empty(values.len() * 5);
        let input = device.tensor(&values);
        BitsProbe::launch_tiled(
            &device,
            Tiling::over(VALUE, values.len(), device.workgroup)
                .axis(VALUE_WORD, 1)
                .axis(RESULT_WORD, RESULT_WORDS),
            |binder| BitsTilesLaunch {
                values: binder.bind(&input, &[VALUE, VALUE_WORD], &[values.len(), 1]),
                output: binder.bind(
                    &output,
                    &[VALUE, RESULT_WORD],
                    &[values.len(), RESULT_WORDS],
                ),
                count: values.len() as u32,
            },
        );
        let expected = values
            .iter()
            .enumerate()
            .flat_map(|(index, &value)| {
                let bits = (0..32).filter(|bit| value & (1 << bit) != 0);
                [
                    value.max(1).next_power_of_two(),
                    value,
                    index as u32,
                    bits.clone().sum::<u32>(),
                    bits.count() as u32,
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(device.read(&output)?, expected);
        Ok(())
    }
}
