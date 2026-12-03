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
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(mask: u32) -> SetBits {
        SetBits { mask }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn any(&self) -> bool {
        self.mask != 0
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn next(&mut self) -> u32 {
        let bit = self.mask.trailing_zeros();
        self.mask &= self.mask - 1;
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::system::AsBufferArg;

    #[cube(launch)]
    fn probe_bits(input: &[u32], output: &mut [u32]) {
        let index = ABSOLUTE_POS;
        if index < input.len() {
            let value = input[index];
            let base = index * 5;
            output[base] = next_power_of_two(value);
            let key = pack_pair(value, index as u32);
            output[base + 1] = pair_high(key);
            output[base + 2] = pair_low(key);
            let mut bits = SetBits::new(value);
            let mut sum = 0u32;
            let mut count = 0u32;
            while bits.any() {
                sum += bits.next();
                count += 1;
            }
            output[base + 3] = sum;
            output[base + 4] = count;
        }
    }

    #[test]
    fn bit_helpers_match_host_integer_operations_on_gpu() -> anyhow::Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let values = [0u32, 1, 2, 3, 5, 64, 65, 0x8000_0000, 0x0f0f_0f0f];
        let output = device.empty(values.len() * 5);
        probe_bits::launch(
            &device.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(values.len() as u32),
            device.tensor(&values).into_buffer_arg(),
            output.buffer_arg(),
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
