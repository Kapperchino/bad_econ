use cubecl::prelude::*;

#[cube]
pub fn next_power_of_two(count: u32) -> u32 {
    1u32 << (32 - (max(count, 1) - 1).leading_zeros())
}

#[cube]
pub fn pack_pair(high: u32, low: u32) -> u64 {
    (u64::cast_from(high) << 32) | u64::cast_from(low)
}

#[cube]
pub fn pair_high(key: u64) -> u32 {
    u32::cast_from(key >> 32)
}

#[cube]
pub fn pair_low(key: u64) -> u32 {
    u32::cast_from(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::batch::{self, RecordTiles};
    use crate::storage::tiles::{Row, RowMut};
    use crate::{
        system,
        system::{Config, Partitioning, RECORD, RECORD_WORD},
    };

    #[system(raw)]
    fn bits_probe(probe: Config<RecordTiles>, space: &Partitioning) {
        let mut probe = probe.value;
        let records = probe.records.tile(space);
        let output = probe.output.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(RECORD) as u32;
                if index < probe.count {
                    let value = Row::of(&records.at(&unit), RECORD_WORD).number(0usize);
                    let mut result = RowMut::of(output.at(&unit));
                    result.set_number(0usize, next_power_of_two(value));
                    let key = pack_pair(value, index);
                    result.set_number(1usize, pair_high(key));
                    result.set_number(2usize, pair_low(key));
                }
            }
        }
    }

    #[test]
    fn bit_helpers_match_host_integer_operations_on_gpu() -> anyhow::Result<()> {
        let device = crate::testing::device(64)?;
        let values = [0u32, 1, 2, 3, 5, 64, 65, 0x8000_0000, 0x0f0f_0f0f];
        let expected = values
            .iter()
            .enumerate()
            .map(|(index, &value)| [value.max(1).next_power_of_two(), value, index as u32])
            .collect::<Vec<_>>();
        assert_eq!(
            batch::records::<_, [u32; 3], u32>(&device, bits_probe, &values)?,
            expected
        );
        Ok(())
    }
}
