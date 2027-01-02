use super::{ScanMode, scan_prefix};
use crate::{
    storage::{tiles::Words, words::ceildiv},
    system,
    system::{Config, Members},
};
use bad_econ_compute::kernel::prelude::*;

#[derive(KernelType, KernelArgs, crate::system::shader::ShaderInput)]
pub(super) struct BlockScanInput {
    pub buffer: Words,
    pub offset: u32,
    pub count: u32,
    #[fixed]
    pub mode: ScanMode,
}

#[system(threads)]
#[shader]
pub(super) fn accumulate_blocks(input: Config<BlockScanInput>, members: Members) {
    let mut input = input.value;
    let mut words = input.buffer;
    let place = input.offset + members.item;
    let block = members.group;
    let present = members.item < input.count;
    let value = if present { words.get(place) } else { 0u32 };
    let prefix = scan_prefix(value, comptime!(input.mode), &members);
    if present {
        words.set(place, prefix.inclusive);
    }
    if members.unit == 0 && block < ceildiv(input.count, members.width) {
        words.set(input.offset + input.count + block, prefix.total);
    }
}

#[derive(KernelType, KernelArgs, crate::system::shader::ShaderInput)]
pub(super) struct FlatScanInput {
    pub buffer: Words,
    pub offset: u32,
    pub count: u32,
    pub span: u32,
    #[fixed]
    pub mode: ScanMode,
}

#[system(threads)]
#[shader]
pub(super) fn scan_flat(input: Config<FlatScanInput>, members: Members) {
    let input = input.value;
    let mut words = input.buffer;
    let chunk = ceildiv(input.count, members.width);
    let start = min(members.unit * chunk, input.count);
    let end = min(start + chunk, input.count);
    let mut total = 0u32;
    for index in start..end {
        total += words.get(input.offset + index);
    }
    let prefix = scan_prefix(total, comptime!(input.mode), &members);
    let mut running = prefix.inclusive - total;
    for index in start..end {
        running += words.get(input.offset + index);
        words.set(input.offset + index, running);
    }
    sync_storage();
    sync_group();
    let mut level = input.offset;
    let mut count = input.count;
    let mut stride = 1u32;
    while count > 1 {
        let blocks = ceildiv(count, input.span);
        let totals = level + count;
        stride *= input.span;
        let mut block = members.unit;
        while block < blocks {
            let last = min((block + 1) * stride, input.count) - 1;
            words.set(totals + block, words.get(input.offset + last));
            block += members.width;
        }
        level = totals;
        count = blocks;
    }
}

#[derive(KernelType, KernelArgs)]
pub(super) struct BlockOffsetInput {
    pub buffer: Words,
    pub offset: u32,
    pub count: u32,
}

#[system(threads)]
pub(super) fn carry_block_totals(input: Config<BlockOffsetInput>, members: Members) {
    let mut input = input.value;
    let place = input.offset + members.item;
    let block = members.group;
    if members.item < input.count && block > 0 {
        let preceding = input.buffer.get(input.offset + input.count + block - 1);
        input.buffer.set(place, input.buffer.get(place) + preceding);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuBuffer;
    use crate::{
        system::AsBufferArg,
        testing::{compare_shaders, device},
    };
    use anyhow::Result;

    #[test]
    fn naga_word_scans_match_general_shaders_in_both_modes_on_gpu() -> Result<()> {
        for width in [32u32, 64, 128, 256] {
            let device = device(width)?;
            let count = width * 3 - 9;
            let offset = 5u32;
            let values = (0..offset + count + 12)
                .map(|index| u32::MAX.wrapping_sub(index * 37))
                .collect::<Vec<_>>();
            for mode in [ScanMode::Shared, ScanMode::new(&device)] {
                let candidate = device.tensor(&values);
                let reference = device.tensor(&values);
                let blocks = |tensor: &GpuBuffer| BlockScanInputLaunch {
                    buffer: tensor.buffer_arg(),
                    offset,
                    count,
                    mode,
                };
                compare_shaders(
                    &device,
                    accumulate_blocks,
                    count as usize,
                    blocks(&candidate),
                    blocks(&reference),
                );
                assert_eq!(device.read(&candidate)?, device.read(&reference)?);
                let offsets = |tensor: &GpuBuffer| BlockOffsetInputLaunch {
                    buffer: tensor.buffer_arg(),
                    offset,
                    count,
                };
                compare_shaders(
                    &device,
                    carry_block_totals,
                    count as usize,
                    offsets(&candidate),
                    offsets(&reference),
                );
                assert_eq!(device.read(&candidate)?, device.read(&reference)?);
            }
        }
        Ok(())
    }

    #[test]
    fn naga_flat_scans_keep_loop_state_across_levels_on_gpu() -> Result<()> {
        let device = device(256)?;
        for span in [32u32, 64, 128, 256] {
            for count in [1u32, 257, 4097, 16384] {
                let offset = 7;
                let values = (0..offset + 2 * count + 9)
                    .map(|i| i.wrapping_mul(2_654_435_761))
                    .collect::<Vec<_>>();
                let candidate = device.tensor(&values);
                let reference = device.tensor(&values);
                let args = |tensor: &GpuBuffer| FlatScanInputLaunch {
                    buffer: tensor.buffer_arg(),
                    offset,
                    count,
                    span,
                    mode: ScanMode::new(&device),
                };
                compare_shaders(&device, scan_flat, 256, args(&candidate), args(&reference));
                let result = device.read(&candidate)?;
                assert_eq!(
                    result,
                    device.read(&reference)?,
                    "count {count} span {span}"
                );
                let mut running = 0u32;
                for index in offset as usize..(offset + count) as usize {
                    running = running.wrapping_add(values[index]);
                    assert_eq!(result[index], running);
                }
            }
        }
        Ok(())
    }
}
