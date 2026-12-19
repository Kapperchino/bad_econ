use super::{LevelSlots, ScanMode, ceildiv, scan_prefix};
use crate::{
    storage::{
        flags::{CONSTRUCTED_EVENTS_WORD, KernelFaults, LATCH_WORD},
        tiles::Words,
    },
    system,
    system::{Config, Members},
};
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
pub(super) struct BlockScanInput {
    pub buffer: Words,
    pub offset: u32,
    pub count: u32,
    #[cube(comptime)]
    pub mode: ScanMode,
}

#[system(threads)]
pub(super) fn accumulate_blocks(input: Config<BlockScanInput>, members: Members) {
    let mut input = input.value;
    let mut words = input.buffer;
    let level = LevelSlots::new(input.offset, input.count);

    let id = members.item;
    let block = members.group;
    let present = id < input.count;
    let mut value = 0u32;
    if present {
        value = words.get(level.value(id));
    }
    let prefix = scan_prefix(value, comptime!(input.mode), &members);
    if present {
        words.set(level.value(id), prefix.inclusive);
    }
    if members.unit == 0 && block < ceildiv(input.count, members.width) {
        words.set(level.block_total(block), prefix.total);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct FlatScanInput {
    pub buffer: Words,
    pub offset: u32,
    pub count: u32,
    pub span: u32,
    #[cube(comptime)]
    pub mode: ScanMode,
}

#[system(threads)]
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
    sync_cube();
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

#[derive(CubeType, CubeLaunch)]
pub(super) struct BlockOffsetInput {
    pub buffer: Words,
    pub offset: u32,
    pub count: u32,
}

#[system(threads)]
pub(super) fn carry_block_totals(input: Config<BlockOffsetInput>, members: Members) {
    let mut input = input.value;
    let mut words = input.buffer;
    let level = LevelSlots::new(input.offset, input.count);
    let id = members.item;
    let block = members.group;
    if id < input.count && block > 0 {
        let total = words.get(level.value(id)) + words.get(level.preceding_total(block));
        words.set(level.value(id), total);
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum HistogramPass {
    Scan(ScanMode),
    AddOffsets,
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct HistogramInput {
    pub buffer: Words,
    pub control: Words,
    pub offset: u32,
    pub bound: u32,
    pub divisor: u32,
    #[cube(comptime)]
    pub histogram_bins: u32,
    #[cube(comptime)]
    pub source_workgroup: u32,
    #[cube(comptime)]
    pub items: u32,
    #[cube(comptime)]
    pub pass: HistogramPass,
}

#[system(threads)]
pub(super) fn accumulate_histogram(input: Config<HistogramInput>, members: Members) {
    let mut input = input.value;
    let control = input.control;
    let mut words = input.buffer;
    let events = control.get(CONSTRUCTED_EVENTS_WORD as u32);
    let clear = (control.get(LATCH_WORD as u32) | KernelFaults::gather(&control, 0).bits()) == 0;
    let count = ceildiv(
        input.histogram_bins * ceildiv(events, input.source_workgroup),
        input.divisor,
    );
    let items = comptime!(input.items);
    let level = LevelSlots::new(input.offset, input.bound);

    let block = members.group;
    let block_start = block * members.width * items;
    match comptime!(input.pass) {
        HistogramPass::Scan(mode) => {
            if block_start < count && clear {
                let start = block_start + members.unit * items;
                let mut values = Array::<u32>::new(items as usize);
                let mut total = 0u32;
                #[unroll]
                for item in 0..items {
                    let id = start + item;
                    if id < count {
                        total += words.get(level.value(id));
                    }
                    values[item as usize] = total;
                }
                let prefix = scan_prefix(total, mode, &members);
                let preceding = prefix.inclusive - total;
                #[unroll]
                for item in 0..items {
                    let id = start + item;
                    if id < count {
                        words.set(level.value(id), preceding + values[item as usize]);
                    }
                }
                if members.unit == 0 {
                    words.set(level.block_total(block), prefix.total);
                }
            }
        }
        HistogramPass::AddOffsets => {
            let start = block_start + members.unit;
            if start < count && block > 0 && clear {
                let preceding = words.get(level.preceding_total(block));
                #[unroll]
                for item in 0..items {
                    let id = start + item * members.width;
                    if id < count {
                        let value = words.get(level.value(id)) + preceding;
                        words.set(level.value(id), value);
                    }
                }
            }
        }
    }
}
