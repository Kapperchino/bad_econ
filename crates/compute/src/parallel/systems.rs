use super::{LevelSlots, ScanMode, ceildiv, scan_prefix};
use crate::{
    storage::tiles::Words,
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
