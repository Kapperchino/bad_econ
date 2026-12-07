use super::{LevelSlots, ScanMode, ceildiv, scan_prefix};
use crate::simulation::{
    economy::flags::LATCH_WORD,
    storage::{
        flags::{CONSTRUCTED_EVENTS_WORD, KernelFaults},
        tiles::Words,
    },
    system::{Kernel, Members, Partitioning},
};
use cubecl::prelude::*;
use cubecl::tile::{Dimension, TileTensor};

pub(super) const SLOT: Dimension = Dimension(2);
pub(super) const WORD: Dimension = Dimension(3);
pub(super) const CONTROL: Dimension = Dimension(4);

#[derive(CubeType, CubeLaunch)]
pub(super) struct BlockScanInput {
    pub buffer: TileTensor<'static>,
    pub offset: u32,
    pub count: u32,
    #[cube(comptime)]
    pub mode: ScanMode,
}

pub(super) struct BlockScan;

#[cube]
impl Kernel for BlockScan {
    type Input = BlockScanInput;

    fn execute(mut input: BlockScanInput, space: &Partitioning) {
        let mut words = Words::of(&input.buffer.tile_mut(space), WORD);
        let level = LevelSlots::new(input.offset, input.count);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let id = unit.origin(SLOT) as u32;
                let block = group.coord(SLOT) as u32;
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
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct FlatScanInput {
    pub buffer: Box<[u32]>,
    pub offset: u32,
    pub count: u32,
    pub span: u32,
    #[cube(comptime)]
    pub mode: ScanMode,
}

pub(super) struct FlatScan;

#[cube]
impl Kernel for FlatScan {
    type Input = FlatScanInput;

    fn execute(input: FlatScanInput, space: &Partitioning) {
        let mut words = Words::buffer(&input.buffer);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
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
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BlockOffsetInput {
    pub buffer: TileTensor<'static>,
    pub offset: u32,
    pub count: u32,
}

pub(super) struct BlockOffsets;

#[cube]
impl Kernel for BlockOffsets {
    type Input = BlockOffsetInput;

    fn execute(mut input: BlockOffsetInput, space: &Partitioning) {
        let mut words = Words::of(&input.buffer.tile_mut(space), WORD);
        let level = LevelSlots::new(input.offset, input.count);
        for group in space {
            for unit in &group {
                let id = unit.origin(SLOT) as u32;
                let block = group.coord(SLOT) as u32;
                if id < input.count && block > 0 {
                    let total =
                        words.get(level.value(id)) + words.get(level.preceding_total(block));
                    words.set(level.value(id), total);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum HistogramPass {
    Scan(ScanMode),
    AddOffsets,
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct HistogramInput {
    pub buffer: TileTensor<'static>,
    pub control: TileTensor<'static>,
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

pub(super) struct HistogramKernel;

#[cube]
impl Kernel for HistogramKernel {
    type Input = HistogramInput;

    fn execute(mut input: HistogramInput, space: &Partitioning) {
        let control = Words::of(&input.control.tile(space), CONTROL);
        let mut words = Words::of(&input.buffer.tile_mut(space), WORD);
        let events = control.get(CONSTRUCTED_EVENTS_WORD as u32);
        let clear = (control.get(LATCH_WORD as u32) | KernelFaults::gather(&control).bits()) == 0;
        let count = ceildiv(
            input.histogram_bins * ceildiv(events, input.source_workgroup),
            input.divisor,
        );
        let items = comptime!(input.items);
        let level = LevelSlots::new(input.offset, input.bound);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let block = group.coord(SLOT) as u32;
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
        }
    }
}
