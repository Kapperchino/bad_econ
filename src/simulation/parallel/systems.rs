use super::{LevelSlots, ScanMode, add_block_offsets, ceildiv, scan_blocks, scan_prefix};
use crate::simulation::system::Kernel;
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
pub(super) struct BlockScanInput {
    pub buffer: Box<[u32]>,
    pub offset: u32,
    pub count: u32,
    #[cube(comptime)]
    pub mode: ScanMode,
}

pub(super) struct BlockScan;

#[cube]
impl Kernel for BlockScan {
    type Input = BlockScanInput;

    fn execute(mut input: BlockScanInput) {
        scan_blocks(
            &mut input.buffer,
            input.offset,
            input.count,
            comptime!(input.mode),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BlockOffsetInput {
    pub buffer: Box<[u32]>,
    pub offset: u32,
    pub count: u32,
}

pub(super) struct BlockOffsets;

#[cube]
impl Kernel for BlockOffsets {
    type Input = BlockOffsetInput;

    fn execute(mut input: BlockOffsetInput) {
        add_block_offsets(&mut input.buffer, input.offset, input.count);
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum HistogramPass {
    Scan(ScanMode),
    AddOffsets,
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct HistogramInput {
    pub buffer: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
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

    fn execute(mut input: HistogramInput) {
        let events =
            input.control[crate::simulation::storage::flags::CONSTRUCTED_EVENTS_WORD].load();
        let count = ceildiv(
            input.histogram_bins * ceildiv(events, input.source_workgroup),
            input.divisor,
        );
        let block = CUBE_POS as u32;
        let items = comptime!(input.items);
        let block_start = block * CUBE_DIM * items;
        let level = LevelSlots::new(input.offset, input.bound);
        match comptime!(input.pass) {
            HistogramPass::Scan(mode) => {
                if block_start < count && crate::simulation::orders::faults_clear(&input.control) {
                    let start = block_start + UNIT_POS * items;
                    let mut values = Array::<u32>::new(items as usize);
                    let mut total = 0u32;
                    #[unroll]
                    for item in 0..items {
                        let id = start + item;
                        if id < count {
                            total += input.buffer[level.value(id)];
                        }
                        values[item as usize] = total;
                    }
                    let prefix = scan_prefix(total, mode);
                    let preceding = prefix.inclusive - total;
                    #[unroll]
                    for item in 0..items {
                        let id = start + item;
                        if id < count {
                            input.buffer[level.value(id)] = preceding + values[item as usize];
                        }
                    }
                    if UNIT_POS == 0 {
                        input.buffer[level.block_total(block)] = prefix.total;
                    }
                }
            }
            HistogramPass::AddOffsets => {
                let start = block_start + UNIT_POS;
                if start < count
                    && block > 0
                    && crate::simulation::orders::faults_clear(&input.control)
                {
                    let preceding = input.buffer[level.preceding_total(block)];
                    #[unroll]
                    for item in 0..items {
                        let id = start + item * CUBE_DIM;
                        if id < count {
                            input.buffer[level.value(id)] += preceding;
                        }
                    }
                }
            }
        }
    }
}
