use super::{ScanMode, add_active_offsets, add_block_offsets, scan_active_blocks, scan_blocks};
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

#[derive(CubeType, CubeLaunch)]
pub(super) struct ActiveScanInput {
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
    pub mode: ScanMode,
}

pub(super) struct ActiveBlockScan;

#[cube]
impl Kernel for ActiveBlockScan {
    type Input = ActiveScanInput;

    fn execute(mut input: ActiveScanInput) {
        scan_active_blocks(
            &mut input.buffer,
            &input.control,
            input.offset,
            input.bound,
            input.divisor,
            comptime!(input.items),
            comptime!(input.mode),
            comptime!(input.histogram_bins),
            comptime!(input.source_workgroup),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ActiveOffsetInput {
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
}

pub(super) struct ActiveBlockOffsets;

#[cube]
impl Kernel for ActiveBlockOffsets {
    type Input = ActiveOffsetInput;

    fn execute(mut input: ActiveOffsetInput) {
        add_active_offsets(
            &mut input.buffer,
            &input.control,
            input.offset,
            input.bound,
            input.divisor,
            comptime!(input.items),
            comptime!(input.histogram_bins),
            comptime!(input.source_workgroup),
        );
    }
}
