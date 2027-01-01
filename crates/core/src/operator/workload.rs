use super::rows::{RowCount, RowCountLaunch};
use crate::{
    stream::{Counts, StreamStore},
    system,
};
use bad_econ_compute::{
    Device,
    parallel::{ScanHierarchy, ScanMode, crew::CREW, scan, scan_prefix},
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const CLASSES: u32 = 3;
const BITS: u32 = 10;
const MASK: u32 = (1 << BITS) - 1;
const _: () = assert!(CREW <= MASK && BITS * CLASSES <= 32);

#[derive(CubeType, CubeLaunch)]
struct Classification {
    flags: Words,
    weights: Words,
    ranks: Words,
    rows: u32,
    #[cube(comptime)]
    mode: ScanMode,
}

#[system(threads)]
fn rank_workloads(input: Config<Classification>, members: Members) {
    let mut plan = input.value;
    let row = members.item;
    let mut weight = 0u32;
    let mut listed = 0u32;
    if row < plan.rows {
        listed = u32::cast_from(plan.flags.get(row) != 0);
        weight = plan.weights.get(row);
    }
    let class = u32::cast_from(weight > 1) + u32::cast_from(weight > 8);
    let shift = class * comptime!(BITS);
    let prefix = scan_prefix(listed << shift, comptime!(plan.mode), &members);
    let first = prefix.total & comptime!(MASK);
    let second = (prefix.total >> comptime!(BITS)) & comptime!(MASK);
    let third = prefix.total >> comptime!(2 * BITS);
    if row < plan.rows {
        let rank = (prefix.inclusive >> shift) & comptime!(MASK);
        let offset = select(class > 0, first, 0u32) + select(class > 1, second, 0u32);
        plan.ranks.set(row, listed * (rank + offset));
    }
    if members.unit == 0 && row < plan.rows {
        plan.ranks
            .set(plan.rows + members.group, first + second + third);
    }
}

#[derive(CubeType, CubeLaunch)]
struct Partition {
    ranks: Words,
    source: Words,
    target: Words,
    count: RowCount,
    rows: u32,
    blocks: u32,
    span: u32,
}

#[system(threads)]
fn pack_workloads(input: Config<Partition>, members: Members) {
    let mut plan = input.value;
    let row = members.item;
    if row < plan.rows {
        let rank = plan.ranks.get(row);
        if rank > 0 {
            let block = row / comptime!(CREW);
            let before = select(block == 0, 0u32, plan.ranks.get(plan.rows + block - 1));
            plan.target.set(before + rank - 1, plan.source.get(row));
        }
    }
    if row == 0 {
        let total = plan.ranks.get(plan.rows + plan.blocks - 1);
        plan.count.publish(total, plan.span);
    }
}

pub(crate) fn partition(
    device: &Device,
    counts: &Counts,
    source: &StreamStore,
    target: &StreamStore,
    weights: &CubeTensor,
) {
    let rows = source.capacity;
    let blocks = rows.div_ceil(CREW as usize);
    let ranks = device.empty(ScanHierarchy::new(rows, blocks, device.workgroup(), 1).end);
    dispatch(
        device,
        rank_workloads,
        Tiling::whole(rows, CREW),
        ClassificationLaunch {
            flags: source.flags().buffer_arg(),
            weights: weights.buffer_arg(),
            ranks: ranks.buffer_arg(),
            rows: rows as u32,
            mode: ScanMode::new(device),
        },
    );
    scan(device, &ranks, rows, blocks);
    dispatch(
        device,
        pack_workloads,
        Tiling::items(rows),
        PartitionLaunch {
            ranks: ranks.buffer_arg(),
            source: source.records().buffer_arg(),
            target: target.records().buffer_arg(),
            count: RowCountLaunch::of(counts, target),
            rows: rows as u32,
            blocks: blocks as u32,
            span: device.workgroup(),
        },
    );
}
