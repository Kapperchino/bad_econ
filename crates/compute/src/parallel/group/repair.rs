use super::{
    AsBufferArg, Config, Device, GroupedOrder, KeyGroups, MAX_BINS, Members, Tiling, Words,
    dispatch, system,
};
use crate::GpuBuffer;
use crate::parallel::search::{SortedProbe, SortedProbeExpand, partition_point};
use bad_econ_compute::kernel::prelude::*;

pub const LIMIT: usize = 8;
const PATCH: usize = LIMIT + 1;
const TILES: usize = PATCH + 3;
const ROWS: usize = TILES + 3;

pub(super) struct Repair {
    dispatches: GpuBuffer,
}

impl Repair {
    pub fn prepare(
        device: &Device,
        groups: &KeyGroups,
        previous: &GpuBuffer,
        sorted: GroupedOrder,
    ) -> Self {
        let items = groups.items;
        let tiles = KeyGroups::tiles(items);
        let rows = items.div_ceil(device.workgroup() as usize) as u32;
        let mut values = [0u32; ROWS + 3];
        values[PATCH..].copy_from_slice(&[rows, 1, 1, tiles as u32, 1, 0, rows, 1, 0]);
        let dispatches = device.tensor(&values);
        dispatch(
            device,
            compare_keys,
            Tiling::items(items),
            CompareLaunch {
                previous: previous.buffer_arg(),
                current: groups.buffer.buffer_arg(),
                dispatches: dispatches.buffer_arg(),
                rows: items as u32,
                counts: (MAX_BINS * tiles) as u32,
            },
        );
        dispatch(
            device,
            adjust_order,
            Tiling::items(items).indirect(&dispatches, PATCH),
            MovesLaunch {
                previous: previous.buffer_arg(),
                current: groups.buffer.buffer_arg(),
                edits: dispatches.buffer_arg(),
                first: sorted.start() as u32,
                total: sorted.total() as u32,
                rows: items as u32,
            },
        );
        Self { dispatches }
    }

    pub fn tiles(&self, grid: Tiling) -> Tiling {
        grid.indirect(&self.dispatches, TILES)
    }

    pub fn rows(&self, grid: Tiling) -> Tiling {
        grid.indirect(&self.dispatches, ROWS)
    }

    pub fn decisions(&self) -> &GpuBuffer {
        &self.dispatches
    }
}

#[derive(KernelType, KernelArgs)]
struct Compare {
    previous: Words,
    current: Words,
    dispatches: Box<[Atomic<u32>]>,
    rows: u32,
    counts: u32,
}

#[system(threads)]
fn compare_keys(input: Config<Compare>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.counts {
        input.current.set(4 * input.rows + 1 + row, 0u32);
    }
    if row < input.rows
        && input.previous.get(row) != input.current.get(row)
        && input.dispatches[0].load() <= comptime!(LIMIT as u32)
    {
        let slot = input.dispatches[0].fetch_add(1u32);
        if slot < comptime!(LIMIT as u32) {
            input.dispatches[(1 + slot) as usize].store(row);
        }
        if slot == comptime!(LIMIT as u32) {
            input.dispatches[comptime!(PATCH + 2)].store(0u32);
            input.dispatches[comptime!(TILES + 2)].store(1u32);
            input.dispatches[comptime!(ROWS + 2)].store(1u32);
        }
    }
}

#[derive(KernelType)]
struct Before {
    previous: Words,
    first: u32,
    key: u32,
    row: u32,
}

#[device_fn]
impl Before {
    fn earlier(&self, key: u32, row: u32) -> bool {
        key < self.key || (key == self.key && row < self.row)
    }
}

#[device_fn]
impl SortedProbe for Before {
    fn precedes(&self, index: u32) -> bool {
        let row = self.previous.get(self.first + index);
        self.earlier(self.previous.get(row), row)
    }
}

#[derive(KernelType, KernelArgs)]
struct Moves {
    previous: Words,
    current: Words,
    edits: Words,
    first: u32,
    total: u32,
    rows: u32,
}

#[system(threads)]
fn adjust_order(input: Config<Moves>, members: Members) {
    let mut moves = input.value;
    let index = members.item;
    if index < moves.rows {
        let row = moves.previous.get(moves.first + index);
        let key = moves.current.get(row);
        let probe = Before {
            previous: moves.previous.clone(),
            first: moves.first,
            key,
            row,
        };
        let mut place = index;
        if moves.previous.get(row) != key {
            place = partition_point::<Before>(&probe, 0u32, moves.rows);
        }
        let count = moves.edits.get(0u32);
        for edit in 0u32..count {
            let other = moves.edits.get(1 + edit);
            place -= u32::cast_from(probe.earlier(moves.previous.get(other), other));
            place += u32::cast_from(probe.earlier(moves.current.get(other), other));
        }
        moves.current.set(moves.first + place, row);
        if index == 0 {
            moves.current.set(moves.total, moves.rows);
        }
    }
}
