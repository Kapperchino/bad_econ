use super::{
    ScanMode,
    bits::next_power_of_two,
    scan_prefix,
    workgroup::{TreeStorage, TreeStorageExpand, WorkgroupTree},
};
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::{
    Device,
    economy::market::sorting::sort_pairs,
    storage::tiles::Words,
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const LANES: u32 = 256;
const ITEMS_PER_LANE: u32 = 4;
const TILE: u32 = LANES * ITEMS_PER_LANE;
const BUCKET: u32 = 512;
const KEYS_PER_LANE: u32 = BUCKET / LANES;
const STEP_TILES: u32 = 8;
const CHUNK_ENTRIES: u32 = 1024;
const CELLS: u32 = STEP_TILES * BUCKET;
const MIN_SORT: u32 = 32;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum Fold {
    Sum,
    Minimum,
    Maximum,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) struct Folds {
    pub first: Fold,
    pub second: Fold,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum ScatterSink {
    Complement,
    Pair,
    Counts,
    CountsAndKept,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct SinkOffsets {
    pub primary: u32,
    pub secondary: u32,
}

#[cube]
pub(in crate::simulation) fn scatter_words(items: u32, keys: u32) -> u32 {
    let tiles = (max(items, 1) + comptime!(TILE) - 1) / comptime!(TILE);
    let buckets = (max(keys, 1) + comptime!(BUCKET) - 1) / comptime!(BUCKET);
    3 * max(items, 1) + 3 * tiles * comptime!(TILE) + tiles + (buckets + 1) * tiles
}

#[cube]
fn initial(#[comptime] fold: Fold) -> u32 {
    match comptime!(fold) {
        Fold::Sum => 0u32.runtime(),
        Fold::Minimum => u32::MAX.runtime(),
        Fold::Maximum => 0u32.runtime(),
    }
}

#[cube]
fn combine(value: u32, other: u32, #[comptime] fold: Fold) -> u32 {
    match comptime!(fold) {
        Fold::Sum => value + other,
        Fold::Minimum => min(value, other),
        Fold::Maximum => max(value, other),
    }
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation) struct ScatterSlots {
    base: u32,
    items: u32,
}

#[cube]
impl ScatterSlots {
    pub fn new(base: u32, items: u32) -> ScatterSlots {
        ScatterSlots { base, items }
    }

    pub fn store(&self, words: &mut Words, item: u32, key: u32, first: u32, second: u32) {
        words.set(self.base + item, key + 1);
        words.set(self.base + self.items + item, first);
        words.set(self.base + 2 * self.items + item, second);
    }

    pub fn clear(&self, words: &mut Words, item: u32) {
        words.set(self.base + item, 0u32);
    }

    pub fn publish(&self, words: &[u32], item: u32, key: u32, first: u32, second: u32) {
        words.store_word((self.base + item) as usize, key + 1);
        words.store_word((self.base + self.items + item) as usize, first);
        words.store_word((self.base + 2 * self.items + item) as usize, second);
    }

    pub fn withdraw(&self, words: &[u32], item: u32) {
        words.store_word((self.base + item) as usize, 0u32);
    }
}

#[derive(CubeType, Clone, Copy)]
struct ScatterLayout {
    items: u32,
    slots: u32,
    tiles: u32,
}

#[cube]
impl ScatterLayout {
    fn new(items: u32, tiles: u32) -> ScatterLayout {
        ScatterLayout {
            items,
            slots: tiles * comptime!(TILE),
            tiles,
        }
    }

    fn key(&self, slot: u32) -> u32 {
        3 * self.items + slot
    }

    fn first(&self, slot: u32) -> u32 {
        3 * self.items + self.slots + slot
    }

    fn second(&self, slot: u32) -> u32 {
        3 * self.items + 2 * self.slots + slot
    }

    fn count(&self, tile: u32) -> u32 {
        3 * self.items + 3 * self.slots + tile
    }

    fn bound(&self, bucket: u32, tile: u32) -> u32 {
        3 * self.items + 3 * self.slots + self.tiles + bucket * self.tiles + tile
    }
}

pub(in crate::simulation) struct ScatterGroups {
    pub buffer: CubeTensor,
    items: usize,
    keys: usize,
}

impl ScatterGroups {
    fn tiles(items: usize) -> usize {
        items.max(1).div_ceil(TILE as usize)
    }

    fn buckets(keys: usize) -> usize {
        keys.max(1).div_ceil(BUCKET as usize)
    }

    pub fn words(items: usize, keys: usize) -> usize {
        let tiles = Self::tiles(items);
        3 * items.max(1) + 3 * tiles * TILE as usize + tiles + (Self::buckets(keys) + 1) * tiles
    }

    pub fn over(buffer: CubeTensor, items: usize, keys: usize) -> Self {
        Self {
            buffer,
            items: items.max(1),
            keys: keys.max(1),
        }
    }

    pub fn reduce(
        &self,
        device: &Device,
        folds: Folds,
        sink: ScatterSink,
        output: &CubeTensor,
        offsets: SinkOffsets,
    ) {
        let tiles = Self::tiles(self.items);
        let buckets = Self::buckets(self.keys);
        ScatterSort::launch_tiled(
            device,
            Tiling::whole(ITEMS, tiles * LANES as usize, LANES),
            |_| ScatterInputLaunch {
                words: self.buffer.buffer_arg(),
                items: self.items as u32,
                tiles: tiles as u32,
                buckets: buckets as u32,
                folds,
                mode: ScanMode::new(device),
            },
        );
        ScatterCombine::launch_tiled(
            device,
            Tiling::whole(ITEMS, buckets * LANES as usize, LANES),
            |_| CombineInputLaunch {
                words: self.buffer.buffer_arg(),
                output: output.buffer_arg(),
                items: self.items as u32,
                tiles: tiles as u32,
                keys: self.keys as u32,
                primary: offsets.primary,
                secondary: offsets.secondary,
                folds,
                sink,
                mode: ScanMode::new(device),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct ScatterInput {
    words: Box<[u32]>,
    items: u32,
    tiles: u32,
    buckets: u32,
    #[cube(comptime)]
    folds: Folds,
    #[cube(comptime)]
    mode: ScanMode,
}

#[derive(CubeType)]
struct ScatterRuns {
    keys: Array<u32>,
    firsts: Array<u32>,
    seconds: Array<u32>,
    opened: Array<u32>,
    tails: Array<u32>,
}

#[cube]
impl ScatterRuns {
    fn new() -> ScatterRuns {
        ScatterRuns {
            keys: Array::<u32>::new(comptime!(ITEMS_PER_LANE as usize)),
            firsts: Array::<u32>::new(comptime!(ITEMS_PER_LANE as usize)),
            seconds: Array::<u32>::new(comptime!(ITEMS_PER_LANE as usize)),
            opened: Array::<u32>::new(comptime!(ITEMS_PER_LANE as usize)),
            tails: Array::<u32>::new(comptime!(ITEMS_PER_LANE as usize)),
        }
    }
}

#[derive(CubeType)]
struct RunTree {
    firsts: Shared<[u32]>,
    seconds: Shared<[u32]>,
    flags: Shared<[u32]>,
    ranks: Shared<[u32]>,
    #[cube(comptime)]
    folds: Folds,
}

#[cube]
impl TreeStorage for RunTree {
    fn merge(&mut self, destination: usize, source: usize) {
        let folds = comptime!(self.folds);
        let open = self.flags[destination] == 0;
        self.firsts[destination] = select(
            open,
            combine(
                self.firsts[source],
                self.firsts[destination],
                comptime!(folds.first),
            ),
            self.firsts[destination],
        );
        self.seconds[destination] = select(
            open,
            combine(
                self.seconds[source],
                self.seconds[destination],
                comptime!(folds.second),
            ),
            self.seconds[destination],
        );
        self.flags[destination] |= self.flags[source];
        self.ranks[destination] += self.ranks[source];
    }
}

struct ScatterSort;

#[cube]
impl Kernel for ScatterSort {
    type Input = ScatterInput;

    fn execute(input: ScatterInput, space: &Partitioning) {
        let mut words = Words::buffer(&input.words);
        let layout = ScatterLayout::new(input.items, input.tiles);
        let folds = comptime!(input.folds);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let tile = members.group;
                let mut pairs = Shared::<[u64]>::new_slice(comptime!(TILE as usize));
                let mut stored = Array::<u32>::new(comptime!(ITEMS_PER_LANE as usize));
                let mut present = 0u32;
                #[unroll]
                for item in 0..comptime!(ITEMS_PER_LANE) {
                    let index = tile * comptime!(TILE) + item * comptime!(LANES) + members.unit;
                    let mut key = 0u32;
                    if index < input.items {
                        key = words.get(index);
                    }
                    stored[item as usize] = key;
                    present += u32::cast_from(key != 0);
                }
                let placed = scan_prefix(present, comptime!(input.mode), &members);
                let total = placed.total;
                let length = max(next_power_of_two(total), comptime!(MIN_SORT));
                let mut rank = placed.inclusive - present;
                #[unroll]
                for item in 0..comptime!(ITEMS_PER_LANE) {
                    let key = stored[item as usize];
                    let local = item * comptime!(LANES) + members.unit;
                    if key != 0 {
                        pairs[rank as usize] =
                            (u64::cast_from(key - 1) << 32) | u64::cast_from(local);
                        rank += 1;
                    }
                }
                let mut padding = total + members.unit;
                while padding < length {
                    pairs[padding as usize] = u64::MAX;
                    padding += comptime!(LANES);
                }
                sync_cube();
                sort_pairs(&mut pairs, length, &members);
                sync_cube();
                let mut runs = ScatterRuns::new();
                let mut first = initial(comptime!(folds.first));
                let mut second = initial(comptime!(folds.second));
                let mut opened = 0u32;
                let mut tails = 0u32;
                #[unroll]
                for item in 0..comptime!(ITEMS_PER_LANE) {
                    let position = members.unit * comptime!(ITEMS_PER_LANE) + item;
                    let entry = pairs[position as usize];
                    let key = (entry >> 32) as u32;
                    let previous = (pairs[(max(position, 1) - 1) as usize] >> 32) as u32;
                    let next =
                        (pairs[min(position + 1, comptime!(TILE) - 1) as usize] >> 32) as u32;
                    let valid = position < total;
                    let head = valid && (position == 0 || previous != key);
                    let tail = valid && (position + 1 == total || next != key);
                    let mut value_first = initial(comptime!(folds.first));
                    let mut value_second = initial(comptime!(folds.second));
                    if valid {
                        let index = tile * comptime!(TILE) + entry as u32;
                        value_first = words.get(input.items + index);
                        value_second = words.get(2 * input.items + index);
                    }
                    first = select(
                        head,
                        value_first,
                        combine(first, value_first, comptime!(folds.first)),
                    );
                    second = select(
                        head,
                        value_second,
                        combine(second, value_second, comptime!(folds.second)),
                    );
                    opened |= u32::cast_from(head);
                    runs.keys[item as usize] = key;
                    runs.firsts[item as usize] = first;
                    runs.seconds[item as usize] = second;
                    runs.opened[item as usize] = opened;
                    runs.tails[item as usize] = u32::cast_from(tail);
                    tails += u32::cast_from(tail);
                }
                let mut tree = RunTree {
                    firsts: WorkgroupTree::lanes::<u32>(first, &members),
                    seconds: WorkgroupTree::lanes::<u32>(second, &members),
                    flags: WorkgroupTree::lanes::<u32>(opened, &members),
                    ranks: WorkgroupTree::lanes::<u32>(tails, &members),
                    folds,
                };
                WorkgroupTree::inclusive_scan::<RunTree>(&mut tree, &members);
                let before = (max(members.unit, 1) - 1) as usize;
                let leading = members.unit == 0;
                let carry_first = select(
                    leading,
                    initial(comptime!(folds.first)),
                    tree.firsts[before],
                );
                let carry_second = select(
                    leading,
                    initial(comptime!(folds.second)),
                    tree.seconds[before],
                );
                let count = tree.ranks[(members.width - 1) as usize];
                let mut rank = tree.ranks[members.unit as usize] - tails;
                sync_cube();
                #[unroll]
                for item in 0..comptime!(ITEMS_PER_LANE) {
                    if runs.tails[item as usize] != 0 {
                        let carried = runs.opened[item as usize] == 0;
                        let slot = tile * comptime!(TILE) + rank;
                        words.set(layout.key(slot), runs.keys[item as usize]);
                        words.set(
                            layout.first(slot),
                            select(
                                carried,
                                combine(
                                    carry_first,
                                    runs.firsts[item as usize],
                                    comptime!(folds.first),
                                ),
                                runs.firsts[item as usize],
                            ),
                        );
                        words.set(
                            layout.second(slot),
                            select(
                                carried,
                                combine(
                                    carry_second,
                                    runs.seconds[item as usize],
                                    comptime!(folds.second),
                                ),
                                runs.seconds[item as usize],
                            ),
                        );
                        pairs[rank as usize] = u64::cast_from(runs.keys[item as usize]);
                        rank += 1;
                    }
                }
                if members.unit == 0 {
                    words.set(layout.count(tile), count);
                }
                sync_cube();
                let mut bucket = members.unit;
                while bucket <= input.buckets {
                    let target = bucket * comptime!(BUCKET);
                    let mut low = 0u32;
                    let mut high = count;
                    while low < high {
                        let middle = low + (high - low) / 2;
                        let before = (pairs[middle as usize] as u32) < target;
                        low = select(before, middle + 1, low);
                        high = select(before, high, middle);
                    }
                    words.set(layout.bound(bucket, tile), low);
                    bucket += comptime!(LANES);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct CombineInput {
    words: Box<[u32]>,
    output: Box<[u32]>,
    items: u32,
    tiles: u32,
    keys: u32,
    primary: u32,
    secondary: u32,
    #[cube(comptime)]
    folds: Folds,
    #[cube(comptime)]
    sink: ScatterSink,
    #[cube(comptime)]
    mode: ScanMode,
}

#[derive(CubeType)]
struct KeyTotals {
    firsts: Array<u32>,
    seconds: Array<u32>,
    present: Array<u32>,
}

#[cube]
impl KeyTotals {
    fn new(#[comptime] folds: Folds) -> KeyTotals {
        let mut totals = KeyTotals {
            firsts: Array::<u32>::new(comptime!(KEYS_PER_LANE as usize)),
            seconds: Array::<u32>::new(comptime!(KEYS_PER_LANE as usize)),
            present: Array::<u32>::new(comptime!(KEYS_PER_LANE as usize)),
        };
        #[unroll]
        for key in 0..comptime!(KEYS_PER_LANE) {
            totals.firsts[key as usize] = initial(comptime!(folds.first));
            totals.seconds[key as usize] = initial(comptime!(folds.second));
            totals.present[key as usize] = 0u32;
        }
        totals
    }

    fn add(&mut self, key: u32, first: u32, second: u32, #[comptime] folds: Folds) {
        let at = key as usize;
        self.firsts[at] = combine(self.firsts[at], first, comptime!(folds.first));
        self.seconds[at] = combine(self.seconds[at], second, comptime!(folds.second));
        self.present[at] = 1u32;
    }
}

#[derive(CubeType)]
struct BucketEntries {
    keys: Shared<[u32]>,
    firsts: Shared<[u32]>,
    seconds: Shared<[u32]>,
}

#[cube]
impl BucketEntries {
    fn new() -> BucketEntries {
        BucketEntries {
            keys: Shared::<[u32]>::new_slice(comptime!(CHUNK_ENTRIES as usize)),
            firsts: Shared::<[u32]>::new_slice(comptime!(CHUNK_ENTRIES as usize)),
            seconds: Shared::<[u32]>::new_slice(comptime!(CHUNK_ENTRIES as usize)),
        }
    }
}

#[cube]
fn tile_of(starts: &Shared<[u32]>, low: u32, high: u32, entry: u32) -> u32 {
    let mut first = low;
    let mut last = high;
    while first + 1 < last {
        let middle = first + (last - first) / 2;
        let after = starts[middle as usize] <= entry;
        first = select(after, middle, first);
        last = select(after, last, middle);
    }
    first
}

struct ScatterCombine;

#[cube]
impl Kernel for ScatterCombine {
    type Input = CombineInput;

    fn execute(input: CombineInput, space: &Partitioning) {
        let words = Words::buffer(&input.words);
        let mut output = Words::buffer(&input.output);
        let layout = ScatterLayout::new(input.items, input.tiles);
        let folds = comptime!(input.folds);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let bucket = members.group;
                let base = bucket * comptime!(BUCKET);
                let mut cells = Shared::<[u32]>::new_slice(comptime!(CELLS as usize));
                let mut starts = Shared::<[u32]>::new_slice(comptime!(LANES as usize + 1));
                let mut lows = Shared::<[u32]>::new_slice(comptime!(LANES as usize));
                let mut entries = BucketEntries::new();
                let mut totals = KeyTotals::new(folds);
                let mut block = 0u32;
                while block * comptime!(LANES) < input.tiles {
                    let first_tile = block * comptime!(LANES);
                    let tile = min(first_tile + members.unit, input.tiles - 1);
                    let inside = first_tile + members.unit < input.tiles;
                    let low = select(inside, words.get(layout.bound(bucket, tile)), 0u32);
                    let high = select(inside, words.get(layout.bound(bucket + 1, tile)), 0u32);
                    let prefix = scan_prefix(high - low, comptime!(input.mode), &members);
                    starts[(members.unit + 1) as usize] = prefix.inclusive;
                    lows[members.unit as usize] = low;
                    if members.unit == 0 {
                        starts[0] = 0u32;
                    }
                    let last_tile = min(first_tile + comptime!(LANES), input.tiles) - first_tile;
                    sync_cube();
                    let total = prefix.total;
                    if total > 0 {
                        #[unroll]
                        for cell in 0..comptime!(CELLS / LANES) {
                            cells[(cell * comptime!(LANES) + members.unit) as usize] = 0u32;
                        }
                    }
                    let mut begin = 0u32;
                    while begin < total {
                        let end = min(begin + comptime!(CHUNK_ENTRIES), total);
                        let mut entry = members.unit;
                        while begin + entry < end {
                            let global = begin + entry;
                            let local = tile_of(&starts, 0u32, last_tile, global);
                            let slot = (first_tile + local) * comptime!(TILE)
                                + lows[local as usize]
                                + global
                                - starts[local as usize];
                            entries.keys[entry as usize] =
                                (local << 16) | (words.get(layout.key(slot)) - base);
                            entries.firsts[entry as usize] = words.get(layout.first(slot));
                            entries.seconds[entry as usize] = words.get(layout.second(slot));
                            entry += comptime!(LANES);
                        }
                        sync_cube();
                        let mut step = tile_of(&starts, 0u32, last_tile, begin);
                        let last_step = tile_of(&starts, 0u32, last_tile, end - 1) + 1;
                        while step < last_step {
                            let stop_tile = min(step + comptime!(STEP_TILES), last_step);
                            let from = max(starts[step as usize], begin) - begin;
                            let to = min(starts[stop_tile as usize], end) - begin;
                            let mut entry = from + members.unit;
                            while entry < to {
                                let packed = entries.keys[entry as usize];
                                let cell =
                                    ((packed >> 16) - step) * comptime!(BUCKET) + (packed & 0xffff);
                                cells[cell as usize] = entry + 1;
                                entry += comptime!(LANES);
                            }
                            sync_cube();
                            #[unroll]
                            for key in 0..comptime!(KEYS_PER_LANE) {
                                #[unroll]
                                for offset in 0..comptime!(STEP_TILES) {
                                    let cell = offset * comptime!(BUCKET)
                                        + key * comptime!(LANES)
                                        + members.unit;
                                    let stored = cells[cell as usize];
                                    if stored != 0 {
                                        totals.add(
                                            key,
                                            entries.firsts[(stored - 1) as usize],
                                            entries.seconds[(stored - 1) as usize],
                                            folds,
                                        );
                                        cells[cell as usize] = 0u32;
                                    }
                                }
                            }
                            sync_cube();
                            step = stop_tile;
                        }
                        begin = end;
                    }
                    sync_cube();
                    block += 1;
                }
                #[unroll]
                for at in 0..comptime!(KEYS_PER_LANE) {
                    let key = base + at * comptime!(LANES) + members.unit;
                    let first = totals.firsts[at as usize];
                    let second = totals.seconds[at as usize];
                    let present = key < input.keys && totals.present[at as usize] != 0;
                    match comptime!(input.sink) {
                        ScatterSink::Complement => {
                            if present {
                                output.set(input.primary + key, u32::MAX - first);
                            }
                        }
                        ScatterSink::Pair => {
                            if present {
                                output.set(input.primary + 2 * key, first);
                                output.set(input.primary + 2 * key + 1, second);
                            }
                        }
                        ScatterSink::Counts => {
                            if key < input.keys {
                                output.set(input.primary + key, first);
                            }
                        }
                        ScatterSink::CountsAndKept => {
                            if key < input.keys {
                                output.set(input.primary + key, first);
                            }
                            if present && second > 0 {
                                output.set(input.secondary + 2 * key + 1, second);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[derive(Clone, Copy, Debug)]
    enum Case {
        Minimum,
        Totals,
        Counts,
    }

    #[test]
    fn scatter_groups_fold_each_key_once_on_gpu() -> Result<()> {
        let device = crate::simulation::tests::device(64)?;
        for case in [Case::Minimum, Case::Totals, Case::Counts] {
            for (items, keys) in [
                (1usize, 1u32),
                (33, 5),
                (1500, 40),
                (5000, 3),
                (70_000, 900),
                (9000, 5000),
            ] {
                let present = (0..items)
                    .map(|item| match (item * 7919) % 5 {
                        0 => None,
                        _ => Some(((item as u64 * 2_654_435_761) % keys as u64) as u32),
                    })
                    .collect::<Vec<_>>();
                let firsts = (0..items)
                    .map(|item| ((item as u64 * 40_503) % 1_000) as u32 + 1)
                    .collect::<Vec<_>>();
                let seconds = (0..items)
                    .map(|item| ((item as u64 * 69_069) % 977) as u32)
                    .collect::<Vec<_>>();
                let mut words = vec![0u32; ScatterGroups::words(items, keys as usize)];
                (0..items).for_each(|item| {
                    words[item] = present[item].map_or(0, |key| key + 1);
                    words[items + item] = firsts[item];
                    words[2 * items + item] = seconds[item];
                });
                let sentinel = 0xdead_beef;
                let width = 3 * keys as usize + 3;
                let output = device.tensor(&vec![sentinel; width]);
                let (folds, sink) = match case {
                    Case::Minimum => (
                        Folds {
                            first: Fold::Minimum,
                            second: Fold::Minimum,
                        },
                        ScatterSink::Complement,
                    ),
                    Case::Totals => (
                        Folds {
                            first: Fold::Sum,
                            second: Fold::Maximum,
                        },
                        ScatterSink::Pair,
                    ),
                    Case::Counts => (
                        Folds {
                            first: Fold::Sum,
                            second: Fold::Sum,
                        },
                        ScatterSink::CountsAndKept,
                    ),
                };
                ScatterGroups::over(device.tensor(&words), items, keys as usize).reduce(
                    &device,
                    folds,
                    sink,
                    &output,
                    SinkOffsets {
                        primary: 3,
                        secondary: 3 + keys,
                    },
                );
                let actual = device.read(&output)?;
                let mut expected = vec![sentinel; width];
                (0..keys).for_each(|key| {
                    let members = (0..items)
                        .filter(|&item| present[item] == Some(key))
                        .collect::<Vec<_>>();
                    let kept = members.iter().map(|&item| seconds[item]).sum::<u32>();
                    match (case, members.is_empty()) {
                        (Case::Counts, _) => {
                            expected[3 + key as usize] =
                                members.iter().map(|&item| firsts[item]).sum::<u32>();
                            if kept > 0 {
                                expected[4 + keys as usize + 2 * key as usize] = kept;
                            }
                        }
                        (_, true) => (),
                        (Case::Minimum, false) => {
                            expected[3 + key as usize] =
                                u32::MAX - members.iter().map(|&item| firsts[item]).min().unwrap();
                        }
                        (Case::Totals, false) => {
                            expected[3 + 2 * key as usize] =
                                members.iter().map(|&item| firsts[item]).sum::<u32>();
                            expected[4 + 2 * key as usize] =
                                members.iter().map(|&item| seconds[item]).max().unwrap();
                        }
                    }
                });
                assert_eq!(actual, expected, "{case:?}, items {items}, keys {keys}");
            }
        }
        Ok(())
    }
}
