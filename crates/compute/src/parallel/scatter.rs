use super::{
    ScanMode,
    bits::{next_power_of_two, pack_pair, pair_high, pair_low},
    scan_prefix,
    search::{SortedProbe, SortedProbeExpand, partition_point},
    sort::sort_pairs,
    workgroup::{TreeStorage, TreeStorageExpand, WorkgroupTree},
};
use crate::system::FrameArg;
use crate::{
    Device,
    storage::{strip::Strip, tiles::Words},
    system,
    system::{AsBufferArg, Chain, Config, Instance, Members},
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

#[derive(CubeType, Clone, Copy)]
pub struct ScatterSlots {
    items: u32,
}

#[cube]
impl ScatterSlots {
    pub fn new(items: u32) -> ScatterSlots {
        ScatterSlots { items }
    }

    pub fn store(&self, words: &mut Words, item: u32, key: u32, first: u32, second: u32) {
        words.set(item, key + 1);
        words.set(self.items + item, first);
        words.set(2 * self.items + item, second);
    }

    pub fn clear(&self, words: &mut Words, item: u32) {
        words.set(item, 0u32);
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScatterSize {
    pub items: usize,
    pub keys: usize,
}

#[derive(Clone)]
pub struct ScatterGroups {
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

    fn words(items: usize, keys: usize) -> usize {
        let tiles = Self::tiles(items);
        3 * items.max(1) + 3 * tiles * TILE as usize + tiles + (Self::buckets(keys) + 1) * tiles
    }

    pub fn new(device: &Device, items: usize, keys: usize) -> Self {
        Self::over(
            device.empty(Self::words(items, keys)),
            ScatterSize { items, keys },
        )
    }

    pub fn strip(device: &Device, sizes: impl IntoIterator<Item = ScatterSize>) -> Vec<Self> {
        let sizes = sizes.into_iter().collect::<Vec<_>>();
        let strip = Strip::new(
            device,
            sizes.iter().map(|size| Self::words(size.items, size.keys)),
        );
        sizes
            .into_iter()
            .zip(strip.parts())
            .map(|(size, buffer)| Self::over(buffer, size))
            .collect()
    }

    fn over(buffer: CubeTensor, size: ScatterSize) -> Self {
        Self {
            buffer,
            items: size.items.max(1),
            keys: size.keys.max(1),
        }
    }

    pub fn none(device: &Device, keys: usize) -> CubeTensor {
        let sums = device.empty(2 * keys.max(1));
        device.clear(&sums);
        sums
    }

    pub fn sums(&self, device: &Device) -> CubeTensor {
        Self::sums_of(device, std::slice::from_ref(self)).remove(0)
    }

    pub fn sums_of(device: &Device, groups: &[Self]) -> Vec<CubeTensor> {
        Self::summed(device, groups).parts()
    }

    pub fn summed(device: &Device, groups: &[Self]) -> Strip {
        let sums = Strip::new(device, groups.iter().map(|groups| 2 * groups.keys));
        Chain::on(device)
            .crews(sort_scatter_tiles)
            .crews(combine_scatter_buckets)
            .launch(
                groups
                    .iter()
                    .zip(sums.parts())
                    .map(|(groups, sums)| groups.summing(device, &sums)),
            );
        sums
    }

    fn summing(&self, device: &Device, sums: &CubeTensor) -> Instance {
        let tiles = Self::tiles(self.items);
        let buckets = Self::buckets(self.keys);
        Instance::counting([tiles, buckets])
            .with::<ScatterInput>(ScatterInputLaunch {
                words: self.buffer.buffer_arg(),
                items: self.items as u32,
                tiles: tiles as u32,
                buckets: buckets as u32,
                mode: ScanMode::new(device),
            })
            .with::<CombineInput>(CombineInputLaunch {
                words: self.buffer.buffer_arg(),
                sums: sums.buffer_arg(),
                items: self.items as u32,
                tiles: tiles as u32,
                keys: self.keys as u32,
                mode: ScanMode::new(device),
            })
    }
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct ScatterInput {
    words: Words,
    items: u32,
    tiles: u32,
    buckets: u32,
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
}

#[cube]
impl TreeStorage for RunTree {
    fn merge(&mut self, destination: usize, source: usize) {
        let open = self.flags[destination] == 0;
        self.firsts[destination] += select(open, self.firsts[source], 0u32);
        self.seconds[destination] += select(open, self.seconds[source], 0u32);
        self.flags[destination] |= self.flags[source];
        self.ranks[destination] += self.ranks[source];
    }
}

#[system(threads)]
fn sort_scatter_tiles(input: Config<ScatterInput>, members: Members) {
    let input = input.value;
    let mut words = input.words;
    let layout = ScatterLayout::new(input.items, input.tiles);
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
            pairs[rank as usize] = pack_pair(key - 1, local);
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
    let mut first = 0u32;
    let mut second = 0u32;
    let mut opened = 0u32;
    let mut tails = 0u32;
    #[unroll]
    for item in 0..comptime!(ITEMS_PER_LANE) {
        let position = members.unit * comptime!(ITEMS_PER_LANE) + item;
        let entry = pairs[position as usize];
        let key = pair_high(entry);
        let previous = pair_high(pairs[(max(position, 1) - 1) as usize]);
        let next = pair_high(pairs[min(position + 1, comptime!(TILE) - 1) as usize]);
        let valid = position < total;
        let head = valid && (position == 0 || previous != key);
        let tail = valid && (position + 1 == total || next != key);
        let mut value_first = 0u32;
        let mut value_second = 0u32;
        if valid {
            let index = tile * comptime!(TILE) + pair_low(entry);
            value_first = words.get(input.items + index);
            value_second = words.get(2 * input.items + index);
        }
        first = value_first + select(head, 0u32, first);
        second = value_second + select(head, 0u32, second);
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
    };
    WorkgroupTree::inclusive_scan::<RunTree>(&mut tree, &members);
    let before = (max(members.unit, 1) - 1) as usize;
    let leading = members.unit == 0;
    let carry_first = select(leading, 0u32, tree.firsts[before]);
    let carry_second = select(leading, 0u32, tree.seconds[before]);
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
                runs.firsts[item as usize] + select(carried, carry_first, 0u32),
            );
            words.set(
                layout.second(slot),
                runs.seconds[item as usize] + select(carried, carry_second, 0u32),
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
        words.set(
            layout.bound(bucket, tile),
            bucket_bound(&pairs, count, bucket * comptime!(BUCKET)),
        );
        bucket += comptime!(LANES);
    }
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct CombineInput {
    words: Words,
    sums: Words,
    items: u32,
    tiles: u32,
    keys: u32,
    #[cube(comptime)]
    mode: ScanMode,
}

#[derive(CubeType)]
struct KeyTotals {
    firsts: Array<u32>,
    seconds: Array<u32>,
}

#[cube]
impl KeyTotals {
    fn new() -> KeyTotals {
        let mut totals = KeyTotals {
            firsts: Array::<u32>::new(comptime!(KEYS_PER_LANE as usize)),
            seconds: Array::<u32>::new(comptime!(KEYS_PER_LANE as usize)),
        };
        #[unroll]
        for key in 0..comptime!(KEYS_PER_LANE) {
            totals.firsts[key as usize] = 0u32;
            totals.seconds[key as usize] = 0u32;
        }
        totals
    }

    fn add(&mut self, key: u32, first: u32, second: u32) {
        self.firsts[key as usize] += first;
        self.seconds[key as usize] += second;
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

#[derive(CubeType)]
struct KeysBelow<'a> {
    pairs: &'a Shared<[u64]>,
    target: u32,
}

#[cube]
impl<'a> SortedProbe for KeysBelow<'a> {
    fn precedes(&self, index: u32) -> bool {
        (self.pairs[index as usize] as u32) < self.target
    }
}

#[cube]
fn bucket_bound<'a>(pairs: &'a Shared<[u64]>, count: u32, target: u32) -> u32 {
    let keys = KeysBelow::<'a> { pairs, target };
    partition_point::<KeysBelow<'a>>(&keys, 0u32, count)
}

#[derive(CubeType)]
struct StartsReached<'a> {
    starts: &'a Shared<[u32]>,
    entry: u32,
}

#[cube]
impl<'a> SortedProbe for StartsReached<'a> {
    fn precedes(&self, index: u32) -> bool {
        self.starts[index as usize] <= self.entry
    }
}

#[cube]
fn tile_of<'a>(starts: &'a Shared<[u32]>, tiles: u32, entry: u32) -> u32 {
    let reached = StartsReached::<'a> { starts, entry };
    partition_point::<StartsReached<'a>>(&reached, 1u32, tiles) - 1
}

#[system(threads)]
fn combine_scatter_buckets(input: Config<CombineInput>, members: Members) {
    let input = input.value;
    let words = input.words;
    let mut sums = input.sums;
    let layout = ScatterLayout::new(input.items, input.tiles);
    let bucket = members.group;
    let base = bucket * comptime!(BUCKET);
    let mut cells = Shared::<[u32]>::new_slice(comptime!(CELLS as usize));
    let mut starts = Shared::<[u32]>::new_slice(comptime!(LANES as usize + 1));
    let mut lows = Shared::<[u32]>::new_slice(comptime!(LANES as usize));
    let mut entries = BucketEntries::new();
    let mut totals = KeyTotals::new();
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
                let local = tile_of(&starts, last_tile, global);
                let slot = (first_tile + local) * comptime!(TILE) + lows[local as usize] + global
                    - starts[local as usize];
                entries.keys[entry as usize] = (local << 16) | (words.get(layout.key(slot)) - base);
                entries.firsts[entry as usize] = words.get(layout.first(slot));
                entries.seconds[entry as usize] = words.get(layout.second(slot));
                entry += comptime!(LANES);
            }
            sync_cube();
            let mut step = tile_of(&starts, last_tile, begin);
            let last_step = tile_of(&starts, last_tile, end - 1) + 1;
            while step < last_step {
                let stop_tile = min(step + comptime!(STEP_TILES), last_step);
                let from = max(starts[step as usize], begin) - begin;
                let to = min(starts[stop_tile as usize], end) - begin;
                let mut entry = from + members.unit;
                while entry < to {
                    let packed = entries.keys[entry as usize];
                    let cell = ((packed >> 16) - step) * comptime!(BUCKET) + (packed & 0xffff);
                    cells[cell as usize] = entry + 1;
                    entry += comptime!(LANES);
                }
                sync_cube();
                #[unroll]
                for key in 0..comptime!(KEYS_PER_LANE) {
                    #[unroll]
                    for offset in 0..comptime!(STEP_TILES) {
                        let cell =
                            offset * comptime!(BUCKET) + key * comptime!(LANES) + members.unit;
                        let stored = cells[cell as usize];
                        if stored != 0 {
                            totals.add(
                                key,
                                entries.firsts[(stored - 1) as usize],
                                entries.seconds[(stored - 1) as usize],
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
        if key < input.keys {
            sums.set(2 * key, totals.firsts[at as usize]);
            sums.set(2 * key + 1, totals.seconds[at as usize]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    const SIZES: [ScatterSize; 6] = [
        ScatterSize { items: 1, keys: 1 },
        ScatterSize { items: 33, keys: 5 },
        ScatterSize {
            items: 1500,
            keys: 40,
        },
        ScatterSize {
            items: 5000,
            keys: 3,
        },
        ScatterSize {
            items: 70_000,
            keys: 900,
        },
        ScatterSize {
            items: 9000,
            keys: 5000,
        },
    ];

    struct Tallied {
        words: Vec<u32>,
        sums: Vec<u32>,
    }

    impl Tallied {
        fn of(size: ScatterSize) -> Self {
            let ScatterSize { items, keys } = size;
            let start = Self {
                words: vec![0; ScatterGroups::words(items, keys)],
                sums: vec![0; 2 * keys],
            };
            (0..items).fold(start, |mut tallied, item| {
                let key = (item as u64 * 2_654_435_761 % keys as u64) as usize;
                let first = (item as u64 * 40_503 % 1_000 + 1) as u32;
                let second = (item as u64 * 69_069 % 977) as u32;
                let present = item * 7919 % 5 != 0;
                let counted = u32::from(present);
                tallied.words[item] = counted * (key as u32 + 1);
                tallied.words[items + item] = first;
                tallied.words[2 * items + item] = second;
                tallied.sums[2 * key] += counted * first;
                tallied.sums[2 * key + 1] += counted * second;
                tallied
            })
        }
    }

    #[test]
    fn scatter_groups_sum_each_key_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        SIZES.iter().try_for_each(|&size| {
            let tallied = Tallied::of(size);
            let groups = ScatterGroups::new(&device, size.items, size.keys);
            device.write(&groups.buffer, &tallied.words);
            assert_eq!(
                device.read(&groups.sums(&device))?,
                tallied.sums,
                "{size:?}"
            );
            Ok(())
        })
    }

    #[test]
    fn scatter_strips_sum_together_what_each_sums_alone_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        let groups = ScatterGroups::strip(&device, SIZES);
        let tallied = SIZES.map(Tallied::of);
        groups
            .iter()
            .zip(&tallied)
            .for_each(|(groups, tallied)| device.write(&groups.buffer, &tallied.words));
        let sums = ScatterGroups::sums_of(&device, &groups);
        sums.iter().zip(&tallied).try_for_each(|(sums, tallied)| {
            assert_eq!(device.read(sums)?, tallied.sums);
            Ok(())
        })
    }
}
