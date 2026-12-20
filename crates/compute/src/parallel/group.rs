use super::{
    Reduction, ScanHierarchy, ScanMode,
    crew::{self, Chunk, RowPass, RowSorter, hand_over, one_crew},
    level_scan, reduce, scan_prefix,
};
use crate::storage::strip::Strip;
use crate::{
    Device,
    gpu::tensor::word_slice,
    storage::tiles::Words,
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const DIGIT_BITS: u32 = 4;
const MAX_BINS: usize = 1 << DIGIT_BITS;
const CREW_ITEMS: usize = 1 << 13;
const CREW_LISTINGS: usize = 1 << 14;
const LISTED: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortRoute {
    Crew,
    Groups,
}

impl SortRoute {
    fn new(items: usize, key_bits: u32) -> Self {
        match (items, key_bits) {
            (..=CREW_ITEMS, _) | (..=CREW_LISTINGS, 0) => Self::Crew,
            _ => Self::Groups,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum OrderSource {
    Keys,
    Sorted,
}

#[derive(CubeType, Clone, Copy)]
pub(crate) struct GroupRegions {
    items: u32,
}

#[cube]
impl GroupRegions {
    pub fn new(items: u32) -> GroupRegions {
        GroupRegions { items }
    }

    pub fn key(&self, item: u32) -> u32 {
        item
    }

    pub fn order(&self, region: u32) -> u32 {
        (1 + region) * self.items
    }

    fn rank(&self, slot: u32) -> u32 {
        3 * self.items + slot
    }

    pub fn total(&self) -> u32 {
        4 * self.items
    }

    fn counts(&self) -> u32 {
        4 * self.items + 1
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct Grouped {
    regions: GroupRegions,
    order: u32,
}

#[cube]
impl Grouped {
    pub fn new(items: u32, region: u32) -> Grouped {
        let regions = GroupRegions::new(items);
        let order = regions.order(region);
        Grouped { regions, order }
    }

    pub fn count(&self, words: &Words) -> u32 {
        words.get(self.regions.total())
    }

    pub fn item(&self, words: &Words, position: u32) -> u32 {
        words.get(self.order + position)
    }

    pub fn key(&self, words: &Words, position: u32) -> u32 {
        words.get(self.regions.key(self.item(words, position))) - 1
    }

    pub fn first(&self, words: &Words, position: u32) -> bool {
        let mut first = position == 0;
        if position > 0 {
            first = self.key(words, position - 1) != self.key(words, position);
        }
        first
    }

    pub fn spare(&self, slot: u32) -> u32 {
        self.regions.rank(slot)
    }

    pub fn last(&self, words: &Words, position: u32) -> bool {
        let mut last = position + 1 >= self.count(words);
        if !last {
            last = self.key(words, position + 1) != self.key(words, position);
        }
        last
    }
}

#[cube]
pub fn store_key(words: &mut Words, item: u32, key: u32) {
    words.set(item, key + 1);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupedOrder {
    pub items: u32,
    pub region: u32,
}

impl GroupedOrder {
    pub fn start(self) -> usize {
        (1 + self.region as usize) * self.items as usize
    }

    pub fn total(self) -> usize {
        4 * self.items as usize
    }
}

#[derive(Clone)]
pub struct KeyGroups {
    pub keys: CubeTensor,
    pub buffer: CubeTensor,
    items: usize,
    groups: usize,
}

pub fn key_bits(limit: usize) -> u32 {
    usize::BITS - limit.leading_zeros()
}

impl KeyGroups {
    pub fn words(device: &Device, items: usize) -> usize {
        let items = items.max(1);
        let groups = items.div_ceil(device.workgroup() as usize);
        ScanHierarchy::new(4 * items + 1, MAX_BINS * groups, device.workgroup(), 1).end
    }

    pub fn new(device: &Device, items: usize) -> Self {
        Self::over(device, device.empty(Self::words(device, items)), items)
    }

    pub fn strip(device: &Device, items: impl IntoIterator<Item = usize>) -> Vec<Self> {
        let items = items.into_iter().collect::<Vec<_>>();
        let strip = Strip::new(
            device,
            items.iter().map(|&items| Self::words(device, items)),
        );
        items
            .into_iter()
            .zip(strip.parts())
            .map(|(items, buffer)| Self::over(device, buffer, items))
            .collect()
    }

    pub fn over(device: &Device, buffer: CubeTensor, items: usize) -> Self {
        let items = items.max(1);
        let groups = items.div_ceil(device.workgroup() as usize);
        let keys = word_slice(&buffer, 0, items);
        Self {
            keys,
            buffer,
            items,
            groups,
        }
    }

    pub fn route(&self, key_bits: u32) -> SortRoute {
        SortRoute::new(self.items, key_bits)
    }

    pub fn items(&self) -> usize {
        self.items
    }

    pub fn crew_passes(key_bits: u32) -> u32 {
        key_bits.div_ceil(crew::DIGIT_BITS)
    }

    fn crew_order(&self, key_bits: u32) -> GroupedOrder {
        GroupedOrder {
            items: self.items as u32,
            region: (Self::crew_passes(key_bits) + LISTED) % 2,
        }
    }

    pub fn order(&self, key_bits: u32) -> GroupedOrder {
        match self.route(key_bits) {
            SortRoute::Crew => self.crew_order(key_bits),
            SortRoute::Groups => GroupedOrder {
                items: self.items as u32,
                region: (Self::group_passes(key_bits) - 1) % 2,
            },
        }
    }

    fn group_passes(key_bits: u32) -> u32 {
        key_bits.div_ceil(DIGIT_BITS).max(1)
    }

    pub fn sort(&self, device: &Device, key_bits: u32) -> GroupedOrder {
        match self.route(key_bits) {
            SortRoute::Crew => self.sort_by_crew(device, key_bits),
            SortRoute::Groups => self.sort_by_groups(device, key_bits),
        }
    }

    fn sort_by_crew(&self, device: &Device, key_bits: u32) -> GroupedOrder {
        let passes = Self::crew_passes(key_bits);
        dispatch(
            device,
            sort_by_crew,
            one_crew(),
            CrewSortInputLaunch {
                buffer: self.buffer.buffer_arg(),
                items: self.items as u32,
                passes,
            },
        );
        self.crew_order(key_bits)
    }

    fn sort_by_groups(&self, device: &Device, key_bits: u32) -> GroupedOrder {
        let passes = Self::group_passes(key_bits);
        let mode = ScanMode::new(device);
        let tiling = || Tiling::items(self.groups * device.workgroup() as usize);
        (0..passes).for_each(|pass| {
            let bits = key_bits.saturating_sub(pass * DIGIT_BITS).min(DIGIT_BITS);
            let bins = 1 << bits;
            let input = || RadixInputLaunch {
                buffer: self.buffer.buffer_arg(),
                items: self.items as u32,
                groups: self.groups as u32,
                shift: pass * DIGIT_BITS,
                bins,
                source: match pass {
                    0 => OrderSource::Keys,
                    _ => OrderSource::Sorted,
                },
                origin: (pass + 1) % 2,
                target: pass % 2,
                mode,
            };
            dispatch(device, rank_digits, tiling(), input());
            level_scan(
                device,
                &self.buffer,
                4 * self.items + 1,
                bins as usize * self.groups,
            );
            dispatch(device, scatter_digits, tiling(), input());
        });
        self.order(key_bits)
    }
}

#[derive(CubeType, CubeLaunch)]
struct CrewSortInput {
    buffer: Words,
    items: u32,
    passes: u32,
}

#[cube]
pub trait CrewKeys: CubeType {
    fn settle(&mut self, words: &mut Words, item: u32) -> u32;
}

#[derive(CubeType)]
struct StoredKeys {
    items: u32,
}

#[cube]
impl CrewKeys for StoredKeys {
    fn settle(&mut self, words: &mut Words, item: u32) -> u32 {
        words.get(GroupRegions::new(self.items).key(item))
    }
}

#[system(threads)]
fn sort_by_crew(input: Config<CrewSortInput>, members: Members) {
    let input = input.value;
    let mut words = input.buffer;
    let mut keys = StoredKeys { items: input.items };
    sort_in_crew::<StoredKeys>(&mut keys, &mut words, input.items, input.passes, &members);
}

#[cube]
pub fn sort_in_crew<K: CrewKeys>(
    keys: &mut K,
    words: &mut Words,
    items: u32,
    passes: u32,
    members: &Members,
) {
    let regions = GroupRegions::new(items);
    let mut sorter = RowSorter::idle();
    let chunk = Chunk::of(items, members);
    let mut present = 0u32;
    for item in chunk.start..chunk.end {
        present += u32::cast_from(keys.settle(words, item) != 0);
    }
    let prefix = sorter.tally.prefix(present, members);
    let mut next = regions.order(LISTED) + prefix.inclusive - present;
    for item in chunk.start..chunk.end {
        if words.get(regions.key(item)) != 0 {
            words.set(next, item);
            next += 1;
        }
    }
    if members.unit == 0 {
        words.set(regions.total(), prefix.total);
    }
    hand_over();
    for pass in 0..passes {
        sorter.pass(
            words,
            regions.key(0),
            comptime!(1u32),
            RowPass {
                source: regions.order((pass + LISTED) % 2),
                target: regions.order(pass % 2),
                count: prefix.total,
                shift: pass * crew::DIGIT_BITS,
            },
            members,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct RadixInput {
    buffer: Words,
    items: u32,
    groups: u32,
    shift: u32,
    #[cube(comptime)]
    bins: u32,
    #[cube(comptime)]
    source: OrderSource,
    origin: u32,
    target: u32,
    #[cube(comptime)]
    mode: ScanMode,
}

#[derive(CubeType, Clone, Copy)]
struct RadixItem {
    slot: u32,
    item: u32,
    digit: u32,
    present: bool,
}

#[cube]
impl RadixItem {
    fn load(
        words: &Words,
        regions: &GroupRegions,
        slot: u32,
        shift: u32,
        origin: u32,
        #[comptime] source: OrderSource,
        #[comptime] bins: u32,
    ) -> RadixItem {
        let mut item = slot;
        let mut stored = 0u32;
        match comptime!(source) {
            OrderSource::Keys => {
                if slot < regions.items {
                    stored = words.get(regions.key(slot));
                }
            }
            OrderSource::Sorted => {
                if slot < words.get(regions.total()) {
                    item = words.get(regions.order(origin) + slot);
                    stored = words.get(regions.key(item));
                }
            }
        }
        RadixItem {
            slot,
            item,
            digit: ((stored - 1) >> shift) & comptime!(bins - 1),
            present: stored != 0,
        }
    }
}

#[system(threads)]
fn rank_digits(input: Config<RadixInput>, members: Members) {
    let input = input.value;
    let mut words = input.buffer;
    let regions = GroupRegions::new(input.items);
    let entry = RadixItem::load(
        &words,
        &regions,
        members.item,
        input.shift,
        input.origin,
        comptime!(input.source),
        comptime!(input.bins),
    );
    let occupied = match comptime!(input.source) {
        OrderSource::Keys => reduce::<u32>(
            u32::cast_from(entry.present),
            comptime!(Reduction::Maximum),
            &members,
        ),
        OrderSource::Sorted => {
            u32::cast_from(members.group * members.width < words.get(regions.total()))
        }
    };
    let bins = comptime!(input.bins);
    if occupied == 0 {
        if members.unit == 0 {
            #[unroll]
            for bin in 0..bins {
                words.set(regions.counts() + bin * input.groups + members.group, 0);
            }
        }
    } else {
        let mut rank = 0u32;
        #[unroll]
        for bin in 0..bins {
            let selected = entry.present && entry.digit == bin;
            let prefix = scan_prefix(u32::cast_from(selected), comptime!(input.mode), &members);
            rank = select(selected, prefix.inclusive - 1, rank);
            if members.unit == 0 {
                words.set(
                    regions.counts() + bin * input.groups + members.group,
                    prefix.total,
                );
            }
        }
        if entry.present {
            words.set(regions.rank(entry.slot), rank);
        }
    }
}

#[system(threads)]
fn scatter_digits(input: Config<RadixInput>, members: Members) {
    let input = input.value;
    let mut words = input.buffer;
    let regions = GroupRegions::new(input.items);
    let entry = RadixItem::load(
        &words,
        &regions,
        members.item,
        input.shift,
        input.origin,
        comptime!(input.source),
        comptime!(input.bins),
    );
    if entry.present {
        let index = entry.digit * input.groups + members.group;
        let preceding = words.get(regions.counts() + max(index, 1) - 1);
        let base = select(index == 0, 0u32, preceding);
        words.set(
            regions.order(input.target) + base + words.get(regions.rank(entry.slot)),
            entry.item,
        );
    }
    if comptime!(input.source == OrderSource::Keys) && members.item == 0 {
        words.set(
            regions.total(),
            words.get(regions.counts() + input.bins * input.groups - 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn key_groups_sort_stably_and_skip_absent_items_on_gpu() -> Result<()> {
        for workgroup in [32, 64, 256] {
            let device = crate::testing::device(workgroup)?;
            for (items, bits) in [
                (1usize, 1u32),
                (33, 0),
                (300, 5),
                (5000, 12),
                (70_000, 0),
                (70_000, 17),
                (300_000, 20),
            ] {
                let groups = KeyGroups::new(&device, items);
                device.clear(&groups.keys);
                let keys = (0..items)
                    .map(|item| match (item * 7919) % 11 {
                        0 => 0,
                        _ => ((item as u64 * 2_654_435_761) % (1u64 << bits).max(1)) as u32 + 1,
                    })
                    .collect::<Vec<_>>();
                device.write(&groups.keys, &keys);
                let order = groups.sort(&device, bits);
                let words = device.read(&groups.buffer)?;
                let mut expected = (0..items as u32)
                    .filter(|&item| keys[item as usize] != 0)
                    .collect::<Vec<_>>();
                expected.sort_by_key(|&item| keys[item as usize]);
                let total = words[4 * items] as usize;
                let start = (1 + order.region as usize) * items;
                assert_eq!(
                    total,
                    expected.len(),
                    "workgroup {workgroup}, items {items}"
                );
                assert_eq!(
                    words[start..start + total],
                    expected,
                    "workgroup {workgroup}, items {items}, bits {bits}"
                );
            }
        }
        Ok(())
    }
}
