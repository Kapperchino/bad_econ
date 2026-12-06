use super::{ScanHierarchy, ScanMode, level_scan, scan_prefix};
use crate::simulation::{
    Device,
    gpu::tensor::word_slice,
    storage::{tiles::Words, words::ceildiv},
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const DIGIT_BITS: u32 = 4;
const MAX_BINS: usize = 1 << DIGIT_BITS;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum OrderSource {
    Keys,
    Sorted,
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation) struct GroupRegions {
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
pub(in crate::simulation) struct Grouped {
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
pub(in crate::simulation) fn store_key(words: &mut Words, item: u32, key: u32) {
    words.set(item, key + 1);
}

#[cube]
pub(in crate::simulation) fn clear_key(words: &mut Words, item: u32) {
    words.set(item, 0);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct GroupedOrder {
    pub items: u32,
    pub region: u32,
}

pub(in crate::simulation) struct KeyGroups {
    pub keys: CubeTensor,
    pub buffer: CubeTensor,
    items: usize,
    groups: usize,
}

#[cube]
pub(in crate::simulation) fn key_bits(limit: u32) -> u32 {
    32 - limit.leading_zeros()
}

#[cube]
pub(in crate::simulation) fn sorted_region(bits: u32) -> u32 {
    (max(ceildiv(bits, DIGIT_BITS), 1) - 1) % 2
}

#[cube]
pub(in crate::simulation) fn group_bound(items: u32) -> u32 {
    4 * items + 1 + 2 * comptime!(MAX_BINS as u32) * ((items + 31) / 32) + 64
}

impl KeyGroups {
    pub fn words(device: &Device, items: usize) -> usize {
        let items = items.max(1);
        let groups = items.div_ceil(device.workgroup as usize);
        ScanHierarchy::new(4 * items + 1, MAX_BINS * groups, device.workgroup, 1).end
    }

    pub fn new(device: &Device, items: usize) -> Self {
        Self::over(device, device.empty(Self::words(device, items)), items)
    }

    pub fn reusing(device: &Device, scratch: &CubeTensor, items: usize) -> Self {
        let words = Self::words(device, items);
        match scratch.meta.num_elements() >= words {
            true => Self::over(device, word_slice(scratch, 0, words), items),
            false => Self::new(device, items),
        }
    }

    pub fn over(device: &Device, buffer: CubeTensor, items: usize) -> Self {
        let items = items.max(1);
        let groups = items.div_ceil(device.workgroup as usize);
        let keys = word_slice(&buffer, 0, items);
        Self {
            keys,
            buffer,
            items,
            groups,
        }
    }

    #[cfg(test)]
    pub fn clear_keys(&self, device: &Device) {
        device.clear(&self.keys);
    }

    pub fn sort(&self, device: &Device, key_bits: u32) -> GroupedOrder {
        let passes = key_bits.div_ceil(DIGIT_BITS).max(1);
        let mode = ScanMode::new(device);
        let tiling = || {
            Tiling::whole(
                ITEMS,
                self.groups * device.workgroup as usize,
                device.workgroup,
            )
        };
        (0..passes).for_each(|pass| {
            let bits = key_bits.saturating_sub(pass * DIGIT_BITS).min(DIGIT_BITS);
            let digits = RadixDigits {
                shift: pass * DIGIT_BITS,
                bins: 1 << bits,
                source: match pass {
                    0 => OrderSource::Keys,
                    _ => OrderSource::Sorted,
                },
                origin: (pass + 1) % 2,
                target: pass % 2,
                mode,
            };
            RadixRank::launch_tiled(device, tiling(), |_| RadixInputLaunch {
                buffer: self.buffer.buffer_arg(),
                items: self.items as u32,
                groups: self.groups as u32,
                shift: digits.shift,
                bins: digits.bins,
                source: digits.source,
                origin: digits.origin,
                target: digits.target,
                mode: digits.mode,
            });
            level_scan(
                device,
                &self.buffer,
                4 * self.items + 1,
                digits.bins as usize * self.groups,
            );
            RadixScatter::launch_tiled(device, tiling(), |_| RadixInputLaunch {
                buffer: self.buffer.buffer_arg(),
                items: self.items as u32,
                groups: self.groups as u32,
                shift: digits.shift,
                bins: digits.bins,
                source: digits.source,
                origin: digits.origin,
                target: digits.target,
                mode: digits.mode,
            });
        });
        GroupedOrder {
            items: self.items as u32,
            region: (passes - 1) % 2,
        }
    }
}

#[derive(Clone, Copy)]
struct RadixDigits {
    shift: u32,
    bins: u32,
    source: OrderSource,
    origin: u32,
    target: u32,
    mode: ScanMode,
}

#[derive(CubeType, CubeLaunch)]
struct RadixInput {
    buffer: Box<[u32]>,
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
            digit: ((stored - 1) >> shift) & comptime!(MAX_BINS as u32 - 1),
            present: stored != 0,
        }
    }
}

struct RadixRank;

#[cube]
impl Kernel for RadixRank {
    type Input = RadixInput;

    fn execute(input: RadixInput, space: &Partitioning) {
        let mut words = Words::buffer(&input.buffer);
        let regions = GroupRegions::new(input.items);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let entry = RadixItem::load(
                    &words,
                    &regions,
                    members.item,
                    input.shift,
                    input.origin,
                    comptime!(input.source),
                );
                let occupied = match comptime!(input.source) {
                    OrderSource::Keys => super::reduce::<u32>(
                        u32::cast_from(entry.present),
                        comptime!(super::Reduction::Maximum),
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
                        let prefix =
                            scan_prefix(u32::cast_from(selected), comptime!(input.mode), &members);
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
        }
    }
}

struct RadixScatter;

#[cube]
impl Kernel for RadixScatter {
    type Input = RadixInput;

    fn execute(input: RadixInput, space: &Partitioning) {
        let mut words = Words::buffer(&input.buffer);
        let regions = GroupRegions::new(input.items);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let entry = RadixItem::load(
                    &words,
                    &regions,
                    members.item,
                    input.shift,
                    input.origin,
                    comptime!(input.source),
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn key_groups_sort_stably_and_skip_absent_items_on_gpu() -> Result<()> {
        for workgroup in [32, 64, 256] {
            let device = crate::simulation::tests::device(workgroup)?;
            for (items, bits) in [
                (1usize, 1u32),
                (33, 0),
                (300, 5),
                (5000, 12),
                (70_000, 17),
                (300_000, 20),
            ] {
                let groups = KeyGroups::new(&device, items);
                groups.clear_keys(&device);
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
