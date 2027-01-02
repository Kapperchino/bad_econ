use super::crew::RowPass;
mod repair;
use super::{
    ScanHierarchy,
    crew::{CREW, Chunk, DIGIT_BITS, RowSorter, hand_over, one_crew},
    scan,
};
use crate::GpuBuffer;
use crate::{
    Device,
    gpu::tensor::word_slice,
    storage::{strip::Strip, tiles::Words},
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use bad_econ_compute::kernel::prelude::*;
pub use repair::LIMIT as REPAIR_LIMIT;
use repair::Repair;

const HAND: u32 = 8;
const TILE: u32 = CREW * HAND;
const HELD: u32 = 1 << 31;
const TILE_DIGIT_BITS: u32 = 2 * DIGIT_BITS;
const MAX_BINS: usize = 1 << TILE_DIGIT_BITS;
const _: () = assert!(MAX_BINS <= CREW as usize);
const CREW_ITEMS: usize = 1 << 13;
const CREW_LISTINGS: usize = 1 << 16;
const LISTED: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortRoute {
    Crew,
    Groups,
}

impl SortRoute {
    pub fn new(items: usize, key_bits: u32) -> Self {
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

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum DigitWidth {
    Narrow,
    Wide,
}

impl DigitWidth {
    fn holding(bits: u32) -> Self {
        match bits {
            ..=DIGIT_BITS => Self::Narrow,
            _ => Self::Wide,
        }
    }

    const fn passes(self) -> u32 {
        match self {
            Self::Narrow => 1,
            Self::Wide => 2,
        }
    }

    const fn bins(self) -> u32 {
        1 << (self.passes() * DIGIT_BITS)
    }
}

#[derive(KernelType, Clone, Copy)]
pub(crate) struct GroupRegions {
    items: u32,
}

#[device_fn]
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

#[derive(KernelType, Clone, Copy)]
pub struct Grouped {
    regions: GroupRegions,
    order: u32,
}

#[device_fn]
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

#[device_fn]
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
    pub keys: GpuBuffer,
    pub buffer: GpuBuffer,
    items: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arranged {
    AsListed,
    In(u32),
}

impl Arranged {
    fn region(self) -> u32 {
        match self {
            Self::AsListed => LISTED,
            Self::In(region) => region,
        }
    }

    fn next(self) -> Self {
        Self::In((self.region() + 1) % 2)
    }
}

pub fn key_bits(limit: usize) -> u32 {
    usize::BITS - limit.leading_zeros()
}

impl KeyGroups {
    fn tiles(items: usize) -> usize {
        items.div_ceil(TILE as usize)
    }

    pub fn words(device: &Device, items: usize) -> usize {
        let items = items.max(1);
        ScanHierarchy::new(
            4 * items + 1,
            MAX_BINS * Self::tiles(items),
            device.workgroup(),
            1,
        )
        .end
    }

    pub fn new(device: &Device, items: usize) -> Self {
        Self::over(device.empty(Self::words(device, items)), items)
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
            .map(|(items, buffer)| Self::over(buffer, items))
            .collect()
    }

    pub fn over(buffer: GpuBuffer, items: usize) -> Self {
        let items = items.max(1);
        Self {
            keys: word_slice(&buffer, 0, items),
            buffer,
            items,
        }
    }

    pub fn route(&self, key_bits: u32) -> SortRoute {
        SortRoute::new(self.items, key_bits)
    }

    pub fn items(&self) -> usize {
        self.items
    }

    pub fn crew_passes(key_bits: u32) -> u32 {
        key_bits.div_ceil(DIGIT_BITS)
    }

    fn group_passes(key_bits: u32) -> u32 {
        key_bits.div_ceil(TILE_DIGIT_BITS).max(1)
    }

    pub fn order(&self, key_bits: u32) -> GroupedOrder {
        GroupedOrder {
            items: self.items as u32,
            region: match self.route(key_bits) {
                SortRoute::Crew => (Self::crew_passes(key_bits) + LISTED) % 2,
                SortRoute::Groups => (Self::group_passes(key_bits) - 1) % 2,
            },
        }
    }

    pub fn sort(&self, device: &Device, key_bits: u32) -> GroupedOrder {
        match self.route(key_bits) {
            SortRoute::Crew => self.sort_by_crew(device, key_bits),
            SortRoute::Groups => self.sort_by_groups(device, key_bits),
        }
        self.order(key_bits)
    }

    fn sort_by_crew(&self, device: &Device, key_bits: u32) {
        dispatch(
            device,
            sort_by_crew,
            one_crew(),
            CrewSortInputLaunch {
                buffer: self.buffer.buffer_arg(),
                items: self.items as u32,
                passes: Self::crew_passes(key_bits),
            },
        );
    }

    pub fn sort_words(
        &self,
        device: &Device,
        widths: &[u32],
        load: impl Fn(usize),
    ) -> GroupedOrder {
        match widths {
            [width] => {
                load(0);
                self.sort(device, *width)
            }
            _ => GroupedOrder {
                items: self.items as u32,
                region: widths
                    .iter()
                    .enumerate()
                    .fold(Arranged::AsListed, |arranged, (word, &width)| {
                        load(word);
                        self.sort_digits(device, width, arranged, None)
                    })
                    .region(),
            },
        }
    }

    fn sort_by_groups(&self, device: &Device, key_bits: u32) {
        self.sort_digits(device, key_bits, Arranged::AsListed, None);
    }

    pub fn repair_required(
        &self,
        device: &Device,
        key_bits: u32,
        previous: &GpuBuffer,
    ) -> GpuBuffer {
        assert_eq!(self.route(key_bits), SortRoute::Groups);
        let repair = Repair::prepare(device, self, previous, self.order(key_bits));
        self.sort_digits(device, key_bits, Arranged::AsListed, Some(&repair));
        repair.decisions().clone()
    }

    fn sort_digits(
        &self,
        device: &Device,
        key_bits: u32,
        arranged: Arranged,
        repair: Option<&Repair>,
    ) -> Arranged {
        let tiles = Self::tiles(self.items);
        (0..Self::group_passes(key_bits)).fold(arranged, |arranged, pass| {
            let sorted = arranged.next();
            let shift = pass * TILE_DIGIT_BITS;
            let digits = DigitWidth::holding(key_bits.saturating_sub(shift));
            let input = || RadixInputLaunch {
                buffer: self.buffer.buffer_arg(),
                items: self.items as u32,
                tiles: tiles as u32,
                shift,
                digits,
                source: match arranged {
                    Arranged::AsListed => OrderSource::Keys,
                    Arranged::In(_) => OrderSource::Sorted,
                },
                origin: arranged.region(),
                target: sorted.region(),
            };
            dispatch(
                device,
                rank_digits,
                {
                    let grid = Tiling::whole(tiles * CREW as usize, CREW).sharing(self.items);
                    match repair {
                        Some(route) => route.tiles(grid),
                        None => grid,
                    }
                },
                input(),
            );
            scan(
                device,
                &self.buffer,
                4 * self.items + 1,
                digits.bins() as usize * tiles,
            );
            let grid = Tiling::items(self.items);
            dispatch(
                device,
                scatter_digits,
                match repair {
                    Some(route) => route.rows(grid),
                    None => grid,
                },
                input(),
            );
            sorted
        })
    }
}

#[derive(KernelType, KernelArgs)]
struct CrewSortInput {
    buffer: Words,
    items: u32,
    passes: u32,
}

#[device_fn]
pub trait CrewKeys: KernelType {
    fn settle(&mut self, words: &mut Words, item: u32) -> u32;
}

#[derive(KernelType)]
struct StoredKeys {
    items: u32,
}

#[device_fn]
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

#[device_fn]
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
                shift: pass * DIGIT_BITS,
            },
            members,
        );
    }
}

#[derive(KernelType, KernelArgs)]
struct RadixInput {
    buffer: Words,
    items: u32,
    tiles: u32,
    shift: u32,
    #[fixed]
    digits: DigitWidth,
    #[fixed]
    source: OrderSource,
    origin: u32,
    target: u32,
}

#[derive(KernelType, Clone, Copy)]
struct RadixItem {
    slot: u32,
    item: u32,
    digit: u32,
    present: bool,
}

#[device_fn]
impl RadixItem {
    fn load(input: &RadixInput, regions: &GroupRegions, slot: u32) -> RadixItem {
        let words = &input.buffer;
        let mut item = slot;
        let mut stored = 0u32;
        match comptime!(input.source) {
            OrderSource::Keys => {
                if slot < regions.items {
                    stored = words.get(regions.key(slot));
                }
            }
            OrderSource::Sorted => {
                if slot < words.get(regions.total()) {
                    item = words.get(regions.order(input.origin) + slot);
                    stored = words.get(regions.key(item));
                }
            }
        }
        RadixItem {
            slot,
            item,
            digit: ((stored - 1) >> input.shift) & comptime!(input.digits.bins() - 1),
            present: stored != 0,
        }
    }
}

#[derive(KernelType)]
struct DigitRuns {
    firsts: Shared<[u32]>,
    ends: Shared<[u32]>,
}

#[device_fn]
impl DigitRuns {
    fn none(members: &Members) -> DigitRuns {
        let mut runs = DigitRuns {
            firsts: Shared::<[u32]>::new_slice(MAX_BINS),
            ends: Shared::<[u32]>::new_slice(MAX_BINS),
        };
        if members.unit < comptime!(MAX_BINS as u32) {
            runs.firsts[members.unit as usize] = 0u32;
            runs.ends[members.unit as usize] = 0u32;
        }
        sync_group();
        runs
    }

    fn mark(&mut self, bench: &Shared<[u32]>, place: u32, total: u32) {
        let digit = card_digit(bench[place as usize]);
        if place == 0 || card_digit(bench[(max(place, 1) - 1) as usize]) != digit {
            self.firsts[digit as usize] = place;
        }
        if place + 1 == total
            || card_digit(bench[min(place + 1, comptime!(TILE) - 1) as usize]) != digit
        {
            self.ends[digit as usize] = place + 1;
        }
    }
}

const CARD_DIGIT: u32 = 16;
const CARD_SLOT: u32 = (1 << CARD_DIGIT) - 1;

#[device_fn]
fn card(entry: &RadixItem, start: u32) -> u32 {
    select(
        entry.present,
        comptime!(HELD) | (entry.digit << CARD_DIGIT) | (entry.slot - start),
        0u32,
    )
}

#[device_fn]
fn card_digit(card: u32) -> u32 {
    (card >> CARD_DIGIT) & comptime!(MAX_BINS as u32 - 1)
}

#[system(threads)]
fn rank_digits(input: Config<RadixInput>, members: Members) {
    let input = input.value;
    let regions = GroupRegions::new(input.items);
    let start = members.group * comptime!(TILE);
    let mut sorter = RowSorter::idle();
    let mut bench = Shared::<[u32]>::new_slice(comptime!(TILE as usize));
    let mut hand = Array::<u32>::new(comptime!(HAND as usize));
    #[unroll]
    for at in 0..comptime!(HAND) {
        let slot = start + members.unit * comptime!(HAND) + at;
        hand[at as usize] = card(&RadixItem::load(&input, &regions, slot), start);
    }
    let mut total = 0u32;
    #[unroll]
    for pass in 0..comptime!(input.digits.passes()) {
        total = sorter.settle(
            &mut bench,
            &mut hand,
            comptime!(HAND),
            CARD_DIGIT + pass * DIGIT_BITS,
            &members,
        );
    }
    let mut runs = DigitRuns::none(&members);
    #[unroll]
    for at in 0..comptime!(HAND) {
        let place = members.unit * comptime!(HAND) + at;
        if place < total {
            runs.mark(&bench, place, total);
        }
    }
    sync_group();
    let mut words = input.buffer;
    #[unroll]
    for at in 0..comptime!(HAND) {
        let held = hand[at as usize];
        if held != 0 {
            let place = members.unit * comptime!(HAND) + at;
            let slot = start + (held & CARD_SLOT);
            words.set(
                regions.rank(slot),
                place - runs.firsts[card_digit(held) as usize],
            );
        }
    }
    let bin = members.unit;
    if bin < comptime!(input.digits.bins()) {
        words.set(
            regions.counts() + bin * input.tiles + members.group,
            runs.ends[bin as usize] - runs.firsts[bin as usize],
        );
    }
}

#[system(threads)]
fn scatter_digits(input: Config<RadixInput>, members: Members) {
    let input = input.value;
    let regions = GroupRegions::new(input.items);
    let entry = RadixItem::load(&input, &regions, members.item);
    let mut words = input.buffer;
    if entry.present {
        let index = entry.digit * input.tiles + entry.slot / comptime!(TILE);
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
            words.get(regions.counts() + comptime!(input.digits.bins()) * input.tiles - 1),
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
                (40_000, 0),
                (CREW_LISTINGS, 0),
                (CREW_LISTINGS + 1, 0),
                (70_000, 0),
                (70_000, 17),
                (300_000, 20),
                (65_537 * 32, 20),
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
