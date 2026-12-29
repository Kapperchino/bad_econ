use super::rows::{Records, RecordsLaunch, RowCount, RowCountLaunch};
use crate::stream::{Counts, FieldSpan, Record, StreamStore};
use crate::system;
use anyhow::Result;
use bad_econ_compute::system::FrameArg;
use bad_econ_compute::{
    Device,
    gpu::device::WordRange,
    parallel::group::{
        CrewKeys, CrewKeysExpand, Grouped, GroupedOrder, KeyGroups, SortRoute, sort_in_crew,
    },
    parallel::{ScanHierarchy, ScanMode, crew::CREW, scan, scan_prefix},
    storage::tiles::Words,
    system::{AsBufferArg, Chain, Config, Instance, Members, Rows, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OrderKey {
    Emitted,
    Field(FieldSpan),
    Listed(FieldSpan),
    Spot {
        x: FieldSpan,
        y: FieldSpan,
        side: u32,
    },
    Area {
        home: FieldSpan,
    },
    Lot {
        home: FieldSpan,
        shift: u32,
    },
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct KeySource {
    flags: Words,
    rows: Records,
    count: RowCount,
    areas: Words,
    limit: u32,
    #[cube(comptime)]
    key: OrderKey,
}

#[derive(CubeType, CubeLaunch)]
struct KeyInput {
    source: KeySource,
    keys: Words,
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct KeyedSortInput {
    source: KeySource,
    buffer: Words,
    items: u32,
    passes: u32,
}

#[cube]
impl KeySource {
    fn stored(&self, row: u32, value: u32) -> u32 {
        select(row < self.count.get(), min(value, self.limit) + 1, 0u32)
    }

    fn key(&self, row: u32) -> u32 {
        match comptime!(self.key) {
            OrderKey::Emitted => self.flags.get(row),
            OrderKey::Field(field) => self.stored(row, self.rows.word(row, field)),
            OrderKey::Listed(field) => select(
                self.flags.get(row) != 0,
                min(self.rows.word(row, field), self.limit) + 1,
                0u32,
            ),
            OrderKey::Spot { x, y, side } => {
                self.stored(row, self.rows.word(row, x) * side + self.rows.word(row, y))
            }
            OrderKey::Area { home } => {
                let mut area = 0u32;
                if row < self.count.get() {
                    area = self.areas.get(self.rows.word(row, home));
                }
                self.stored(row, area)
            }
            OrderKey::Lot { home, shift } => {
                self.stored(row, self.rows.word(row, home) >> comptime!(shift))
            }
        }
    }
}

#[cube]
impl CrewKeys for KeySource {
    fn settle(&mut self, words: &mut Words, item: u32) -> u32 {
        let mut stored = words.get(item);
        if item < self.rows.capacity() {
            stored = self.key(item);
            words.set(item, stored);
        }
        stored
    }
}

#[system(threads)]
fn fill_keys(input: Config<KeyInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.source.rows.capacity() {
        let stored = input.source.key(row);
        input.keys.set(row, stored);
    }
}

#[system(threads)]
fn fill_and_sort_keys(input: Config<KeyedSortInput>, members: Members) {
    let mut input = input.value;
    sort_in_crew::<KeySource>(
        &mut input.source,
        &mut input.buffer,
        input.items,
        input.passes,
        &members,
    );
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct GatherInput {
    order: Words,
    source: Records,
    target: Records,
    count: RowCount,
    items: u32,
    region: u32,
    span: u32,
    #[cube(comptime)]
    fields: Arc<[FieldSpan]>,
}

#[system(threads)]
fn gather_rows(input: Config<GatherInput>, members: Members) {
    let mut input = input.value;
    let order = Grouped::new(input.items, input.region);
    let count = min(order.count(&input.order), input.target.capacity());
    let position = members.item;
    if position < count {
        let row = order.item(&input.order, position);
        input.target.copy(
            position,
            &input.source,
            row,
            comptime!(input.fields.clone()),
        );
    }
    if position == 0 {
        input.count.publish(count, input.span);
    }
}

fn key_limit(bits: u32) -> u32 {
    (1u32.checked_shl(bits).unwrap_or(u32::MAX) - 1).min(u32::MAX - 1)
}

pub(super) struct Keying {
    pub counts: Counts,
    pub stream: StreamStore,
    pub areas: CubeTensor,
    pub key: OrderKey,
    pub key_bits: u32,
    pub groups: KeyGroups,
}

impl Keying {
    pub fn order(&self) -> GroupedOrder {
        self.groups.order(self.key_bits)
    }

    pub fn sort_all(device: &Device, keyings: &[Self]) {
        let (crewed, grouped) = keyings.iter().partition::<Vec<_>, _>(|keying| {
            keying.groups.route(keying.key_bits) == SortRoute::Crew
        });
        Chain::on(device)
            .crews(fill_and_sort_keys)
            .launch(crewed.into_iter().map(|keying| {
                Instance::counting([Rows::shared_by(1, keying.groups.items())])
                    .with::<KeyedSortInput>(keying.sorting())
            }));
        grouped
            .into_iter()
            .for_each(|keying| keying.sort_groups(device));
    }

    fn sort_groups(&self, device: &Device) {
        dispatch(
            device,
            fill_keys,
            Tiling::items(self.groups.items()),
            KeyInputLaunch {
                source: self.source(),
                keys: self.groups.keys.buffer_arg(),
            },
        );
        self.groups.sort(device, self.key_bits);
    }

    fn source(&self) -> KeySourceLaunch {
        KeySourceLaunch {
            flags: self.stream.flags().buffer_arg(),
            rows: RecordsLaunch::of(&self.stream),
            count: RowCountLaunch::of(&self.counts, &self.stream),
            areas: self.areas.buffer_arg(),
            limit: key_limit(self.key_bits),
            key: self.key,
        }
    }

    fn sorting(&self) -> KeyedSortInputLaunch {
        KeyedSortInputLaunch {
            source: self.source(),
            buffer: self.groups.buffer.buffer_arg(),
            items: self.groups.items() as u32,
            passes: KeyGroups::crew_passes(self.key_bits),
        }
    }
}

pub struct Ordering {
    pub groups: KeyGroups,
    pub order: GroupedOrder,
}

impl Ordering {
    pub(super) fn counted(&self) -> WordRange<'_> {
        WordRange {
            tensor: &self.groups.buffer,
            start: 4 * self.order.items as usize,
            words: 1,
        }
    }

    pub(super) fn counts(device: &Device, orderings: &[Self]) -> Result<Vec<usize>> {
        let counts = device.read_batch(orderings.iter().map(Self::counted))?;
        Ok(counts.iter().map(|count| count[0] as usize).collect())
    }

    pub(super) fn emitted<'a>(
        device: &Device,
        listed: impl IntoIterator<Item = &'a StreamStore>,
    ) -> Vec<Self> {
        let areas = device.blank();
        let counts = Counts::unset(device, 1);
        let streams = listed.into_iter().collect::<Vec<_>>();
        let groups = KeyGroups::strip(device, streams.iter().map(|stream| stream.capacity));
        let keyings = streams
            .into_iter()
            .zip(groups)
            .map(|(stream, groups)| Keying {
                counts: counts.clone(),
                stream: StreamStore {
                    slot: 0,
                    ..stream.clone()
                },
                areas: areas.clone(),
                key: OrderKey::Emitted,
                key_bits: 0,
                groups,
            })
            .collect::<Vec<_>>();
        Keying::sort_all(device, &keyings);
        keyings
            .into_iter()
            .map(|keying| Self {
                order: keying.order(),
                groups: keying.groups,
            })
            .collect()
    }
}

impl GatherInputLaunch {
    fn of<R: Record>(
        device: &Device,
        counts: &Counts,
        ordering: &Ordering,
        source: &StreamStore,
        target: &StreamStore,
    ) -> Self {
        Self {
            order: ordering.groups.buffer.buffer_arg(),
            source: RecordsLaunch::of(source),
            target: RecordsLaunch::of(target),
            count: RowCountLaunch::of(counts, target),
            items: ordering.order.items,
            region: ordering.order.region,
            span: device.workgroup(),
            fields: R::fields().into(),
        }
    }
}

pub(super) struct Reordering<'a> {
    pub rows: Rows,
    pub counts: &'a Counts,
    pub ordering: &'a Ordering,
    pub source: &'a StreamStore,
    pub target: &'a StreamStore,
}

impl Reordering<'_> {
    pub fn all<R: Record>(device: &Device, reorderings: &[Self]) {
        Chain::on(device)
            .items(gather_rows)
            .launch(reorderings.iter().map(|reordering| {
                Instance::of::<GatherInput>(
                    reordering.rows,
                    GatherInputLaunch::of::<R>(
                        device,
                        reordering.counts,
                        reordering.ordering,
                        reordering.source,
                        reordering.target,
                    ),
                )
            }));
    }
}

pub(super) struct Arranging<'a> {
    pub counts: &'a Counts,
    pub read: &'a Counts,
    pub source: &'a StreamStore,
    pub target: &'a StreamStore,
    pub key: OrderKey,
    pub key_bits: u32,
    pub items: usize,
    pub rows: Rows,
}

impl Arranging<'_> {
    pub fn run<R: Record>(self, device: &Device) {
        Self::all::<R>(device, &[self]);
    }

    pub fn all<R: Record>(device: &Device, arrangings: &[Self]) {
        let (listings, arrangings) = arrangings.iter().partition::<Vec<_>, _>(|arranging| {
            matches!(
                (
                    arranging.key,
                    SortRoute::new(arranging.items, arranging.key_bits)
                ),
                (OrderKey::Emitted, SortRoute::Groups)
            )
        });
        listings
            .into_iter()
            .for_each(|listing| listing.pack::<R>(device));
        let areas = device.blank();
        let groups = KeyGroups::strip(device, arrangings.iter().map(|arranging| arranging.items));
        let (crewed, grouped) = arrangings
            .into_iter()
            .zip(groups)
            .map(|(arranging, groups)| Arranged {
                arranging,
                keying: arranging.keying(&areas, groups),
            })
            .partition::<Vec<_>, _>(|arranged| arranged.route() == SortRoute::Crew);
        Chain::on(device)
            .crews(fill_and_sort_keys)
            .items(gather_rows)
            .launch(
                crewed
                    .into_iter()
                    .map(|arranged| arranged.together::<R>(device)),
            );
        grouped
            .into_iter()
            .for_each(|arranged| arranged.in_turn::<R>(device));
    }

    fn pack<R: Record>(&self, device: &Device) {
        let blocks = self.items.div_ceil(CREW as usize);
        let places =
            device.empty(ScanHierarchy::new(self.items, blocks, device.workgroup(), 1).end);
        dispatch(
            device,
            rank_listings,
            Tiling::whole(self.items, CREW),
            ListingInputLaunch {
                flags: self.source.flags().buffer_arg(),
                places: places.buffer_arg(),
                rows: self.items as u32,
                mode: ScanMode::new(device),
            },
        );
        scan(device, &places, self.items, blocks);
        dispatch(
            device,
            pack_listings,
            Tiling::items(self.items),
            PackingInputLaunch {
                places: places.buffer_arg(),
                source: RecordsLaunch::of(self.source),
                target: RecordsLaunch::of(self.target),
                count: RowCountLaunch::of(self.counts, self.target),
                total: (self.items + blocks - 1) as u32,
                span: device.workgroup(),
                fields: R::fields().into(),
            },
        );
    }

    fn keying(&self, areas: &CubeTensor, groups: KeyGroups) -> Keying {
        Keying {
            counts: self.read.clone(),
            stream: self.source.clone(),
            areas: areas.clone(),
            key: self.key,
            key_bits: self.key_bits,
            groups,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ListingInput {
    flags: Words,
    places: Words,
    rows: u32,
    #[cube(comptime)]
    mode: ScanMode,
}

#[system(threads)]
fn rank_listings(input: Config<ListingInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    let mut listed = 0u32;
    if row < input.rows {
        listed = u32::cast_from(input.flags.get(row) != 0);
    }
    let prefix = scan_prefix(listed, comptime!(input.mode), &members);
    if row < input.rows {
        input.places.set(row, listed * prefix.inclusive);
    }
    if members.unit == 0 && row < input.rows {
        input.places.set(input.rows + members.group, prefix.total);
    }
}

#[derive(CubeType, CubeLaunch)]
struct PackingInput {
    places: Words,
    source: Records,
    target: Records,
    count: RowCount,
    total: u32,
    span: u32,
    #[cube(comptime)]
    fields: Arc<[FieldSpan]>,
}

#[system(threads)]
fn pack_listings(input: Config<PackingInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    let rows = input.source.capacity();
    let mut rank = 0u32;
    if row < rows {
        rank = input.places.get(row);
    }
    let block = min(row, rows - 1) / comptime!(CREW);
    let before = select(block == 0, 0u32, input.places.get(rows + block - 1));
    let place = before + max(rank, 1) - 1;
    if rank > 0 && place < input.target.capacity() {
        input
            .target
            .copy(place, &input.source, row, comptime!(input.fields.clone()));
    }
    if row == 0 {
        let total = min(input.places.get(input.total), input.target.capacity());
        input.count.publish(total, input.span);
    }
}

struct Arranged<'a> {
    arranging: &'a Arranging<'a>,
    keying: Keying,
}

impl Arranged<'_> {
    fn route(&self) -> SortRoute {
        self.keying.groups.route(self.keying.key_bits)
    }

    fn in_turn<R: Record>(self, device: &Device) {
        self.keying.sort_groups(device);
        let input = self.gathering::<R>(device);
        Chain::on(device)
            .items(gather_rows)
            .launch([Instance::of::<GatherInput>(self.arranging.rows, input)]);
    }

    fn together<R: Record>(self, device: &Device) -> Instance {
        let sorted = Rows::shared_by(1, self.arranging.items);
        Instance::counting([sorted, self.arranging.rows])
            .with::<KeyedSortInput>(self.keying.sorting())
            .with::<GatherInput>(self.gathering::<R>(device))
    }

    fn gathering<R: Record>(&self, device: &Device) -> GatherInputLaunch {
        GatherInputLaunch::of::<R>(
            device,
            self.arranging.counts,
            &Ordering {
                order: self.keying.order(),
                groups: self.keying.groups.clone(),
            },
            self.arranging.source,
            self.arranging.target,
        )
    }
}

pub struct Compaction<'a> {
    pub counts: &'a Counts,
    pub source: &'a StreamStore,
    pub target: &'a StreamStore,
}

impl<'a> Compaction<'a> {
    pub fn all<R: Record>(device: &Device, compactions: impl IntoIterator<Item = Self>) {
        let arrangings = compactions
            .into_iter()
            .map(Self::arranging)
            .collect::<Vec<_>>();
        Arranging::all::<R>(device, &arrangings);
    }

    fn arranging(self) -> Arranging<'a> {
        Arranging {
            counts: self.counts,
            read: self.counts,
            source: self.source,
            target: self.target,
            key: OrderKey::Emitted,
            key_bits: 0,
            items: self.source.capacity,
            rows: self.target.capacity.into(),
        }
    }
}

pub fn compact<R: Record>(
    device: &Device,
    counts: &Counts,
    source: &StreamStore,
    target: &StreamStore,
) {
    Compaction {
        counts,
        source,
        target,
    }
    .arranging()
    .run::<R>(device);
}

pub fn sort_whole<R: Record>(
    device: &Device,
    source: &StreamStore,
    field: FieldSpan,
    key_bits: u32,
) -> StreamStore {
    let sorted = StreamStore::new::<R>(device, "sorted", source.capacity, 0);
    Arranging {
        counts: &Counts::new(device, 1),
        read: &Counts::full(device, source),
        source,
        target: &sorted,
        key: OrderKey::Field(field),
        key_bits,
        items: source.capacity,
        rows: sorted.capacity.into(),
    }
    .run::<R>(device);
    sorted
}

pub fn sort<R: Record>(
    device: &Device,
    counts: &Counts,
    source: &StreamStore,
    target: &StreamStore,
    field: FieldSpan,
    key_bits: u32,
) {
    Arranging {
        counts,
        read: counts,
        source,
        target,
        key: OrderKey::Field(field),
        key_bits,
        items: source.capacity,
        rows: target.capacity.into(),
    }
    .run::<R>(device);
}
