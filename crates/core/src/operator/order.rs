use super::rows::{Records, RecordsLaunch, RowCount, RowCountLaunch};
use crate::stream::{Counts, FieldSpan, Record, StreamStore};
use crate::system;
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::device::WordRange,
    parallel::{
        crew::one_crew,
        group::{
            CrewKeys, CrewKeysExpand, Grouped, GroupedOrder, KeyGroups, SortRoute, sort_in_crew,
        },
    },
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Program, Supply, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OrderKey {
    Emitted,
    Field(FieldSpan),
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

#[derive(CubeType, CubeLaunch)]
struct KeySource {
    flags: Words,
    rows: Records,
    count: RowCount,
    areas: Words,
    limit: u32,
    #[cube(comptime)]
    key: OrderKey,
}

impl KeySourceLaunch {
    fn of(
        counts: &Counts,
        stream: &StreamStore,
        areas: &CubeTensor,
        key: OrderKey,
        key_bits: u32,
    ) -> Self {
        Self {
            flags: stream.flags().buffer_arg(),
            rows: RecordsLaunch::of(stream),
            count: RowCountLaunch::of(counts, stream),
            areas: areas.buffer_arg(),
            limit: key_limit(key_bits),
            key,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct KeyInput {
    source: KeySource,
    keys: Words,
}

#[derive(CubeType, CubeLaunch)]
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
            OrderKey::Spot { x, y, side } => {
                self.stored(row, self.rows.word(row, x) * side + self.rows.word(row, y))
            }
            OrderKey::Area { home } => self.stored(row, self.areas.get(self.rows.word(row, home))),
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

#[derive(CubeType, CubeLaunch)]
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

pub struct Ordering {
    pub groups: KeyGroups,
    pub order: GroupedOrder,
}

impl Ordering {
    pub(super) fn counts(device: &Device, orderings: &[Self]) -> Result<Vec<usize>> {
        let counts = device.read_batch(orderings.iter().map(|ordering| WordRange {
            tensor: &ordering.groups.buffer,
            start: 4 * ordering.order.items as usize,
            words: 1,
        }))?;
        Ok(counts.iter().map(|count| count[0] as usize).collect())
    }

    pub fn new(
        device: &Device,
        counts: &Counts,
        stream: &StreamStore,
        key: OrderKey,
        key_bits: u32,
    ) -> Self {
        Self::within(
            device,
            counts,
            stream,
            (key, key_bits),
            &device.empty(1),
            KeyGroups::new(device, stream.capacity),
        )
    }

    pub(super) fn within(
        device: &Device,
        counts: &Counts,
        stream: &StreamStore,
        key: (OrderKey, u32),
        areas: &CubeTensor,
        groups: KeyGroups,
    ) -> Self {
        let (key, key_bits) = key;
        let source = || KeySourceLaunch::of(counts, stream, areas, key, key_bits);
        let order = match groups.route(key_bits) {
            SortRoute::Crew => {
                dispatch::<_, KeyedSortInput>(device, fill_and_sort_keys, one_crew(), |_| {
                    KeyedSortInputLaunch {
                        source: source(),
                        buffer: groups.buffer.buffer_arg(),
                        items: groups.items() as u32,
                        passes: KeyGroups::crew_passes(key_bits),
                    }
                });
                groups.crew_order(key_bits)
            }
            SortRoute::Groups => {
                dispatch::<_, KeyInput>(device, fill_keys, Tiling::items(stream.capacity), |_| {
                    KeyInputLaunch {
                        source: source(),
                        keys: groups.keys.buffer_arg(),
                    }
                });
                groups.sort(device, key_bits)
            }
        };
        Self { groups, order }
    }

    pub(super) fn emitted(device: &Device, counts: &Counts, stream: &StreamStore) -> Self {
        Self::new(device, counts, stream, OrderKey::Emitted, 0)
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

pub(super) fn reorder<R: Record>(
    device: &Device,
    counts: &Counts,
    ordering: &Ordering,
    source: &StreamStore,
    target: &StreamStore,
) {
    dispatch::<_, GatherInput>(device, gather_rows, Tiling::items(target.capacity), |_| {
        GatherInputLaunch::of::<R>(device, counts, ordering, source, target)
    });
}

struct Arranging<'a> {
    counts: &'a Counts,
    read: &'a Counts,
    source: &'a StreamStore,
    target: &'a StreamStore,
    key: OrderKey,
    key_bits: u32,
}

impl Arranging<'_> {
    fn run<R: Record>(&self, device: &Device) {
        let groups = KeyGroups::new(device, self.source.capacity);
        match groups.route(self.key_bits) {
            SortRoute::Crew => self.together::<R>(device, groups),
            SortRoute::Groups => {
                let areas = device.empty(1);
                let key = (self.key, self.key_bits);
                let ordering =
                    Ordering::within(device, self.read, self.source, key, &areas, groups);
                reorder::<R>(device, self.counts, &ordering, self.source, self.target);
            }
        }
    }

    fn together<R: Record>(&self, device: &Device, groups: KeyGroups) {
        let areas = device.empty(1);
        let ordering = Ordering {
            order: groups.crew_order(self.key_bits),
            groups,
        };
        Program::over(device, 1)
            .crew(fill_and_sort_keys)
            .items(gather_rows, |_| self.target.capacity)
            .build()
            .run(
                device,
                &[
                    Supply::of::<KeyedSortInput>(|| KeyedSortInputLaunch {
                        source: KeySourceLaunch::of(
                            self.read,
                            self.source,
                            &areas,
                            self.key,
                            self.key_bits,
                        ),
                        buffer: ordering.groups.buffer.buffer_arg(),
                        items: ordering.groups.items() as u32,
                        passes: KeyGroups::crew_passes(self.key_bits),
                    }),
                    Supply::of::<GatherInput>(|| {
                        GatherInputLaunch::of::<R>(
                            device,
                            self.counts,
                            &ordering,
                            self.source,
                            self.target,
                        )
                    }),
                ],
            );
    }
}

pub fn compact<R: Record>(
    device: &Device,
    counts: &Counts,
    source: &StreamStore,
    target: &StreamStore,
) {
    Arranging {
        counts,
        read: counts,
        source,
        target,
        key: OrderKey::Emitted,
        key_bits: 0,
    }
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
    }
    .run::<R>(device);
}
