use crate::stream::{Counts, DISPATCH_GROUPS, FieldSpan, Record, StreamStore};
use crate::system;
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::device::WordRange,
    parallel::group::{Grouped, GroupedOrder, KeyGroups},
    storage::{tiles::Words, words::ceildiv},
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OrderKey {
    Emitted,
    Field(FieldSpan),
}

#[derive(CubeType, CubeLaunch)]
struct KeyInput {
    source: Words,
    counts: Words,
    keys: Words,
    capacity: u32,
    count_word: u32,
    limit: u32,
    #[cube(comptime)]
    key: OrderKey,
}

#[system(threads)]
fn fill_keys(input: Config<KeyInput>, members: Members) {
    let input = input.value;
    let mut keys = input.keys;
    let row = members.item;
    if row < input.capacity {
        let stored = match comptime!(input.key) {
            OrderKey::Emitted => input.source.get(row),
            OrderKey::Field(field) => {
                let value = input
                    .source
                    .get(comptime!(field.start) * input.capacity + row * comptime!(field.words));
                select(
                    row < input.counts.get(input.count_word),
                    min(value, input.limit) + 1,
                    0u32,
                )
            }
        };
        keys.set(row, stored);
    }
}

#[derive(CubeType, CubeLaunch)]
struct GatherInput {
    order: Words,
    source: Words,
    target: Words,
    counts: Words,
    source_capacity: u32,
    target_capacity: u32,
    items: u32,
    region: u32,
    count_word: u32,
    span: u32,
    #[cube(comptime)]
    fields: Arc<[FieldSpan]>,
}

#[system(threads)]
fn gather_rows(input: Config<GatherInput>, members: Members) {
    let input = input.value;
    let order = Grouped::new(input.items, input.region);
    let count = min(order.count(&input.order), input.target_capacity);
    let mut target = input.target;
    let mut counts = input.counts;
    let position = members.item;
    if position < count {
        let row = order.item(&input.order, position);
        #[unroll]
        for at in 0..comptime!(input.fields.len()) {
            let field = comptime!(input.fields[at]);
            #[unroll]
            for word in 0..comptime!(field.words) {
                let value = input.source.get(
                    comptime!(field.start) * input.source_capacity
                        + row * comptime!(field.words)
                        + word,
                );
                target.set(
                    comptime!(field.start) * input.target_capacity
                        + position * comptime!(field.words)
                        + word,
                    value,
                );
            }
        }
    }
    if position == 0 {
        let groups = ceildiv(count, input.span);
        let wide = groups > comptime!(DISPATCH_GROUPS);
        counts.set(input.count_word, count);
        counts.set(
            input.count_word + 1,
            select(wide, comptime!(DISPATCH_GROUPS), groups),
        );
        counts.set(
            input.count_word + 2,
            select(
                count == 0,
                0u32,
                ceildiv(groups, comptime!(DISPATCH_GROUPS)),
            ),
        );
        counts.set(input.count_word + 3, u32::cast_from(count > 0));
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
    pub(super) fn counts<const N: usize>(
        device: &Device,
        orderings: [&Self; N],
    ) -> Result<[usize; N]> {
        let counts = device.read_ranges(orderings.map(|ordering| WordRange {
            tensor: &ordering.groups.buffer,
            start: 4 * ordering.order.items as usize,
            words: 1,
        }))?;
        Ok(counts.map(|count| count[0] as usize))
    }

    pub fn new(
        device: &Device,
        counts: &Counts,
        stream: &StreamStore,
        key: OrderKey,
        key_bits: u32,
    ) -> Self {
        let groups = KeyGroups::new(device, stream.capacity);
        let source = match key {
            OrderKey::Emitted => stream.flags(),
            OrderKey::Field(_) => stream.records(),
        };
        dispatch::<_, KeyInput>(
            device,
            fill_keys,
            Tiling::whole(ITEMS, stream.capacity, device.workgroup()),
            |_| KeyInputLaunch {
                source: source.buffer_arg(),
                counts: counts.words.buffer_arg(),
                keys: groups.keys.buffer_arg(),
                capacity: stream.capacity as u32,
                count_word: Counts::count_word(stream.slot) as u32,
                limit: key_limit(key_bits),
                key,
            },
        );
        let order = groups.sort(device, key_bits);
        Self { groups, order }
    }
}

pub(super) fn reorder<R: Record>(
    device: &Device,
    counts: &Counts,
    ordering: &Ordering,
    source: &StreamStore,
    target: &StreamStore,
) {
    dispatch::<_, GatherInput>(
        device,
        gather_rows,
        Tiling::whole(ITEMS, target.capacity, device.workgroup()),
        |_| GatherInputLaunch {
            order: ordering.groups.buffer.buffer_arg(),
            source: source.records().buffer_arg(),
            target: target.records().buffer_arg(),
            counts: counts.words.buffer_arg(),
            source_capacity: source.capacity as u32,
            target_capacity: target.capacity as u32,
            items: ordering.order.items,
            region: ordering.order.region,
            count_word: Counts::count_word(target.slot) as u32,
            span: device.workgroup(),
            fields: R::fields().into(),
        },
    );
}

pub fn compact<R: Record>(
    device: &Device,
    counts: &Counts,
    source: &StreamStore,
    target: &StreamStore,
) {
    let ordering = Ordering::new(device, counts, source, OrderKey::Emitted, 0);
    reorder::<R>(device, counts, &ordering, source, target);
}

pub fn sort<R: Record>(
    device: &Device,
    counts: &Counts,
    source: &StreamStore,
    target: &StreamStore,
    field: FieldSpan,
    key_bits: u32,
) {
    let ordering = Ordering::new(device, counts, source, OrderKey::Field(field), key_bits);
    reorder::<R>(device, counts, &ordering, source, target);
}
