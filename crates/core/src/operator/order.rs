use super::rows::{Records, RecordsLaunch, RowCount, RowCountLaunch};
use crate::stream::{Counts, FieldSpan, Record, StreamStore};
use crate::system;
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::device::WordRange,
    parallel::group::{Grouped, GroupedOrder, KeyGroups},
    storage::tiles::Words,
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
    flags: Words,
    rows: Records,
    count: RowCount,
    keys: Words,
    limit: u32,
    #[cube(comptime)]
    key: OrderKey,
}

#[system(threads)]
fn fill_keys(input: Config<KeyInput>, members: Members) {
    let input = input.value;
    let mut keys = input.keys;
    let row = members.item;
    if row < input.rows.capacity() {
        let stored = match comptime!(input.key) {
            OrderKey::Emitted => input.flags.get(row),
            OrderKey::Field(field) => select(
                row < input.count.get(),
                min(input.rows.word(row, field), input.limit) + 1,
                0u32,
            ),
        };
        keys.set(row, stored);
    }
}

#[derive(CubeType, CubeLaunch)]
struct GatherInput {
    order: Words,
    source: Records,
    target: Records,
    count: RowCount,
    items: u32,
    region: u32,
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
        input.count.publish(count, members.width);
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

        dispatch::<_, KeyInput>(
            device,
            fill_keys,
            Tiling::whole(ITEMS, stream.capacity, device.workgroup()),
            |_| KeyInputLaunch {
                flags: stream.flags().buffer_arg(),
                rows: RecordsLaunch::of(stream),
                count: RowCountLaunch::of(counts, stream),
                keys: groups.keys.buffer_arg(),
                limit: key_limit(key_bits),
                key,
            },
        );
        let order = groups.sort(device, key_bits);
        Self { groups, order }
    }

    pub(super) fn emitted(device: &Device, counts: &Counts, stream: &StreamStore) -> Self {
        Self::new(device, counts, stream, OrderKey::Emitted, 0)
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
            source: RecordsLaunch::of(source),
            target: RecordsLaunch::of(target),
            count: RowCountLaunch::of(counts, target),
            items: ordering.order.items,
            region: ordering.order.region,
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
    let ordering = Ordering::emitted(device, counts, source);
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
