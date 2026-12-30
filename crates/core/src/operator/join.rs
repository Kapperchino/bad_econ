use super::{
    order::{Arranging, OrderKey, Ordering},
    rows::{Records, RecordsLaunch},
};
use crate::{
    stream::{Counts, FieldSpan, Layout, Record, StreamStore, Strip},
    system,
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::tensor::word_slice,
    parallel::group::Grouped,
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(CubeType, CubeLaunch)]
struct JoinInput {
    order: Words,
    source: Records,
    target: Records,
    items: u32,
    region: u32,
    first: u32,
    rows: u32,
    #[cube(comptime)]
    fields: Arc<[FieldSpan]>,
}

#[system(threads)]
fn join_rows(input: Config<JoinInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        let order = Grouped::new(input.items, input.region);
        let from = order.item(&input.order, row);
        input.target.copy(
            input.first + row,
            &input.source,
            from,
            comptime!(input.fields.clone()),
        );
    }
}

pub fn join<R: Record>(device: &Device, lists: &[StreamStore]) -> Result<Option<StreamStore>> {
    let lists = lists
        .iter()
        .filter(|list| list.capacity > 0)
        .collect::<Vec<_>>();
    let orderings = Ordering::emitted(device, lists.iter().copied());
    let counts = Ordering::counts(device, &orderings)?;
    let all = counts.iter().sum::<usize>();
    Ok((all > 0).then(|| {
        let joined = StreamStore::new::<R>(device, "joined", all, 0);
        lists
            .iter()
            .zip(&orderings)
            .zip(counts)
            .filter(|&(_, rows)| rows > 0)
            .fold(0, |first, ((list, ordering), rows)| {
                dispatch(device, join_rows, Tiling::items(rows), {
                    JoinInputLaunch {
                        order: ordering.groups.buffer.buffer_arg(),
                        source: RecordsLaunch::of(list),
                        target: RecordsLaunch::of(&joined),
                        items: ordering.order.items,
                        region: ordering.order.region,
                        first: first as u32,
                        rows: rows as u32,
                        fields: R::fields().into(),
                    }
                });
                first + rows
            });
        joined
    }))
}

pub fn pack<R: Record>(device: &Device, lists: &[StreamStore]) -> Vec<StreamStore> {
    arranged::<R>(device, lists, OrderKey::Emitted, 0)
}

pub fn line_up<R: Record>(
    device: &Device,
    list: &StreamStore,
    field: FieldSpan,
    key_bits: u32,
) -> StreamStore {
    let lists = std::slice::from_ref(list);
    arranged::<R>(device, lists, OrderKey::Listed(field), key_bits).remove(0)
}

struct Packing {
    words: CubeTensor,
    slot: usize,
    counts: Counts,
    source: StreamStore,
    packed: StreamStore,
}

impl Packing {
    fn slot<R: Record>(list: &StreamStore) -> usize {
        StreamStore::raw_words(R::WORDS, list.capacity).div_ceil(Counts::width(1))
    }

    fn all<R: Record>(device: &Device, lists: &[StreamStore]) -> Vec<Self> {
        let slots = || lists.iter().map(Self::slot::<R>);
        Strip::new(device, slots().map(|slot| (slot + 1) * Counts::width(1)))
            .parts()
            .into_iter()
            .zip(slots())
            .zip(lists)
            .map(|((words, slot), list)| Self {
                packed: StreamStore::over(words.clone(), "packed", R::WORDS, list.capacity, 0),
                counts: Counts {
                    words: word_slice(&words, slot * Counts::width(1), Counts::width(1)),
                },
                source: StreamStore {
                    slot: 0,
                    ..list.clone()
                },
                words,
                slot,
            })
            .collect()
    }

    fn store(self, width: u32) -> StreamStore {
        StreamStore {
            words: self.words,
            slot: self.slot,
            layout: Layout::Packed { width },
            ..self.packed
        }
    }
}

fn arranged<R: Record>(
    device: &Device,
    lists: &[StreamStore],
    key: OrderKey,
    key_bits: u32,
) -> Vec<StreamStore> {
    let packings = Packing::all::<R>(device, lists);
    let (vacant, listed) = packings
        .iter()
        .partition::<Vec<_>, _>(|packing| packing.source.capacity == 0);
    vacant
        .iter()
        .for_each(|packing| device.clear(&packing.counts.words));
    let arrangings = listed
        .iter()
        .map(|packing| Arranging {
            counts: &packing.counts,
            read: &packing.counts,
            source: &packing.source,
            target: &packing.packed,
            key,
            key_bits,
            items: packing.source.capacity,
            rows: packing.source.capacity.into(),
        })
        .collect::<Vec<_>>();
    Arranging::all::<R>(device, &arrangings);
    packings
        .into_iter()
        .map(|packing| packing.store(device.workgroup()))
        .collect()
}
