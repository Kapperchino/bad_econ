use super::{
    clearing::{Trade, trade},
    order::{Ordering, reorder, sort},
    rows::{Records, RecordsLaunch, RowCount, RowCountLaunch},
};
use crate::stream::{Counts, FieldSpan, Record, RecordLoad, StreamStore};
use crate::system;
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        Reduction,
        group::key_bits,
        search::{SortedProbe, SortedProbeExpand, partition_point},
        workgroup,
    },
    storage::tiles::Words,
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::Arc;

const GATHERED: usize = 0;
const SORTED: usize = 1;
const SLOTS: usize = 2;

#[derive(CubeType)]
struct ClaimProbe {
    trades: Words,
    claims: u32,
    claim: u32,
}

#[cube]
impl SortedProbe for ClaimProbe {
    fn precedes(&self, index: u32) -> bool {
        self.trades.get(self.claims + index) < self.claim
    }
}

#[derive(CubeType)]
pub struct TradeRows {
    trades: Words,
    count: u32,
}

#[cube]
impl TradeRows {
    pub fn new(trades: &Words, count: u32) -> TradeRows {
        TradeRows {
            trades: trades.clone(),
            count,
        }
    }

    pub fn first(&self, claim: u32) -> u32 {
        let probe = ClaimProbe {
            trades: self.trades.clone(),
            claims: comptime!(FieldSpan::of::<trade::claim>().start) * self.count,
            claim,
        };
        partition_point::<ClaimProbe>(&probe, 0u32, self.count)
    }

    pub fn holds(&self, row: u32, claim: u32) -> bool {
        let mut holds = false;
        if row < self.count {
            holds = self.trade(row).claim == claim;
        }
        holds
    }

    pub fn trade(&self, row: u32) -> Trade {
        Trade::load(&self.trades, self.count, row)
    }
}

#[derive(CubeType, CubeLaunch)]
struct GatherInput {
    source: Records,
    target: Records,
    count: RowCount,
    first: u32,
    #[cube(comptime)]
    fields: Arc<[FieldSpan]>,
}

#[derive(CubeType, CubeLaunch)]
struct WaveInput {
    trades: Words,
    shallow: Words,
    depths: Words,
    rows: u32,
    #[cube(comptime)]
    pass: WavePass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum WavePass {
    Trades,
    Depths,
}

#[cube]
impl WaveInput {
    fn depth(&self, row: u32) -> u32 {
        match comptime!(self.pass) {
            WavePass::Trades => {
                let trades = TradeRows::new(&self.trades, self.rows);
                row + 1 - trades.first(trades.trade(row).claim)
            }
            WavePass::Depths => self.shallow.get(row),
        }
    }
}

#[system(threads)]
fn fold_waves(input: Config<WaveInput>, members: Members) {
    let mut input = input.value;
    let mut depth = 0u32;
    if members.item < input.rows {
        depth = input.depth(members.item);
    }
    let deepest = workgroup::reduce::<u32>(depth, Reduction::Maximum, &members);
    if members.unit == 0 {
        input.depths.set(members.group, deepest);
    }
}

struct Depths {
    words: CubeTensor,
    rows: usize,
}

impl Depths {
    fn folded(
        device: &Device,
        trades: &StreamStore,
        shallow: &CubeTensor,
        rows: usize,
        pass: WavePass,
    ) -> Self {
        let groups = rows.div_ceil(device.workgroup() as usize);
        let depths = device.empty(groups);
        dispatch::<_, WaveInput>(
            device,
            fold_waves,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| WaveInputLaunch {
                trades: trades.records().buffer_arg(),
                shallow: shallow.buffer_arg(),
                depths: depths.buffer_arg(),
                rows: rows as u32,
                pass,
            },
        );
        Self {
            words: depths,
            rows: groups,
        }
    }
}

#[system(threads)]
fn gather_trades(input: Config<GatherInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row == 0 {
        input.count.set(input.target.capacity());
    }
    if row < input.source.capacity() {
        input.target.copy(
            input.first + row,
            &input.source,
            row,
            comptime!(input.fields.clone()),
        );
    }
}

#[derive(Clone)]
pub struct TradeBook {
    pub counts: Counts,
    pub trades: StreamStore,
}

impl TradeBook {
    pub fn waves(&self, device: &Device) -> Result<usize> {
        let trades = &self.trades;
        let opening = Depths::folded(
            device,
            trades,
            &device.empty(1),
            trades.capacity,
            WavePass::Trades,
        );
        let deepest = std::iter::successors(Some(opening), |depths| {
            (depths.rows > 1).then(|| {
                Depths::folded(device, trades, &depths.words, depths.rows, WavePass::Depths)
            })
        })
        .last();
        deepest.map_or(Ok(0), |depths| {
            Ok(device.read_range(&depths.words, 0, 1)?[0] as usize)
        })
    }

    pub fn flagged(&self, device: &Device) -> Result<Option<Self>> {
        let ordering = Ordering::emitted(device, &self.counts, &self.trades);
        let [count] = Ordering::counts(device, [&ordering])?;
        Ok((count > 0).then(|| {
            let counts = Counts::new(device, SLOTS);
            let trades = StreamStore::new::<Trade>(device, "flagged", count, SORTED);
            reorder::<Trade>(device, &counts, &ordering, &self.trades, &trades);
            Self { counts, trades }
        }))
    }

    pub fn by_claim(device: &Device, parts: &[&StreamStore], claims: usize) -> Option<Self> {
        let all = parts.iter().map(|part| part.capacity).sum::<usize>();
        (all > 0).then(|| {
            let counts = Counts::new(device, SLOTS);
            let gathered = StreamStore::new::<Trade>(device, "gathered", all, GATHERED);
            parts.iter().fold(0, |first, part| {
                dispatch::<_, GatherInput>(
                    device,
                    gather_trades,
                    Tiling::whole(ITEMS, part.capacity, device.workgroup()),
                    |_| GatherInputLaunch {
                        source: RecordsLaunch::of(part),
                        target: RecordsLaunch::of(&gathered),
                        count: RowCountLaunch::of(&counts, &gathered),
                        first: first as u32,
                        fields: Trade::fields().into(),
                    },
                );
                first + part.capacity
            });
            let trades = StreamStore::new::<Trade>(device, "book", all, SORTED);
            sort::<Trade>(
                device,
                &counts,
                &gathered,
                &trades,
                FieldSpan::of::<trade::claim>(),
                key_bits(claims),
            );
            Self { counts, trades }
        })
    }
}
