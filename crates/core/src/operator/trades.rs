use super::{
    order::{Ordering, reorder, sort},
    rows::{Records, RecordsLaunch, RowCount, RowCountLaunch},
    terms::{Trade, TradeHost, trade},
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

    pub fn leads(&self, row: u32) -> bool {
        let mut leads = row < self.count;
        if leads && row > 0 {
            leads = self.trade(row).claim != self.trade(row - 1).claim;
        }
        leads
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
    trades: u32,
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
    if row < input.trades {
        input.target.copy(
            input.first + row,
            &input.source,
            row,
            comptime!(input.fields.clone()),
        );
    }
}

pub struct Booked {
    pub rows: StreamStore,
    pub count: usize,
}

impl Booked {
    pub fn download(&self, device: &Device) -> Result<Vec<TradeHost>> {
        let words = device.read(&self.rows.records())?;
        Ok((0..self.count)
            .map(|row| Trade::decode(&words, self.rows.capacity, row))
            .collect())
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

    pub fn flagged(device: &Device, books: &[&Self]) -> Result<Vec<Option<Self>>> {
        let orderings = books
            .iter()
            .map(|book| Ordering::emitted(device, &book.counts, &book.trades))
            .collect::<Vec<_>>();
        let flagged = Ordering::counts(device, &orderings)?;
        Ok(books
            .iter()
            .zip(orderings.iter().zip(flagged))
            .map(|(book, (ordering, count))| {
                (count > 0).then(|| {
                    let counts = Counts::new(device, SLOTS);
                    let trades = StreamStore::new::<Trade>(device, "flagged", count, SORTED);
                    reorder::<Trade>(device, &counts, ordering, &book.trades, &trades);
                    Self { counts, trades }
                })
            })
            .collect())
    }

    pub fn by_claim<'b>(
        device: &Device,
        parts: impl IntoIterator<Item = &'b Booked>,
        claims: usize,
    ) -> Option<Self> {
        let parts = parts.into_iter().collect::<Vec<_>>();
        let all = parts.iter().map(|part| part.count).sum::<usize>();
        (all > 0).then(|| {
            let counts = Counts::new(device, SLOTS);
            let gathered = StreamStore::new::<Trade>(device, "gathered", all, GATHERED);
            parts.iter().fold(0, |first, part| {
                dispatch::<_, GatherInput>(
                    device,
                    gather_trades,
                    Tiling::whole(ITEMS, part.count, device.workgroup()),
                    |_| GatherInputLaunch {
                        source: RecordsLaunch::of(&part.rows),
                        target: RecordsLaunch::of(&gathered),
                        count: RowCountLaunch::of(&counts, &gathered),
                        first: first as u32,
                        trades: part.count as u32,
                        fields: Trade::fields().into(),
                    },
                );
                first + part.count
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
