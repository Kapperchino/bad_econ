use super::clearing::{Trade, trade};
use super::order::{OrderKey, Ordering, reorder, sort};
use crate::stream::{Counts, FieldSpan, Record, RecordLoad, StreamStore};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        Reduction,
        search::{SortedProbe, SortedProbeExpand, partition_point},
        workgroup,
    },
    storage::tiles::Words,
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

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
    source: Words,
    target: Words,
    counts: Words,
    count_word: u32,
    first: u32,
    trades: u32,
    all: u32,
    #[cube(comptime)]
    fields: std::sync::Arc<[FieldSpan]>,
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

struct FoldWaves;

#[cube]
impl Kernel for FoldWaves {
    type Input = WaveInput;

    fn execute(mut input: WaveInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut depth = 0u32;
                if members.item < input.rows {
                    depth = input.depth(members.item);
                }
                let deepest = workgroup::reduce::<u32>(depth, Reduction::Maximum, &members);
                if members.unit == 0 {
                    input.depths.set(members.group, deepest);
                }
            }
        }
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
        FoldWaves::launch_tiled(
            device,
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

fn waves(device: &Device, trades: &StreamStore) -> Result<usize> {
    let opening = Depths::folded(
        device,
        trades,
        &device.empty(1),
        trades.capacity,
        WavePass::Trades,
    );
    let deepest = std::iter::successors(Some(opening), |depths| {
        (depths.rows > 1)
            .then(|| Depths::folded(device, trades, &depths.words, depths.rows, WavePass::Depths))
    })
    .last();
    deepest.map_or(Ok(0), |depths| {
        Ok(device.read_range(&depths.words, 0, 1)?[0] as usize)
    })
}

struct GatherTrades;

#[cube]
impl Kernel for GatherTrades {
    type Input = GatherInput;

    fn execute(mut input: GatherInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row == 0 {
                    input.counts.set(input.count_word, input.all);
                }
                if row < input.trades {
                    #[unroll]
                    for at in 0..comptime!(input.fields.len()) {
                        let field = comptime!(input.fields[at]);
                        #[unroll]
                        for word in 0..comptime!(field.words) {
                            let value = input.source.get(
                                comptime!(field.start) * input.trades
                                    + row * comptime!(field.words)
                                    + word,
                            );
                            input.target.set(
                                comptime!(field.start) * input.all
                                    + (input.first + row) * comptime!(field.words)
                                    + word,
                                value,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct TradeBook {
    pub counts: Counts,
    pub trades: StreamStore,
}

impl TradeBook {
    pub fn waves(&self, device: &Device) -> Result<usize> {
        waves(device, &self.trades)
    }

    pub fn flagged(&self, device: &Device) -> Result<Option<Self>> {
        let ordering = Ordering::new(device, &self.counts, &self.trades, OrderKey::Emitted, 0);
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
                GatherTrades::launch_tiled(
                    device,
                    Tiling::whole(ITEMS, part.capacity, device.workgroup()),
                    |_| GatherInputLaunch {
                        source: part.records().buffer_arg(),
                        target: gathered.records().buffer_arg(),
                        counts: counts.words.buffer_arg(),
                        count_word: Counts::count_word(GATHERED) as u32,
                        first: first as u32,
                        trades: part.capacity as u32,
                        all: all as u32,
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
                usize::BITS - claims.leading_zeros(),
            );
            Self { counts, trades }
        })
    }
}
