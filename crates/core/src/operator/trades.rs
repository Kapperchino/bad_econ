use super::{
    order::{Arranging, OrderKey},
    rows::{Records, RecordsLaunch, RowCount, RowCountLaunch},
    terms::{Trade, TradeHost, trade},
};
use crate::stream::{Counts, FieldSpan, Record, RecordLoad, StreamStore};
use crate::system;
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        group::key_bits,
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::tiles::Words,
    system::{Config, Members, Tiling, dispatch},
};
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

pub struct Claimed<'a> {
    pub parts: Vec<&'a Booked>,
    pub claims: usize,
}

impl Claimed<'_> {
    fn trades(&self) -> usize {
        self.parts.iter().map(|part| part.count).sum()
    }

    fn source(&self, device: &Device, counts: &Counts) -> StreamStore {
        match self.parts.as_slice() {
            [part] => part.rows.clone(),
            parts => TradeBook::gathered(device, counts, parts, self.trades()),
        }
    }
}

#[derive(Clone)]
pub struct TradeBook {
    pub counts: Counts,
    pub trades: StreamStore,
}

impl TradeBook {
    fn gathered(device: &Device, counts: &Counts, parts: &[&Booked], all: usize) -> StreamStore {
        let gathered = StreamStore::new::<Trade>(device, "gathered", all, GATHERED);
        parts.iter().fold(0, |first, part| {
            dispatch(device, gather_trades, Tiling::items(part.count), {
                GatherInputLaunch {
                    source: RecordsLaunch::of(&part.rows),
                    target: RecordsLaunch::of(&gathered),
                    count: RowCountLaunch::of(counts, &gathered),
                    first: first as u32,
                    trades: part.count as u32,
                    fields: Trade::fields().into(),
                }
            });
            first + part.count
        });
        gathered
    }

    pub fn by_claim<'b>(
        device: &Device,
        parts: impl IntoIterator<Item = &'b Booked>,
        claims: usize,
    ) -> Option<Self> {
        let claimed = Claimed {
            parts: parts.into_iter().collect(),
            claims,
        };
        Self::by_claims(device, &[claimed]).remove(0)
    }

    pub fn listed<'b>(
        device: &Device,
        parts: impl IntoIterator<Item = &'b Booked>,
        claims: usize,
    ) -> StreamStore {
        let claimed = Claimed {
            parts: parts.into_iter().collect(),
            claims,
        };
        Self::lists(device, &[claimed]).remove(0)
    }

    pub fn lists(device: &Device, claimed: &[Claimed<'_>]) -> Vec<StreamStore> {
        let vacant = || StreamStore::vacant::<Trade>(device);
        Self::by_claims(device, claimed)
            .into_iter()
            .map(|book| book.map_or_else(vacant, |book| book.trades))
            .collect()
    }

    pub fn by_claims(device: &Device, claimed: &[Claimed<'_>]) -> Vec<Option<Self>> {
        let booked = || claimed.iter().filter(|claimed| claimed.trades() > 0);
        let all = || booked().map(Claimed::trades);
        let books = Counts::strip(device, SLOTS, all().map(|_| 0))
            .into_iter()
            .zip(StreamStore::strip::<Trade>(device, "book", all(), SORTED))
            .map(|(counts, trades)| Self { counts, trades })
            .collect::<Vec<_>>();
        let held = Counts::strip(device, SLOTS, all());
        let sources = booked()
            .zip(&books)
            .map(|(claimed, book)| claimed.source(device, &book.counts))
            .collect::<Vec<_>>();
        let arrangings = booked()
            .zip(&books)
            .zip(held.iter().zip(&sources))
            .map(|((claimed, book), (held, source))| Arranging {
                counts: &book.counts,
                read: held,
                source,
                target: &book.trades,
                key: OrderKey::Field(FieldSpan::of::<trade::claim>()),
                key_bits: key_bits(claimed.claims),
                items: claimed.trades(),
                rows: claimed.trades().into(),
            })
            .collect::<Vec<_>>();
        Arranging::all::<Trade>(device, &arrangings);
        let mut books = books.into_iter();
        claimed
            .iter()
            .map(|claimed| match claimed.trades() {
                0 => None,
                _ => books.next(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_compute::{gpu::profiling::Metering, testing::device};

    const CLAIMS: usize = 900;

    fn trades(first: usize, count: usize) -> Vec<TradeHost> {
        (first..first + count)
            .map(|row| TradeHost {
                claim: (row * 7_919 % CLAIMS) as u32,
                offer: row as u32,
                amount: (row as u64 + 1) << (row % 40),
            })
            .collect()
    }

    fn download(device: &Device, rows: &StreamStore) -> Result<Vec<TradeHost>> {
        let words = device.read(&rows.records())?;
        Ok((0..rows.capacity)
            .map(|row| Trade::decode(&words, rows.capacity, row))
            .collect())
    }

    fn books(device: &Device, parts: &[Vec<Vec<TradeHost>>]) -> Vec<Vec<Booked>> {
        let sizes = parts.iter().flatten().map(Vec::len);
        let mut rows = StreamStore::strip::<Trade>(device, "booked", sizes, 0).into_iter();
        parts
            .iter()
            .map(|parts| {
                parts
                    .iter()
                    .zip(rows.by_ref())
                    .map(|(trades, rows)| {
                        device.write(&rows.records(), &Trade::encode(trades, trades.len()));
                        Booked {
                            rows,
                            count: trades.len(),
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn lists(device: &Device, books: &[Vec<Booked>]) -> Vec<StreamStore> {
        let claimed = books
            .iter()
            .map(|parts| Claimed {
                parts: parts.iter().collect(),
                claims: CLAIMS,
            })
            .collect::<Vec<_>>();
        TradeBook::lists(device, &claimed)
    }

    #[test]
    fn several_books_are_listed_together_as_each_would_be_alone_on_gpu() -> Result<()> {
        let device = device(64)?;
        let parts = [
            vec![trades(0, 5_000)],
            Vec::new(),
            vec![trades(0, 1)],
            vec![trades(100, 300), trades(2_000, 450)],
        ];
        let booked = books(&device, &parts);
        let together = lists(&device, &booked);
        assert_eq!(together.len(), parts.len());
        together.iter().zip(booked.iter().zip(&parts)).try_for_each(
            |(together, (booked, parts))| {
                let alone = TradeBook::listed(&device, booked, CLAIMS);
                let mut expected = parts.concat();
                expected.sort_by_key(|trade| trade.claim);
                assert_eq!(download(&device, together)?, expected);
                assert_eq!(download(&device, &alone)?, expected);
                Ok(())
            },
        )
    }

    #[test]
    fn several_small_books_are_sorted_in_one_launch_on_gpu() -> Result<()> {
        let device = device(64)?;
        let parts = [900, 600, 750].map(|count| vec![trades(count, count)]);
        let booked = books(&device, &parts);
        device.meter.start(Metering::Launches);
        lists(&device, &booked);
        let sorts = device
            .meter
            .costs()
            .iter()
            .filter(|(system, _)| system.contains("fill_and_sort_keys"))
            .map(|(_, cost)| cost.launches)
            .sum::<u64>();
        assert_eq!(sorts, 1);
        Ok(())
    }
}
