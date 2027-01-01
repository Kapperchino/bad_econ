mod allocate;
mod arrange;
mod clearing;
mod climb;
mod crews;
mod excerpt;
mod extreme;
mod forecast;
mod harvest;
mod holders;
mod interface;
mod join;
mod ladder;
mod mask;
mod order;
mod pairs;
mod pool;
mod prefix;
mod revise;
mod room;
mod rows;
mod scatter;
mod segments;
mod square;
mod terms;
mod trades;
pub(crate) mod workload;

pub use allocate::{Allocation, FillMode, Precedence};
pub use arrange::{RowCopy, append_rows, resize_rows, sort_rows};
pub use clearing::{Clearing, Leftovers, Side, Sorted, Terms};
pub(crate) use excerpt::ColumnPatches;
pub use excerpt::{Excerpt, TickPatch};
pub use harvest::harvest;
pub use holders::{Holder, Holders, Precision};
pub use interface::{Matching, Operator, OperatorRun};
pub use join::{join, line_up, pack};
pub use ladder::{
    Bazaar, Cleared, LOT_BITS, Ladder, Level, MatchedTrades, Places, Purchases, Rung, Stand,
    Supply, SupplyHost, Turn, Unmet, Want, WantHost, supply, want,
};
pub use mask::RowMask;
pub use order::{Compaction, OrderKey, Ordering, compact, sort, sort_whole};
pub use pairs::{NumberedList, Numbering, NumberingLaunch, Pairs};
pub use pool::{Pool, Purse, Unspent};
pub use prefix::{prefix_words, tick_prefix, tick_prefix_at};
pub use revise::{RowChanges, RowRevision};
pub use room::{Opening, OpeningExpand, Room, RoomView, RoomViewExpand, RoomViewLaunch};
pub(crate) use rows::tiled_rows;
pub use scatter::{Posted, Posting, Scatter};
pub use terms::{Fare, PriceOrder, Sharing, Trade, TradeHost, Welcome, trade};
pub use trades::{Booked, Claimed, TradeBook, TradeRows};

#[cfg(test)]
mod testing {
    use crate::stream::{Record, StreamStore};
    use bad_econ_compute::Device;

    pub fn raw_stream<R: Record>(
        device: &Device,
        hosts: &[R::Host],
        emits: impl Fn(usize) -> bool,
        slot: usize,
    ) -> StreamStore {
        let capacity = hosts.len();
        let words = (0..capacity.next_multiple_of(64))
            .map(|row| u32::from(row < capacity && emits(row)))
            .chain(R::encode(hosts, capacity))
            .collect::<Vec<_>>();
        StreamStore::over(device.tensor(&words), "raw", R::WORDS, capacity, slot)
    }
}

#[cfg(test)]
mod tests {
    use super::{testing::raw_stream, *};
    use crate::{
        Ticks, record,
        stream::{Counts, FieldSpan, Granted, Record, StreamStore},
        table,
        table::{ColumnMarker, Ref},
        world::{World, WorldBuilder},
    };
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use std::collections::BTreeMap;

    #[table]
    pub struct Buyer {
        cash: Ticks,
    }

    #[table(narrow)]
    pub struct Seller {
        stock: Ticks,
        sold: Ticks,
    }

    #[record]
    pub struct Proposal {
        buyer: Ref<Buyer>,
        seller: Ref<Seller>,
        quantity: Ticks,
        priority: u32,
        referrer: Option<Ref<Buyer>>,
    }

    const SELLERS: usize = 37;
    const CAPACITY: usize = 5000;

    fn market(stock: impl Fn(usize) -> u64) -> Result<World> {
        let mut builder = WorldBuilder::default();
        builder
            .table::<Buyer>()
            .table::<Seller>()
            .rows::<Buyer>(CAPACITY)
            .rows::<Seller>(SELLERS);
        let mut world = builder.build(device(64)?, 7)?;
        let mut sellers = world.empty::<Seller, SellerMirror>();
        (0..SELLERS).for_each(|seller| sellers.set_stock(seller, stock(seller)));
        world.upload::<Seller>(&sellers.cells);
        Ok(world)
    }

    fn emitted(world: &World, counts: &Counts) -> Vec<StreamStore> {
        let proposals = (0..CAPACITY)
            .map(|buyer| ProposalHost {
                buyer: buyer as u32,
                seller: (buyer * 31 % SELLERS) as u32,
                quantity: 1 + (buyer * 17 % 11) as u64,
                priority: (buyer as u32).wrapping_mul(2_654_435_761) >> 20,
                referrer: (buyer % 3 == 0).then_some(buyer as u32 / 3),
            })
            .collect::<Vec<_>>();
        let raw =
            raw_stream::<Proposal>(&world.device, &proposals, |buyer| proposed(buyer as u32), 0);
        let stores = std::iter::once(raw)
            .chain((1..4).map(|slot| {
                StreamStore::new::<Proposal>(&world.device, &format!("s{slot}"), CAPACITY, slot)
            }))
            .collect::<Vec<_>>();
        compact::<Proposal>(&world.device, counts, &stores[0], &stores[1]);
        stores
    }

    fn proposed(buyer: u32) -> bool {
        !buyer.is_multiple_of(5)
    }

    #[test]
    fn compaction_keeps_emission_order_and_every_field_on_gpu() -> Result<()> {
        let world = market(|_| 0)?;
        let counts = Counts::new(&world.device, 5);
        let stores = emitted(&world, &counts);
        let dense = stores[1].download::<Proposal>(&world.device, &counts)?;
        let buyers = dense
            .iter()
            .map(|proposal| proposal.buyer)
            .collect::<Vec<_>>();
        assert_eq!(
            buyers,
            (0..CAPACITY as u32)
                .filter(|&buyer| proposed(buyer))
                .collect::<Vec<_>>()
        );
        assert!(dense.iter().all(|proposal| {
            proposal.quantity == 1 + u64::from(proposal.buyer * 17 % 11)
                && proposal.referrer == (proposal.buyer % 3 == 0).then_some(proposal.buyer / 3)
        }));
        Ok(())
    }

    #[test]
    fn workload_partitions_preserve_row_ids_and_measure_the_selected_lanes_on_gpu() -> Result<()> {
        use crate::filter::Active;
        use bad_econ_compute::gpu::tracing::Trace;
        type Row = Active<Buyer>;
        let device = device(64)?;
        let rows = 1_000_003;
        let ids = (0..rows as u32).collect::<Vec<_>>();
        let weights = ids
            .iter()
            .map(|&id| match id {
                0..256 => 1,
                256..512 => 8,
                512..768 => u32::MAX,
                _ => id % 15,
            })
            .collect::<Vec<_>>();
        let cost = device.tensor(&weights);
        let counts = Counts::new(&device, 2);
        let target = StreamStore::new::<Row>(&device, "active", rows, 1);
        for stride in [1, 11, rows + 1] {
            let selected = |row: usize| (row + 1).is_multiple_of(stride);
            let source = raw_stream::<Row>(&device, &ids, selected, 0);
            #[cfg(target_os = "macos")]
            let _capture = {
                if stride == 1 {
                    workload::partition(&device, &counts, &source, &target, &cost);
                    device.sync()?;
                }
                bad_econ_timing::LaneCapture::select(&["pack_workloads".into()]).unwrap()
            };
            let ((), trace) = Trace::of(&device, || {
                workload::partition(&device, &counts, &source, &target, &cost);
            })?;
            let mut expected = ids
                .iter()
                .copied()
                .filter(|&id| selected(id as usize))
                .collect::<Vec<_>>();
            expected.sort_by_key(|&id| {
                let bucket = match weights[id as usize] {
                    0..=1 => 0,
                    2..=8 => 1,
                    _ => 2,
                };
                id / bad_econ_compute::parallel::crew::CREW * 3 + bucket
            });
            assert_eq!(target.download::<Row>(&device, &counts)?, expected);
            assert_eq!(trace.traced.lost, 0);
            #[cfg(target_os = "macos")]
            {
                let sites = &trace.traced.lanes;
                let entry = sites.iter().find(|s| s.kind == "entry").unwrap();
                assert_eq!(entry.active, rows.next_multiple_of(64) as u64);
                assert_eq!(entry.active, entry.visits * entry.width as u64);
                assert!(
                    sites
                        .iter()
                        .any(|s| s.kind == "if" && s.active == expected.len() as u64)
                );
                assert!(
                    sites
                        .iter()
                        .all(|s| s.active <= s.visits * s.width as u64 && s.tag == entry.tag)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn large_compactions_preserve_order_across_blocks_and_clip_to_capacity_on_gpu() -> Result<()> {
        let rows = 1_000_003;
        let proposals = (0..rows)
            .map(|buyer| ProposalHost {
                buyer: buyer as u32,
                seller: (buyer % SELLERS) as u32,
                quantity: u64::MAX - buyer as u64,
                priority: buyer as u32,
                referrer: (buyer % 3 == 0).then_some(buyer as u32 / 3),
            })
            .collect::<Vec<_>>();
        for width in [32, 64, 256] {
            let device = device(width)?;
            let counts = Counts::new(&device, 2);
            for (stride, capacity) in [(1, 257), (257, rows), (rows + 1, rows)] {
                let selected = |row: usize| (row + 1).is_multiple_of(stride);
                let source = raw_stream::<Proposal>(&device, &proposals, selected, 0);
                let target = StreamStore::new::<Proposal>(&device, "packed", capacity, 1);
                compact::<Proposal>(&device, &counts, &source, &target);
                let actual = target.download::<Proposal>(&device, &counts)?;
                let expected = proposals
                    .iter()
                    .filter(|proposal| selected(proposal.buyer as usize))
                    .take(capacity);
                assert!(actual.iter().eq(expected), "width {width}, stride {stride}");
            }
        }
        Ok(())
    }

    #[test]
    fn listed_rows_line_up_stably_by_a_field_on_gpu() -> Result<()> {
        let device = device(64)?;
        for rows in [1, 300, 20_000] {
            let proposals = (0..rows)
                .map(|buyer| ProposalHost {
                    buyer: buyer as u32,
                    seller: (buyer * 31 % SELLERS) as u32,
                    quantity: 1 + buyer as u64,
                    priority: 0,
                    referrer: None,
                })
                .collect::<Vec<_>>();
            let listed =
                raw_stream::<Proposal>(&device, &proposals, |buyer| proposed(buyer as u32 + 1), 0);
            let lined =
                line_up::<Proposal>(&device, &listed, FieldSpan::of::<proposal::seller>(), 6);
            let count = device.read_range(&lined.words, Counts::count_word(lined.slot), 1)?[0];
            let words = device.read(&lined.records())?;
            let actual = (0..count as usize)
                .map(|row| Proposal::decode(&words, rows, row))
                .collect::<Vec<_>>();
            let mut expected = proposals
                .into_iter()
                .filter(|proposal| proposed(proposal.buyer + 1))
                .collect::<Vec<_>>();
            expected.sort_by_key(|proposal| proposal.seller);
            assert_eq!(actual, expected, "{rows} rows");
        }
        Ok(())
    }

    #[test]
    fn requests_listed_in_any_order_are_served_in_turn_on_gpu() -> Result<()> {
        let stock = |seller: usize| [0, 40, u64::from(u32::MAX) * 5, u64::MAX][seller % 4];
        let world = market(stock)?;
        let device = &world.device;
        let wide = |seller: usize| u64::from(u32::MAX) * u64::from(seller % 4 == 2);
        for requests in [1, 300, CAPACITY] {
            let mut proposals = (0..requests)
                .flat_map(|buyer| std::iter::repeat_n(buyer, 1 + buyer % 2))
                .map(|buyer| {
                    let seller = buyer * 31 % SELLERS;
                    ProposalHost {
                        buyer: buyer as u32,
                        seller: seller as u32,
                        quantity: wide(seller) + 1 + (buyer * 17 % 11) as u64,
                        priority: (buyer as u32 / 5).wrapping_mul(2_654_435_761) >> 1,
                        referrer: None,
                    }
                })
                .collect::<Vec<_>>();
            proposals.reverse();
            let listed = raw_stream::<Proposal>(device, &proposals, |_| true, 0);
            let granted = Allocation {
                target: FieldSpan::of::<proposal::seller>(),
                quantity: FieldSpan::of::<proposal::quantity>(),
                capacity: seller::stock::ID,
                mode: FillMode::Whole,
            }
            .in_turn::<Proposal>(
                device,
                world.table("Seller"),
                &listed,
                &[
                    Precedence {
                        field: FieldSpan::of::<proposal::priority>(),
                        bits: 31,
                    },
                    Precedence {
                        field: FieldSpan::of::<proposal::buyer>(),
                        bits: 13,
                    },
                ],
            );
            let counts = Counts::full(device, &granted);
            let actual = granted.download::<Granted<Proposal>>(device, &counts)?;
            proposals.sort_by_key(|proposal| (proposal.seller, proposal.priority, proposal.buyer));
            let mut asked = BTreeMap::<u32, u64>::new();
            assert_eq!(actual.len(), proposals.len());
            proposals
                .iter()
                .zip(&actual)
                .for_each(|(proposal, actual)| {
                    let asked = asked.entry(proposal.seller).or_default();
                    *asked += proposal.quantity;
                    let served = *asked <= stock(proposal.seller as usize);
                    assert_eq!(actual.request, *proposal);
                    assert_eq!(actual.granted, proposal.quantity * u64::from(served));
                });
        }
        world.check()
    }

    #[test]
    fn allocation_fills_by_priority_until_stock_runs_out_on_gpu() -> Result<()> {
        for mode in [FillMode::Partial, FillMode::Whole] {
            let stock = |seller: usize| (seller * 23) as u64;
            let world = market(stock)?;
            let device = &world.device;
            let counts = Counts::new(device, 5);
            let stores = emitted(&world, &counts);
            sort::<Proposal>(
                device,
                &counts,
                &stores[1],
                &stores[2],
                FieldSpan::of::<proposal::priority>(),
                12,
            );
            sort::<Proposal>(
                device,
                &counts,
                &stores[2],
                &stores[3],
                FieldSpan::of::<proposal::seller>(),
                6,
            );
            let granted = StreamStore::new::<Granted<Proposal>>(device, "granted", CAPACITY, 4);
            Allocation {
                target: FieldSpan::of::<proposal::seller>(),
                quantity: FieldSpan::of::<proposal::quantity>(),
                capacity: seller::stock::ID,
                mode,
            }
            .run::<Proposal>(
                device,
                &counts,
                world.table("Seller"),
                &stores[3],
                &granted,
            );
            [
                (seller::stock::ID, Posting::Debit),
                (seller::sold::ID, Posting::Credit),
            ]
            .into_iter()
            .for_each(|(column, posting)| {
                Scatter {
                    target: FieldSpan::of::<proposal::seller>(),
                    value: Granted::<Proposal>::GRANT,
                    column,
                    posting,
                }
                .run(
                    device,
                    &Posted {
                        counts: &counts,
                        table: world.table("Seller"),
                        stream: &granted,
                        faults: &world.faults,
                        kinds: &world.fault_kinds,
                    },
                )
            });
            world.check()?;
            let mut expected = stores[1].download::<Proposal>(device, &counts)?;
            expected.sort_by_key(|proposal| (proposal.seller, proposal.priority, proposal.buyer));
            let mut asked = BTreeMap::<u32, u64>::new();
            let mut sold = vec![0u64; SELLERS];
            let actual = granted.download::<Granted<Proposal>>(device, &counts)?;
            assert_eq!(actual.len(), expected.len());
            expected.iter().zip(&actual).for_each(|(proposal, actual)| {
                let before = asked.entry(proposal.seller).or_default();
                let available = stock(proposal.seller as usize).saturating_sub(*before);
                let grant = match mode {
                    FillMode::Partial => available.min(proposal.quantity),
                    FillMode::Whole if available >= proposal.quantity => proposal.quantity,
                    FillMode::Whole => 0,
                };
                *before += proposal.quantity;
                sold[proposal.seller as usize] += grant;
                assert_eq!(actual.request, *proposal);
                assert_eq!(actual.granted, grant);
            });
            let sellers = world.download::<Seller, SellerMirror>()?;
            (0..SELLERS).for_each(|seller| {
                assert_eq!(sellers.sold(seller), sold[seller]);
                assert_eq!(sellers.stock(seller), stock(seller) - sold[seller]);
            });
        }
        Ok(())
    }
}
