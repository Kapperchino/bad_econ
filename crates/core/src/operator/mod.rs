mod allocate;
mod clearing;
mod climb;
mod crews;
mod extreme;
mod forecast;
mod interface;
mod ladder;
mod order;
mod pool;
mod prefix;
mod room;
mod rows;
mod scatter;
mod segments;
mod square;
mod terms;
mod trades;

pub use allocate::{Allocation, FillMode};
pub use clearing::{Clearing, Leftovers, Side, Sorted, Terms};
pub use interface::{Matching, Operator, OperatorRun};
pub use ladder::{
    Bazaar, Cleared, LOT_BITS, Ladder, Level, Places, Rung, Stand, Supply, SupplyHost, Turn, Want,
    WantHost, supply, want,
};
pub use order::{Compaction, OrderKey, Ordering, compact, sort, sort_whole};
pub use pool::{Pool, Unspent};
pub use prefix::{prefix_words, tick_prefix, tick_prefix_at};
pub use room::{Opening, OpeningExpand, Room, RoomView, RoomViewExpand, RoomViewLaunch};
pub use scatter::{Posted, Posting, Scatter};
pub use terms::{Fare, PriceOrder, Sharing, Trade, TradeHost, Welcome, trade};
pub use trades::{Booked, Claimed, TradeBook, TradeRows};

#[cfg(test)]
mod testing {
    use crate::stream::{Record, StreamStore};
    use bad_econ_compute::Device;

    pub fn mixed(value: usize, span: usize) -> usize {
        (value.wrapping_mul(2_654_435_761) ^ (value >> 5)) % span
    }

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
        stream::{Counts, FieldSpan, Granted, StreamStore},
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

    #[table]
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
