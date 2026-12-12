use bad_econ_compute::system::Kernel;
use bad_econ_compute::system::Partitioning;
use bad_econ_compute::system::Tiling;
use bad_econ_domain::Market;
use bad_econ_domain::enterprise::CommercialNetworks;
use bad_econ_economy::market::producer_bids::*;
use bad_econ_economy::prelude::*;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_domain::{
        Experiment, FirmSeed, HouseholdSeed, PerGood, Population, Position, Scenario, Technique,
        enterprise::MerchantSite,
    };
    use bad_econ_domain::{Identity, Row};

    #[derive(CubeType, CubeLaunch)]
    struct DistributorInput {
        state: Words,
        actors: ActorTable,
        config: EconomyConfig,
        tables: MarketTables,
        bids: Words,
        firms: u32,
        stocks: Words,
        buyers: Words,
    }

    struct ChooseDistributor;

    #[cube]
    impl Kernel for ChooseDistributor {
        type Input = DistributorInput;

        fn execute(mut input: DistributorInput, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let slot = members.item;
                    if slot < input.stocks.len() {
                        let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                        let ask = Ask {
                            seller: 0u32,
                            x: 100u32,
                            y: 31u32,
                            price: 1u32,
                            stock: ticks(input.stocks.get(slot), 0),
                            rotation: 0u32,
                        };
                        let table = BidTable::new(input.firms);
                        input.buyers.set(
                            slot,
                            ask.best_bid(
                                &input.tables,
                                &economy,
                                &table,
                                &input.bids,
                                input.firms,
                                u32::MAX,
                                BidClearing::Mailbox,
                            )
                            .buyer,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn partial_bids_keep_distant_buyers_and_full_bids_preserve_distance_ties_on_gpu() -> Result<()>
    {
        let mut config = Scenario::baseline(100, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Enabled;
        config.map_size = 1024;
        config.search_radius = 100;
        let device = bad_econ_compute::testing::device(64)?;
        let simulation = Simulation::new(Scenario::new(config)?, device.clone())?;
        let mut orders = vec![
            (7u32, 100u32, 30u32, 1u32),
            (6, 103, 31, 4),
            (2, 100, 34, 4),
            (1, 100, 66, 8),
        ];
        orders.extend((8..22).map(|id| (id, 190 + id, 31, 0)));
        orders.sort_by_key(|&(_, x, y, _)| (y / 32, x));
        let firms = orders.len();
        let mut bids = vec![0; BID_COLUMNS * firms + BID_BORDER_WORDS];
        let borders = BID_COLUMNS * firms + BID_BORDERS;
        for (slot, (buyer, x, y, quantity)) in orders.into_iter().enumerate() {
            let at = BID_FIELDS * firms + slot * BID_WORDS;
            bids[at..at + BID_WORDS]
                .copy_from_slice(&[buyer, x, y, 10_000, quantity, 0, 100_000, 0]);
            bids[borders + (y / 32) as usize + 1] += 1;
        }
        for row in 1..BID_BORDERS {
            bids[borders + row] += bids[borders + row - 1];
        }
        let stocks = device.tensor(&[1, 4, 5, 9]);
        let buyers = device.empty(4);
        ChooseDistributor::launch_tiled(
            &device,
            Tiling::whole(ITEMS, 4, device.workgroup()),
            |_| DistributorInputLaunch {
                state: simulation.world.economy.state.buffer_arg(),
                actors: simulation.world.economy.actors.buffer_arg(),
                config: simulation.world.economy.config.launch(),
                tables: simulation.world.economy.config.tables(),
                bids: (device.tensor(&bids)).buffer_arg(),
                firms: firms as u32,
                stocks: stocks.buffer_arg(),
                buyers: buyers.buffer_arg(),
            },
        );
        assert_eq!(device.read(&buyers)?, [7, 2, 1, 1]);
        Ok(())
    }

    #[test]
    fn producer_bid_compaction_preserves_the_first_wholesalers_terms_on_gpu() -> Result<()> {
        let mut config = Scenario::baseline(1, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Enabled;
        let device = bad_econ_compute::testing::device(64)?;
        config.firms = device.workgroup() + 1;
        let site = Position { x: 500, y: 500 };
        let technique = Technique::new(60, 1, 10)?;
        let quote = 137;
        config.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: Identity(1),
                position: site,
                cash: 1000,
                inventories: PerGood::default(),
                fatigue: 0,
            }],
            firms: (2..2 + u64::from(config.firms))
                .map(|identity| {
                    let mut inventories = PerGood::default();
                    inventories[Good::Tools] = 100 * u64::from(identity == 3);
                    FirmSeed {
                        identity: Identity(identity),
                        position: site,
                        owner: Identity(1),
                        good: Good::Tools,
                        cash: 1_000_000,
                        inventories,
                        capacity: 1,
                        technique,
                        wage: 1,
                        price: if identity == 2 { quote } else { 80 },
                    }
                })
                .collect(),
        });
        config.distributors = vec![MerchantSite {
            firm: Identity(2),
            good: Good::Tools,
            handling_minutes: 60,
            units_per_shift: 1,
            reserve_days: 3,
            margin_per_mille: bad_econ_domain::PerMille::literal(100),
        }];
        let scenario = Scenario::new(config)?;
        let Row(buyer) = scenario.row_of(Identity(2)).expect("seeded distributor");
        let Row(seller) = scenario.row_of(Identity(3)).expect("seeded producer");
        let simulation = Simulation::new(scenario, device.clone())?;
        let count = simulation.world.scenario.actors();
        let parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Input(Good::Tools),
            count,
        )?;
        let orders = &simulation.world.economy.config.producer_bids;
        bad_econ_economy::market::producer_bids::collect(
            orders,
            simulation.world.gpu(),
            &simulation.world.economy.spatial,
            &simulation.world.economy.control,
            &parameters,
            BidRound::Open,
            SellerDirectory::Firms,
        );
        let bid = device.read_range(&orders.bids, BID_FIELDS * orders.count, BID_WORDS)?;
        assert_eq!(&bid[..4], &[buyer as u32, site.x, site.y, quote]);
        assert!(bid[4] > 0 && bid[6] > 0);
        let offer = device.read_range(
            &simulation.world.economy.config.market_table,
            MAILBOX_START + buyer,
            1,
        )?;
        assert_eq!(
            offer,
            [u32::MAX - (seller as u32 ^ parameters.settlement_rotation)]
        );
        Ok(())
    }
}
