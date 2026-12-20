#[cfg(test)]
mod tests {
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_domain::{
        Experiment, Field, FirmSeed, Good, HouseholdSeed, Identity, Market, PerGood, Phase,
        Population, Position, Row, Scenario, Technique,
        enterprise::{CommercialNetworks, MerchantSite},
    };
    use bad_econ_economy::market::{
        producer_bids::{self, SellerDirectory},
        stall::Ground,
    };

    #[test]
    fn a_dealer_buys_from_the_producer_on_its_own_spot_on_gpu() -> Result<()> {
        let mut config = Scenario::baseline(1, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Enabled;
        let device = bad_econ_compute::testing::device(64)?;
        config.firms = device.workgroup() + 1;
        let site = Position { x: 500, y: 500 };
        let technique = Technique::new(60, 1, 10)?;
        let quote = 150;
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
        let mut simulation = Simulation::new(scenario, device.clone())?;
        let opening = simulation.download()?;
        let parameters = simulation
            .markets_ref()
            .context()
            .first_round_parameters(Phase::ProvisionPurchase, Market::Input(Good::Tools))?;
        producer_bids::collect(
            simulation.world.hosted()?,
            Ground {
                spatial: &simulation.world.economy.spatial,
                feedback: &simulation.subsystems.economy.feedback,
            },
            &parameters,
            SellerDirectory::Firms,
            bad_econ_economy::transport::NetworkActivity::Dormant,
        )?;
        simulation.world.faults().check()?;
        let closing = simulation.download()?;
        let stock = Field::inventory(Good::Tools);
        let sold = opening.get(stock, seller) - closing.get(stock, seller);
        assert!(sold > 0);
        assert_eq!(closing.get(Field::Purchased, buyer), sold);
        assert_eq!(
            closing.get(Field::Cash, seller) - opening.get(Field::Cash, seller),
            80 * sold
        );
        assert_eq!(
            opening.get(Field::Cash, buyer) - closing.get(Field::Cash, buyer),
            80 * sold
        );
        Ok(())
    }
}
