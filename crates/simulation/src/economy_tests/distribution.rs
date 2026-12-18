pub(crate) mod tests {
    use anyhow::{Context, Result};
    use bad_econ_domain::{Identity, Row};

    use crate::{Simulation, Trace};
    use bad_econ_domain::{
        Checkpoint, ColumnIndex, Economy, Experiment, Field, FirmSeed, Good, HouseholdSeed,
        LayoutColumn, PerGood, Phase, Population, Position, RetailAccount, Scenario, State,
        StateColumn, StateLayout, Technique,
        enterprise::{HouseholdProduction, MerchantSite},
    };

    const WAREHOUSE: u64 = 2;
    const CUSTOMER: u64 = 3;
    const NEARBY_STORE: u64 = 4;
    const BOOKED: u64 = 400;
    const STOCK: u64 = 1_000;
    const HANDLING: u64 = 1;

    struct FlourShelf {
        layout: StateLayout,
        actor: usize,
    }

    impl FlourShelf {
        fn new(scenario: &Scenario, identity: u64) -> Result<Self> {
            Ok(Self {
                layout: scenario.layout(),
                actor: scenario
                    .row_of(Identity(identity))
                    .map(|Row(row)| row)
                    .context("missing flour account")?,
            })
        }

        fn column(&self, account: RetailAccount) -> ColumnIndex {
            self.layout.column(LayoutColumn::Retail {
                account,
                good: Good::Flour,
            })
        }

        fn set(&self, state: &mut State, account: RetailAccount, value: u64) {
            state.set(self.column(account), self.actor, value);
        }

        fn get(&self, state: &State, account: RetailAccount) -> u64 {
            state.get(self.column(account), self.actor)
        }
    }

    struct WarehouseInventory {
        flour: u64,
        wood: u64,
    }

    fn clearance_market(inventory: WarehouseInventory) -> Result<Scenario> {
        let mut config = Scenario::baseline(1, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.economy = Economy::Industrial;
        config.household_production = HouseholdProduction::industrial();
        config.behavior.wage_increment = 0;
        let site = Position { x: 500, y: 500 };
        let customer_position = Position { x: 600, y: 500 };
        let mut food = PerGood::default();
        food[Good::Bread] = 100;
        let mut surplus = PerGood::default();
        surplus[Good::Flour] = inventory.flour;
        surplus[Good::Wood] = inventory.wood;
        let extraction = Technique::new(1, 0, 1)?;
        let baking = Technique::new(1, 1, 1)?;
        let firm = |identity, good, position, inventories, technique| FirmSeed {
            identity: Identity(identity),
            good,
            position,
            inventories,
            technique,
            owner: Identity(1),
            cash: 5_000,
            capacity: 1,
            wage: 1,
            price: 300,
        };
        config.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: Identity(1),
                position: site,
                cash: 5_000,
                inventories: food,
                fatigue: 0,
            }],
            firms: vec![
                firm(WAREHOUSE, Good::Wood, site, surplus, extraction),
                firm(
                    CUSTOMER,
                    Good::Bread,
                    customer_position,
                    PerGood::default(),
                    baking,
                ),
                firm(NEARBY_STORE, Good::Bread, site, PerGood::default(), baking),
            ],
        });
        let merchant = |firm, good| MerchantSite {
            firm: Identity(firm),
            good,
            handling_minutes: 1,
            units_per_shift: 1,
            reserve_days: 1,
            margin_per_mille: bad_econ_domain::PerMille::literal(250),
        };
        config.distributors = vec![merchant(WAREHOUSE, Good::Wood)];
        config.stores = [CUSTOMER, NEARBY_STORE]
            .into_iter()
            .map(|identity| merchant(identity, Good::Bread))
            .collect();
        Scenario::new(config)
    }

    #[test]
    fn wholesale_flour_clearance_survives_open_and_sells_to_merchants_on_gpu() -> Result<()> {
        let scenario = clearance_market(WarehouseInventory {
            flour: STOCK,
            wood: 0,
        })?;
        let warehouse = FlourShelf::new(&scenario, WAREHOUSE)?;
        let customer = FlourShelf::new(&scenario, CUSTOMER)?;
        let road = bad_econ_domain::railway::Carting::of(scenario.config().shifts).fare(
            scenario.config().wage,
            Good::Flour,
            1,
        );
        let Row(worker) = scenario.row_of(Identity(1)).context("missing worker")?;
        let mut initial = scenario.initial()?;
        initial.set(Field::Job, worker, warehouse.actor as u64 + 1);
        initial.set(Field::JobDaysRemaining, worker, 14);
        warehouse.set(&mut initial, RetailAccount::Cost, BOOKED);
        warehouse.set(&mut initial, RetailAccount::Quote, BOOKED + HANDLING);
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation =
            Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, device.clone())?;
        simulation.advance()?;
        let mut closed = simulation.download()?;
        let ask = warehouse.get(&closed, RetailAccount::Quote);
        let reserve = scenario.ring() as u64 + 1;
        assert!((road + HANDLING..BOOKED + HANDLING).contains(&ask));
        assert_eq!(warehouse.get(&closed, RetailAccount::Orders), 0);
        assert_eq!(closed.get(Field::Flour, warehouse.actor), STOCK);
        customer.set(&mut closed, RetailAccount::Demand, 1);
        customer.set(
            &mut closed,
            RetailAccount::Position,
            bad_econ_domain::position::PositionState::Trading.opening_word(),
        );
        customer.set(&mut closed, RetailAccount::Quote, 2 * BOOKED);
        closed.set(Field::Job, worker, warehouse.actor as u64 + 1);
        closed.set(Field::JobDaysRemaining, worker, 14);

        {
            let quote = ask;
            warehouse.set(&mut closed, RetailAccount::Quote, quote);
            let mut trial =
                Simulation::from_checkpoint(Checkpoint::new(&scenario, &closed)?, device.clone())?;
            for phase in Phase::ALL {
                trial.phase(phase, Trace::Discard)?;
                match phase {
                    Phase::WorkPayment => {
                        let state = trial.download()?;
                        assert_eq!(warehouse.get(&state, RetailAccount::Quote), quote);
                        assert_eq!(state.get(Field::RetailOpen, warehouse.actor), HANDLING);
                    }
                    Phase::ProvisionPurchase => {
                        let state = trial.download()?;
                        let quantity = 1;
                        assert_eq!(state.get(Field::Flour, warehouse.actor), STOCK - quantity);
                        assert_eq!(state.get(Field::Sales, warehouse.actor), quantity);
                        assert_eq!(state.get(Field::RoadFreight, customer.actor), quantity);
                        assert_eq!(
                            state.get(StateColumn::Transit(Good::Flour), customer.actor),
                            quantity
                        );
                        assert_eq!(
                            customer.get(&state, RetailAccount::Cost),
                            (quote + road) * quantity
                        );
                    }
                    Phase::AccountsDecisions => {
                        let state = trial.download()?;
                        assert_eq!(warehouse.get(&state, RetailAccount::Orders), reserve);
                        assert!(warehouse.get(&state, RetailAccount::Quote) <= ask);
                        assert_eq!(warehouse.get(&state, RetailAccount::Cost), BOOKED);
                    }
                    _ => (),
                }
            }
        }
        let capped = clearance_market(WarehouseInventory {
            flour: reserve + 1,
            wood: 1,
        })?;
        let warehouse = FlourShelf::new(&capped, WAREHOUSE)?;
        let customer = FlourShelf::new(&capped, CUSTOMER)?;
        let mut initial = capped.initial()?;
        initial.set(Field::Job, worker, warehouse.actor as u64 + 1);
        initial.set(Field::JobDaysRemaining, worker, 14);
        initial.set(Field::Demand, warehouse.actor, 1);
        warehouse.set(&mut initial, RetailAccount::Demand, 1);
        warehouse.set(&mut initial, RetailAccount::Cost, BOOKED);
        warehouse.set(&mut initial, RetailAccount::Quote, ask);
        customer.set(&mut initial, RetailAccount::Demand, 1);
        customer.set(
            &mut initial,
            RetailAccount::Position,
            bad_econ_domain::position::PositionState::Trading.opening_word(),
        );
        customer.set(&mut initial, RetailAccount::Quote, 2 * BOOKED);

        let checkpoint =
            Checkpoint::new(&capped, &initial).context("checkpoint with forecast reserve")?;
        let mut trial = Simulation::from_checkpoint(checkpoint, device)?;
        for phase in Phase::ALL {
            trial.phase(phase, Trace::Discard)?;
            match phase {
                Phase::WorkPayment => {
                    let state = trial.download()?;
                    assert_eq!(warehouse.get(&state, RetailAccount::Quote), ask);
                    assert_eq!(state.get(Field::RetailOpen, warehouse.actor), 2);
                }
                Phase::ProvisionPurchase => {
                    let state = trial.download()?;
                    assert_eq!(state.get(Field::Flour, warehouse.actor), reserve);
                    assert_eq!(state.get(Field::Sales, warehouse.actor), 1);
                }
                Phase::AccountsDecisions => {
                    let state = trial.download()?;
                    assert!(warehouse.get(&state, RetailAccount::Quote) >= ask);
                }
                _ => (),
            }
        }
        Ok(())
    }
}
