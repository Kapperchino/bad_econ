use anyhow::{Context, Result};

use crate::{
    domain::{
        Checkpoint, Economy, Experiment, Field, FirmSeed, Good, HouseholdSeed, Phase, Population,
        Position, RetailAccount, Scenario, State, TRANSIT_FIELDS, Technique,
        enterprise::{HouseholdProduction, MerchantSite},
    },
    simulation::{Simulation, Trace},
};

const WAREHOUSE: u64 = 2;
const CUSTOMER: u64 = 3;
const NEARBY_STORE: u64 = 4;
const BOOKED: u64 = 400;
const STOCK: u64 = 1_000;
const HANDLING: u64 = 1;
const ROAD: u64 = 3;

struct FlourShelf {
    retail_base: usize,
    actor: usize,
}

impl FlourShelf {
    fn new(scenario: &Scenario, identity: u64) -> Result<Self> {
        let retail_base = scenario.fields() - RetailAccount::FIELDS + Good::Flour as usize - 1;
        Ok(Self {
            retail_base,
            actor: scenario
                .index_of(identity)
                .context("missing flour account")?,
        })
    }

    fn coordinate(&self, state: &State, account: RetailAccount) -> usize {
        (self.retail_base + account as usize * Good::COUNT) * state.actors.len() + self.actor
    }

    fn set(&self, state: &mut State, account: RetailAccount, value: u64) {
        let coordinate = self.coordinate(state, account);
        state.values[coordinate] = value;
    }

    fn get(&self, state: &State, account: RetailAccount) -> u64 {
        state.values[self.coordinate(state, account)]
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
    let mut food = [0; Good::COUNT];
    food[Good::Bread as usize - 1] = 100;
    let mut surplus = [0; Good::COUNT];
    surplus[Good::Flour as usize - 1] = inventory.flour;
    surplus[Good::Wood as usize - 1] = inventory.wood;
    let extraction = Technique::new(1, 0, 1)?;
    let baking = Technique::new(1, 1, 1)?;
    let firm = |identity, good, position, inventories, technique| FirmSeed {
        identity,
        good,
        position,
        inventories,
        technique,
        owner: 1,
        cash: 5_000,
        capacity: 1,
        wage: 1,
        price: 300,
    };
    config.population = Some(Population {
        households: vec![HouseholdSeed {
            identity: 1,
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
                [0; Good::COUNT],
                baking,
            ),
            firm(NEARBY_STORE, Good::Bread, site, [0; Good::COUNT], baking),
        ],
    });
    let merchant = |firm, good| MerchantSite {
        firm,
        good,
        handling_minutes: 1,
        units_per_shift: 1,
        reserve_days: 1,
        margin_per_mille: crate::domain::PerMille::literal(250),
    };
    config.distributors = vec![merchant(WAREHOUSE, Good::Wood)];
    config.stores = [CUSTOMER, NEARBY_STORE]
        .into_iter()
        .map(|identity| merchant(identity, Good::Bread))
        .collect();
    Scenario::new(config)
}

#[test]
fn wholesale_flour_clearance_survives_open_and_clears_above_delivery_cost_on_gpu() -> Result<()> {
    let scenario = clearance_market(WarehouseInventory {
        flour: STOCK,
        wood: 0,
    })?;
    let warehouse = FlourShelf::new(&scenario, WAREHOUSE)?;
    let customer = FlourShelf::new(&scenario, CUSTOMER)?;
    let worker = scenario.index_of(1).context("missing worker")?;
    let mut initial = scenario.initial()?;
    initial.set(Field::Job, worker, warehouse.actor as u64 + 1);
    initial.set(Field::JobDaysRemaining, worker, 14);
    warehouse.set(&mut initial, RetailAccount::Cost, BOOKED);
    warehouse.set(&mut initial, RetailAccount::Quote, BOOKED + HANDLING);
    let device = crate::simulation::tests::device(64)?;
    let mut simulation =
        Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, device.clone())?;
    simulation.advance()?;
    let mut closed = simulation.download()?;
    let ask = warehouse.get(&closed, RetailAccount::Quote);
    let reserve = scenario.ring() as u64 + 1;
    assert_eq!(ask, 380);
    assert_eq!(warehouse.get(&closed, RetailAccount::Orders), 0);
    assert_eq!(closed.get(Field::Flour, warehouse.actor), STOCK);
    customer.set(&mut closed, RetailAccount::Demand, 1);
    closed.set(Field::Job, worker, warehouse.actor as u64 + 1);
    closed.set(Field::JobDaysRemaining, worker, 14);

    for quote in [ask, ROAD] {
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
                    let quantity = u64::from(quote >= ROAD + HANDLING);
                    assert_eq!(state.get(Field::Flour, warehouse.actor), STOCK - quantity);
                    assert_eq!(state.get(Field::Sales, warehouse.actor), quantity);
                    assert_eq!(
                        state.get(Field::OutboundFreight, warehouse.actor),
                        quantity * ROAD
                    );
                    let flour_in_transit = (TRANSIT_FIELDS + Good::Flour as usize - 1)
                        * state.actors.len()
                        + customer.actor;
                    assert_eq!(state.values[flour_in_transit], quantity);
                    assert_eq!(customer.get(&state, RetailAccount::Cost), quote * quantity);
                }
                Phase::AccountsDecisions if quote == ask => {
                    let state = trial.download()?;
                    assert_eq!(warehouse.get(&state, RetailAccount::Orders), reserve);
                    assert_eq!(warehouse.get(&state, RetailAccount::Quote), ask);
                    assert_eq!(warehouse.get(&state, RetailAccount::Cost), BOOKED);
                }
                _ => (),
            }
        }
    }
    eprintln!("discounted delivery settled and a quote below marginal cost was rejected");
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
                assert!(warehouse.get(&state, RetailAccount::Quote) >= BOOKED + HANDLING);
            }
            _ => (),
        }
    }
    Ok(())
}
