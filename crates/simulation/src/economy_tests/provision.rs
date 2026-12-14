use anyhow::Result;
use bad_econ_compute::storage::flags::CONTROL_WORDS;
use bad_econ_domain::Good;
use bad_econ_domain::Market;
use bad_econ_domain::Phase;
use bad_econ_domain::PhaseEvidence;
use bad_econ_economy::subsystem::Trace;
use bad_econ_economy::trade::Provisioning;
use bad_econ_economy::trade::provision::*;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use bad_econ_compute::storage::layout::TICK_WORDS;
    use bad_econ_domain::{
        Experiment, Field, RetailAccount, Scenario, State,
        enterprise::{EnterpriseModel, EnterpriseState},
    };

    pub(super) fn upload(simulation: &Simulation, state: &State) {
        simulation.world.write_state(&state.values);
    }

    #[test]
    fn large_grain_markets_clear_identically_under_both_traces_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let scenario = Scenario::industrial(5000, 7, Experiment::Baseline)?;
        let mut warm = Simulation::new(scenario, device.clone())?;
        warm.advance()?;
        warm.advance()?;
        let saved = serde_json::to_vec(&warm.checkpoint()?)?;
        let cleared = |trace| -> Result<State> {
            let mut simulation =
                Simulation::from_checkpoint(serde_json::from_slice(&saved)?, device.clone())?;
            Phase::ALL
                .into_iter()
                .take_while(|&phase| phase != Phase::ProvisionPurchase)
                .try_for_each(|phase| simulation.phase(phase, Trace::Discard).map(|_| ()))?;
            ProvisionMarket {
                market: Market::Input(Good::Grain),
                provisioning: Provisioning::Standard,
            }
            .clear(
                &mut simulation.markets(),
                trace,
                &mut PhaseEvidence::default(),
            )?;
            simulation.download()
        };
        let discarded = cleared(Trace::Discard)?;
        let recorded = cleared(Trace::Record)?;
        let actors = discarded.actors.len();
        assert_eq!(
            discarded
                .values
                .iter()
                .zip(&recorded.values)
                .position(|(discard, record)| discard != record)
                .map(|index| (index / actors, index % actors)),
            None
        );
        assert!(discarded == recorded);
        Ok(())
    }

    #[test]
    fn pooled_checkout_settles_every_seller_range_at_empty_bread_shops_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(6145, 42, Experiment::Baseline)?;
        let mut initial = scenario.initial()?;
        let actors = initial.actors.len();
        let retail = scenario.fields() - RetailAccount::FIELDS;
        let households: Vec<usize> = (0..actors)
            .filter(|&actor| initial.actors.kind(actor).is_household())
            .collect();
        let shops: Vec<usize> = initial.actors.firm_indices().collect();
        for &household in &households {
            initial.set(Field::Bread, household, 0);
            initial.set(Field::Flour, household, 0);
            initial.set(Field::Grain, household, 0);
            initial.set(Field::LivingMembers, household, 3);
            initial.set(Field::FoodNeed, household, 3);
            initial.set(Field::NutritionNeed, household, 2);
            initial.set(Field::HouseholdBudget, household, 960);
            initial.set(Field::Cash, household, 10_000);
        }
        for &shop in &shops {
            initial.set_code(shop, EnterpriseModel::Store);
            initial.set_code(shop, EnterpriseState::Operating);
            initial.set(Field::RetailOpen, shop, 20);
            initial.set(Field::Price, shop, 20);
            initial.set(Field::Bread, shop, 0);
            initial.values[(retail + Good::Bread.index()) * actors + shop] = 20;
        }
        let device = bad_econ_compute::testing::device(64)?;
        let cleared = |trace| -> Result<State> {
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
            upload(&simulation, &initial);
            ProvisionMarket {
                market: Market::Household,
                provisioning: Provisioning::Minimum,
            }
            .clear(
                &mut simulation.markets(),
                trace,
                &mut PhaseEvidence::default(),
            )?;
            simulation.download()
        };
        let pooled = cleared(Trace::Discard)?;
        let separate = cleared(Trace::Record)?;
        assert_eq!(
            pooled
                .values
                .iter()
                .zip(&separate.values)
                .position(|(pooled, separate)| pooled != separate)
                .map(|index| (index / actors, index % actors)),
            None
        );
        assert!(
            households
                .iter()
                .all(|&household| pooled.get(Field::Purchased, household) == 0
                    && pooled.get(Field::Cash, household) == 10_000)
        );
        Ok(())
    }

    #[test]
    fn sparse_staple_orders_preserve_checkout_lottery_inventory_and_unfilled_demand_on_gpu()
    -> Result<()> {
        let scenario = Scenario::industrial(6145, 42, Experiment::Baseline)?;
        let mut initial = scenario.initial()?;
        let actors = initial.actors.len();
        let scenario_households = scenario.population_rows();
        let retail = scenario.fields() - RetailAccount::FIELDS;
        for actor in 0..actors {
            if initial.actors.kind(actor).is_household() {
                initial.set(Field::Bread, actor, 0);
                initial.set(Field::Flour, actor, 0);
                initial.set(Field::Grain, actor, 0);
                initial.set(Field::LivingMembers, actor, 3);
                initial.set(Field::FoodNeed, actor, 3);
                initial.set(Field::NutritionNeed, actor, 2);
                initial.set(Field::LandPlots, actor, 1);
                initial.set(Field::HouseholdBudget, actor, 960);
                initial.set(
                    Field::Cash,
                    actor,
                    match actor % 10 {
                        0 => 0,
                        1 => 1,
                        _ => 10_000,
                    },
                );
            } else {
                let price = 2 + (actor % 23) as u64;
                initial.set_code(actor, EnterpriseModel::Store);
                initial.set_code(actor, EnterpriseState::Operating);
                initial.set(Field::RetailOpen, actor, 20);
                initial.set(Field::Sales, actor, 0);
                initial.set(Field::Price, actor, price);
                initial.set(Field::Bread, actor, 3);
                initial.set(Field::Flour, actor, actor as u64 % 7);
                initial.set(Field::Grain, actor, 5);
                for good in [Good::Bread, Good::Flour, Good::Grain] {
                    initial.values[(retail + good.index()) * actors + actor] = price;
                }
            }
        }
        let device = bad_econ_compute::testing::device(64)?;
        let mut actual = Simulation::new(scenario.clone(), device.clone())?;
        let mut reference = Simulation::new(scenario, device.clone())?;
        for simulation in [&actual, &reference] {
            upload(simulation, &initial);
        }
        for market in [
            Market::Household,
            Market::Input(Good::Flour),
            Market::Input(Good::Grain),
        ] {
            for (simulation, trace) in [
                (&mut actual, Trace::Discard),
                (&mut reference, Trace::Record),
            ] {
                ProvisionMarket {
                    market,
                    provisioning: match market {
                        Market::Household => Provisioning::Choice,
                        _ => Provisioning::Standard,
                    },
                }
                .clear(
                    &mut simulation.markets(),
                    trace,
                    &mut PhaseEvidence::default(),
                )?;
            }
            let observed = actual.download()?;
            let expected = reference.download()?;
            assert_eq!(
                observed
                    .values
                    .iter()
                    .zip(&expected.values)
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                    .map(|(i, (a, b))| (i / actors, i % actors, a, b)),
                None,
                "{market:?}"
            );
            assert_eq!(
                device.read_range(
                    &actual.subsystems.economy.market.work.feedback,
                    CONTROL_WORDS,
                    actors * TICK_WORDS
                )?,
                device.read_range(
                    &reference.subsystems.economy.market.work.feedback,
                    CONTROL_WORDS,
                    actors * TICK_WORDS
                )?
            );
            if market == Market::Input(Good::Flour) {
                assert!(
                    (0..scenario_households).any(|actor| observed.get(Field::Flour, actor) > 0)
                );
            }
            if market == Market::Input(Good::Grain) {
                assert!(
                    (0..scenario_households).any(|actor| observed.get(Field::Grain, actor) > 0)
                );
            }
            if market == Market::Household {
                assert!(
                    observed
                        .actors
                        .firm_indices()
                        .filter(|&shop| observed.get(Field::Sales, shop) > 0)
                        .count()
                        >= 9
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod seller_feedback_canary {
    use super::*;
    use crate::Simulation;
    use bad_econ_compute::{Device, capabilities::Backend};
    use bad_econ_domain::{
        Experiment, Field, FirmSeed, HouseholdSeed, Identity, LayoutColumn, PerGood, PerMille,
        Population, Position, RetailAccount, Scenario, ScenarioConfig, State, Technique,
        enterprise::{CommercialNetworks, EnterpriseState, MerchantSite},
    };

    const HOUSEHOLDS: usize = 4096;
    const FIRST_STORE: usize = HOUSEHOLDS;
    const SECOND_STORE: usize = HOUSEHOLDS + 1;
    const THIRD_STORE: usize = HOUSEHOLDS + 2;

    #[derive(Clone, Copy, Debug)]
    enum Case {
        AlternateStore,
        NamedEmpty,
        TwoShortfalls,
    }

    impl Case {
        fn ration(self) -> u64 {
            match self {
                Self::TwoShortfalls => 4,
                Self::AlternateStore | Self::NamedEmpty => 2,
            }
        }

        fn shelves(self) -> [Shelf; 3] {
            match self {
                Self::AlternateStore => [(10, 5), (11, 24), (1001, 24)],
                Self::NamedEmpty => [(10, 5), (1000, 24), (1001, 24)],
                Self::TwoShortfalls => [(10, 9), (11, 2), (12, 24)],
            }
            .map(|(price, stock)| Shelf { price, stock })
        }
    }

    pub(super) struct Shelf {
        pub(super) price: u32,
        pub(super) stock: u64,
    }

    pub(super) struct BreadStores {
        pub(super) shelves: [Shelf; 3],
        pub(super) funded: usize,
        pub(super) rationed: usize,
        pub(super) ration: u64,
    }

    impl BreadStores {
        pub(super) fn open(
            self,
            device: &Device,
            configure: impl FnOnce(&mut ScenarioConfig),
            prepare: impl FnOnce(&mut State),
        ) -> Result<Simulation> {
            let mut config = Scenario::industrial(HOUSEHOLDS as u32, 42, Experiment::Baseline)?
                .config()
                .clone();
            config.coverage = 1;
            config.firms = 3;
            config.search_radius = config.map_size;
            config.commercial_networks = CommercialNetworks::Disabled;
            config.rent = None;
            config.research = None;
            config.railway = Default::default();
            config.distributors.clear();
            configure(&mut config);
            let position = Position { x: 500, y: 500 };
            config.stores = (FIRST_STORE..=THIRD_STORE)
                .map(|row| MerchantSite {
                    firm: Identity(row as u64 + 1),
                    good: Good::Bread,
                    handling_minutes: 1,
                    units_per_shift: 24,
                    reserve_days: 1,
                    margin_per_mille: PerMille::literal(250),
                })
                .collect();
            config.population = Some(Population {
                households: (0..HOUSEHOLDS)
                    .map(|row| HouseholdSeed {
                        identity: Identity(row as u64 + 1),
                        position,
                        cash: if row < self.funded { 100 } else { 0 },
                        inventories: PerGood::default(),
                        fatigue: 0,
                    })
                    .collect(),
                firms: self
                    .shelves
                    .into_iter()
                    .enumerate()
                    .map(|(index, shelf)| FirmSeed {
                        identity: Identity((FIRST_STORE + index + 1) as u64),
                        owner: Identity(1),
                        position,
                        good: Good::Bread,
                        cash: 1000,
                        inventories: Good::food([0, 0, shelf.stock]),
                        capacity: 1,
                        technique: Technique::new(1, 1, 2).expect("valid bread recipe"),
                        wage: 1,
                        price: shelf.price,
                    })
                    .collect(),
            });
            let scenario = Scenario::new(config)?;
            let mut state = scenario.initial()?;
            for buyer in 0..HOUSEHOLDS {
                let ration = u64::from(buyer < self.rationed) * self.ration;
                state.set(Field::FoodNeed, buyer, ration);
                state.set(Field::NutritionNeed, buyer, ration);
                state.set(Field::LandPlots, buyer, 0);
            }
            prepare(&mut state);
            for seller in FIRST_STORE..=THIRD_STORE {
                state.set_code(seller, EnterpriseState::Operating);
                state.set(Field::RetailOpen, seller, 24);
            }
            let simulation = Simulation::new(scenario, device.clone())?;
            super::tests::upload(&simulation, &state);
            Ok(simulation)
        }
    }

    fn fixture(device: &Device, case: Case) -> Result<Simulation> {
        BreadStores {
            shelves: case.shelves(),
            funded: 2,
            rationed: 3,
            ration: case.ration(),
        }
        .open(device, |_| (), |_| ())
    }

    fn metal() -> Result<Device> {
        let device = Device::headless(64)?;
        assert_eq!(device.capabilities.backend, Backend::Metal);
        Ok(device)
    }

    #[test]
    fn observed_partial_bread_orders() -> Result<()> {
        let device = metal()?;
        eprintln!("backend={}", device.name);
        for case in [Case::AlternateStore, Case::NamedEmpty, Case::TwoShortfalls] {
            for trace in [Trace::Discard, Trace::Record] {
                let mut full = fixture(&device, case)?;
                ProvisionMarket {
                    market: Market::Household,
                    provisioning: Provisioning::Choice,
                }
                .clear(
                    &mut full.markets(),
                    trace,
                    &mut PhaseEvidence::default(),
                )?;
                full.world.faults().check()?;
                let records = full.download()?;
                let order_field = full.world.scenario.layout().column(LayoutColumn::Retail {
                    account: RetailAccount::Orders,
                    good: Good::Bread,
                });
                let stores = [FIRST_STORE, SECOND_STORE, THIRD_STORE];
                let orders = stores.map(|seller| records.get(order_field, seller));
                let missing =
                    stores.map(|seller| records.get(Field::PrimaryRetailUnfilled, seller));
                let sales = stores.map(|seller| records.get(Field::Sales, seller));
                let cash = stores.map(|seller| records.get(Field::Cash, seller));
                let stock = stores.map(|seller| records.get(Field::Bread, seller));
                let mut bread = [0, 1, 2].map(|buyer| records.get(Field::Bread, buyer));
                bread.sort();
                match case {
                    Case::AlternateStore => {
                        assert_eq!(orders, [8, 3, 0]);
                        assert_eq!(missing, [3, 0, 0]);
                        assert_eq!(sales, [5, 3, 0]);
                        assert_eq!(cash, [1050, 1033, 1000]);
                        assert_eq!(stock, [0, 21, 24]);
                        assert_eq!(bread, [0, 4, 4]);
                    }
                    Case::NamedEmpty => {
                        assert_eq!(orders, [8, 0, 0]);
                        assert_eq!(missing, [3, 0, 0]);
                        assert_eq!(sales, [5, 0, 0]);
                        assert_eq!(cash, [1050, 1000, 1000]);
                        assert_eq!(stock, [0, 24, 24]);
                        assert_eq!(bread, [0, 1, 4]);
                    }
                    Case::TwoShortfalls => {
                        assert_eq!(orders, [16, 7, 5]);
                        assert_eq!(missing, [7, 5, 0]);
                        assert_eq!(sales, [9, 2, 5]);
                        assert_eq!(cash, [1090, 1022, 1060]);
                        assert_eq!(stock, [0, 0, 19]);
                        assert_eq!(bread, [0, 8, 8]);
                    }
                }
                eprintln!(
                    "{case:?} {trace:?} orders={orders:?} sales={sales:?} unfilled={missing:?} stock={stock:?} bread={bread:?}"
                );
            }
        }
        Ok(())
    }
    #[test]
    fn observed_home_flour_orders_survive_retries() -> Result<()> {
        let device = metal()?;
        for trace in [Trace::Discard, Trace::Record] {
            let mut simulation = fixture(&device, Case::AlternateStore)?;
            let mut initial = simulation.download()?;
            for household in 0..3 {
                initial.set(Field::LandPlots, household, 1);
                initial.set(Field::LivingMembers, household, 4);
                initial.set(Field::FoodNeed, household, 4);
                initial.set(Field::NutritionNeed, household, 4);
                initial.set(Field::HouseholdBudget, household, 960);
            }
            let layout = simulation.world.scenario.layout();
            let flour = |account| {
                layout.column(LayoutColumn::Retail {
                    account,
                    good: Good::Flour,
                })
            };
            let stores = [FIRST_STORE, SECOND_STORE, THIRD_STORE];
            for ((seller, stock), quote) in stores.into_iter().zip([5, 24, 24]).zip([10, 11, 1001])
            {
                initial.set(Field::Flour, seller, stock);
                initial.set(flour(RetailAccount::Quote), seller, quote);
            }
            super::tests::upload(&simulation, &initial);
            ProvisionMarket {
                market: Market::Input(Good::Flour),
                provisioning: Provisioning::Standard,
            }
            .clear(
                &mut simulation.markets(),
                trace,
                &mut PhaseEvidence::default(),
            )?;
            simulation.world.faults().check()?;
            let state = simulation.download()?;
            let mut purchases = [0, 1, 2].map(|buyer| state.get(Field::Flour, buyer));
            purchases.sort();
            let orders = stores.map(|seller| state.get(flour(RetailAccount::Orders), seller));
            let sales = stores.map(|seller| state.get(Field::Sales, seller));
            let stock = stores.map(|seller| state.get(Field::Flour, seller));
            eprintln!(
                "market=Flour trace={trace:?} orders={orders:?} sales={sales:?} stock={stock:?} purchases={purchases:?}"
            );
            assert_eq!(purchases, [0, 4, 4]);
            assert_eq!(orders, [8, 3, 0]);
            assert_eq!(sales, [5, 3, 0]);
            assert_eq!(stock, [0, 21, 24]);
        }
        Ok(())
    }

    #[test]
    fn seller_observation_capacity_replays_the_audited_day() -> Result<()> {
        use bad_econ_economy::market::feedback::{RECORD_WORDS, record_start};
        let device = metal()?;
        let scenario = fixture(&device, Case::NamedEmpty)?.world.scenario;
        let mut expected = Simulation::new(scenario.clone(), device.clone())?;
        let mut actual = Simulation::new(scenario, device.clone())?;
        let count = actual.world.economy.config.actors as usize;
        let minimum_capacity = record_start(count) + RECORD_WORDS;
        actual.subsystems.economy.market.work.feedback = device.empty(minimum_capacity);
        expected.advance()?;
        actual.advance()?;
        assert!(
            actual
                .subsystems
                .economy
                .market
                .work
                .feedback
                .meta
                .num_elements()
                > minimum_capacity
        );
        let replayed = serde_json::to_vec(&actual.checkpoint()?)?;
        let original = serde_json::to_vec(&expected.checkpoint()?)?;
        assert!(replayed == original);
        Ok(())
    }

    #[test]
    fn seller_observation_capacity_replays_recorded_phases_from_the_audited_day() -> Result<()> {
        use bad_econ_domain::Phase;
        use bad_econ_economy::market::feedback::{RECORD_WORDS, record_start};
        let device = metal()?;
        let scenario = fixture(&device, Case::NamedEmpty)?.world.scenario;
        let mut expected = Simulation::new(scenario.clone(), device.clone())?;
        let mut actual = Simulation::new(scenario, device.clone())?;
        let count = actual.world.economy.config.actors as usize;
        let minimum_capacity = record_start(count) + RECORD_WORDS;
        actual.subsystems.economy.market.work.feedback = device.empty(minimum_capacity);
        Phase::ALL.into_iter().try_for_each(|phase| {
            assert_eq!(
                actual.phase(phase, Trace::Record)?,
                expected.phase(phase, Trace::Record)?,
                "{phase:?}"
            );
            Ok::<_, anyhow::Error>(())
        })?;
        assert!(
            actual
                .subsystems
                .economy
                .market
                .work
                .feedback
                .meta
                .num_elements()
                > minimum_capacity
        );
        let replayed = serde_json::to_vec(&actual.checkpoint()?)?;
        let original = serde_json::to_vec(&expected.checkpoint()?)?;
        assert!(replayed == original);
        Ok(())
    }
}

#[cfg(test)]
mod dormant_rail {
    use crate::{Simulation, Trace};
    use anyhow::Result;
    use bad_econ_domain::{Experiment, Field, Phase, Scenario};
    use bad_econ_economy::transport::{NetworkActivity, RouteAvailability};

    #[test]
    fn dormant_rail_markets_restore_route_availability_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let scenario = Scenario::industrial(4097, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario, device)?;
        for _ in 0..2 {
            for phase in Phase::ALL {
                if let Phase::ProvisionPurchase = phase {
                    let mut state = simulation.download()?;
                    let firms = state.actors.firm_indices().collect::<Vec<_>>();
                    for firm in firms {
                        state.set(Field::RailOperating, firm, 0);
                    }
                    super::tests::upload(&simulation, &state);
                }
                simulation.phase(phase, Trace::Discard)?;
                assert_eq!(
                    simulation.world.economy.config.transport.rail.availability,
                    RouteAvailability::Available,
                );
            }
            assert_eq!(
                simulation.subsystems.economy.modes.network_activity,
                NetworkActivity::Dormant
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod shop_knowledge {
    use super::seller_feedback_canary::{BreadStores, Shelf};
    use super::*;
    use crate::Simulation;
    use bad_econ_compute::Device;
    use bad_econ_domain::{Field, ShopDiscovery, State};

    const HOUSEHOLDS: usize = 4096;
    const SHOPPERS: usize = 4;
    const DEAR: usize = HOUSEHOLDS;
    const CHEAP: usize = HOUSEHOLDS + 1;
    const MIDDLE: usize = HOUSEHOLDS + 2;

    #[derive(Clone, Copy, Debug)]
    enum Information {
        Unaware,
        Informed,
    }

    impl Information {
        fn discovery(self) -> Result<ShopDiscovery> {
            match self {
                Self::Unaware => ShopDiscovery::try_from(0),
                Self::Informed => Ok(ShopDiscovery::COMPLETE),
            }
        }

        fn regular(self, buyer: usize) -> u64 {
            match (self, buyer % 2) {
                (Self::Unaware, 0) => DEAR as u64 + 1,
                _ => CHEAP as u64 + 1,
            }
        }
    }

    fn fixture(device: &Device) -> Result<Simulation> {
        let unaware = ShopDiscovery::try_from(0)?;
        BreadStores {
            shelves: [12, 10, 11].map(|price| Shelf { price, stock: 24 }),
            funded: SHOPPERS,
            rationed: SHOPPERS,
            ration: 2,
        }
        .open(
            device,
            |config| config.behavior.shop_discovery = unaware,
            |state| {
                (0..SHOPPERS)
                    .filter(|buyer| buyer % 2 == 0)
                    .for_each(|buyer| state.set(Field::BreadShop, buyer, DEAR as u64 + 1))
            },
        )
    }

    fn shop(device: &Device, information: Information, trace: Trace) -> Result<State> {
        let mut simulation = fixture(device)?;
        simulation.set_shop_discovery(information.discovery()?);
        ProvisionMarket {
            market: Market::Household,
            provisioning: Provisioning::Choice,
        }
        .clear(
            &mut simulation.markets(),
            trace,
            &mut PhaseEvidence::default(),
        )?;
        simulation.world.faults().check()?;
        simulation.download()
    }

    #[test]
    fn households_compare_bread_prices_only_at_shops_they_know_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        for information in [Information::Unaware, Information::Informed] {
            let checkout = shop(&device, information, Trace::Discard)?;
            let traced = shop(&device, information, Trace::Record)?;
            assert_eq!(checkout.values, traced.values, "{information:?}");
            let regulars = (0..SHOPPERS)
                .map(|buyer| checkout.get(Field::BreadShop, buyer))
                .collect::<Vec<_>>();
            let expected = (0..SHOPPERS)
                .map(|buyer| information.regular(buyer))
                .collect::<Vec<_>>();
            assert_eq!(regulars, expected, "{information:?}");
            let sales = [DEAR, CHEAP, MIDDLE].map(|store| checkout.get(Field::Sales, store));
            match information {
                Information::Unaware => {
                    assert!(
                        sales[0] > 0 && sales[0] == sales[1] && sales[2] == 0,
                        "{sales:?}"
                    )
                }
                Information::Informed => {
                    assert!(sales[0] == 0 && sales[1] > 0 && sales[2] == 0, "{sales:?}")
                }
            }
            assert!((0..SHOPPERS).all(|buyer| checkout.get(Field::Bread, buyer) > 0));
        }
        Ok(())
    }
}
