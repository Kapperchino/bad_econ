use anyhow::Result;
use bad_econ_domain::Good;
use bad_econ_domain::Market;
use bad_econ_economy::trade::Provisioning;
use bad_econ_economy::trade::provision::*;

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use bad_econ_domain::{
        Experiment, Field, RetailAccount, Scenario, State,
        enterprise::{EnterpriseModel, EnterpriseState},
    };

    pub(super) fn provision(
        simulation: &mut Simulation,
        market: Market,
        provisioning: Provisioning,
    ) -> Result<State> {
        ProvisionMarket {
            market,
            provisioning,
        }
        .clear(&mut simulation.markets())?;
        simulation.world.check()?;
        simulation.download()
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
            initial
                .values
                .set((retail + Good::Bread.index()) * actors + shop, 20);
        }
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::new(scenario, device)?;
        simulation.world.write_state(&initial.values);
        let pooled = provision(&mut simulation, Market::Household, Provisioning::Minimum)?;
        assert!(
            households
                .iter()
                .all(|&household| pooled.get(Field::Purchased, household) == 0
                    && pooled.get(Field::Cash, household) == 10_000)
        );
        Ok(())
    }
}

mod seller_feedback_canary {
    use super::{tests::provision, *};
    use crate::Simulation;
    use bad_econ_compute::Device;
    use bad_econ_core::table::TableName;
    use bad_econ_domain::{
        Experiment, Field, FirmSeed, HouseholdSeed, Identity, LayoutColumn, PerGood, PerMille,
        Population, Position, RetailAccount, Scenario, ScenarioConfig, State, Technique,
        enterprise::{CommercialNetworks, EnterpriseModel, EnterpriseState, MerchantSite},
    };
    use bad_econ_world::tables::LocalMarket;

    const HOUSEHOLDS: usize = 4096;
    const FIRST_STORE: usize = HOUSEHOLDS;
    const STORES: [usize; 3] = [FIRST_STORE, FIRST_STORE + 1, FIRST_STORE + 2];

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
            config.stores = STORES
                .into_iter()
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
            for seller in STORES {
                state.set_code(seller, EnterpriseState::Operating);
                state.set(Field::RetailOpen, seller, 24);
            }
            prepare(&mut state);
            let mut simulation = Simulation::new(scenario, device.clone())?;
            simulation.world.write_state(&state.values);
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

    fn bread_orders(simulation: &Simulation, records: &State) -> [u64; 3] {
        let orders = simulation
            .world
            .scenario
            .layout()
            .column(LayoutColumn::Retail {
                account: RetailAccount::Orders,
                good: Good::Bread,
            });
        STORES.map(|store| records.get(orders, store))
    }

    #[test]
    fn observed_partial_bread_orders() -> Result<()> {
        let device = Device::headless(64)?;
        eprintln!("backend={}", device.name);
        for case in [Case::AlternateStore, Case::NamedEmpty, Case::TwoShortfalls] {
            let mut full = fixture(&device, case)?;
            let records = provision(&mut full, Market::Household, Provisioning::Choice)?;
            let orders = bread_orders(&full, &records);
            let missing = STORES.map(|seller| records.get(Field::PrimaryRetailUnfilled, seller));
            let sales = STORES.map(|seller| records.get(Field::Sales, seller));
            let cash = STORES.map(|seller| records.get(Field::Cash, seller));
            let stock = STORES.map(|seller| records.get(Field::Bread, seller));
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
                "{case:?} orders={orders:?} sales={sales:?} unfilled={missing:?} stock={stock:?} bread={bread:?}"
            );
        }
        Ok(())
    }
    #[test]
    fn a_shortage_reaches_every_bare_shop_without_counting_an_order_twice_on_gpu() -> Result<()> {
        const FAMILIES: usize = 300;
        let device = Device::headless(64)?;
        let mut simulation = BreadStores {
            shelves: [10, 11, 12].map(|price| Shelf { price, stock: 0 }),
            funded: FAMILIES,
            rationed: FAMILIES,
            ration: 1,
        }
        .open(&device, |_| (), |_| ())?;
        let records = provision(&mut simulation, Market::Household, Provisioning::Choice)?;
        let orders = bread_orders(&simulation, &records);
        let wanted = 2 * FAMILIES as u64;
        assert_eq!(orders.iter().sum::<u64>(), wanted, "{orders:?}");
        assert!(orders.iter().all(|&asked| asked * 4 > wanted), "{orders:?}");
        Ok(())
    }

    #[derive(Clone, Copy)]
    struct Business {
        model: EnterpriseModel,
        status: EnterpriseState,
    }

    impl Business {
        fn store(status: EnterpriseState) -> Self {
            Self {
                model: EnterpriseModel::Store,
                status,
            }
        }

        fn bakery(status: EnterpriseState) -> Self {
            Self {
                model: EnterpriseModel::Producer,
                status,
            }
        }
    }

    struct Shortage {
        asked: [u64; 3],
        unserved: u64,
    }

    impl Shortage {
        const FAMILIES: usize = 300;
        const ORDERS: u64 = 2 * Self::FAMILIES as u64;

        fn at(businesses: [Business; 3]) -> Result<Self> {
            let mut simulation = BreadStores {
                shelves: [10, 11, 12].map(|price| Shelf { price, stock: 0 }),
                funded: Self::FAMILIES,
                rationed: Self::FAMILIES,
                ration: 1,
            }
            .open(
                &Device::headless(64)?,
                |config| config.prices[2] = 20,
                |state| {
                    (FIRST_STORE..)
                        .zip(businesses)
                        .for_each(|(store, business)| {
                            state.set_code(store, business.model);
                            state.set_code(store, business.status);
                        })
                },
            )?;
            provision(&mut simulation, Market::Household, Provisioning::Choice)?;
            simulation.run_stage("survey_sellers")?;
            simulation.world.check()?;
            let records = simulation.download()?;
            let markets = simulation.world.read::<LocalMarket>()?;
            Ok(Self {
                asked: bread_orders(&simulation, &records),
                unserved: (0..simulation.world.table(LocalMarket::NAME).rows)
                    .skip(Good::Bread.index())
                    .step_by(Good::COUNT)
                    .filter(|&bread| markets.rivals(bread) == 0)
                    .map(|bread| markets.unserved(bread))
                    .sum(),
            })
        }
    }

    #[test]
    fn a_shared_search_counts_only_shoppers_with_an_order_on_gpu() -> Result<()> {
        let mut simulation = BreadStores {
            shelves: [10, 11, 12].map(|price| Shelf { price, stock: 0 }),
            funded: 300,
            rationed: 300,
            ration: 1,
        }
        .open(
            &Device::headless(64)?,
            |config| {
                config.prices[2] = 20;
                config.order_groups = Some(bad_econ_domain::GroupTarget::at_least_one(1));
            },
            |_| (),
        )?;
        provision(&mut simulation, Market::Household, Provisioning::Choice)?;
        let markets = simulation.world.read::<LocalMarket>()?;
        let bread = Good::Bread.index();
        assert_eq!(markets.unserved(bread), 600);
        assert_eq!(markets.seekers(bread), 300);
        Ok(())
    }

    #[test]
    fn a_shop_takes_orders_only_once_it_opens_on_gpu() -> Result<()> {
        let Shortage { asked, .. } = Shortage::at([
            Business::store(EnterpriseState::Operating),
            Business::store(EnterpriseState::Forming),
            Business::store(EnterpriseState::Operating),
        ])?;
        assert_eq!(asked[1], 0, "{asked:?}");
        assert_eq!(asked.iter().sum::<u64>(), Shortage::ORDERS, "{asked:?}");
        Ok(())
    }

    #[test]
    fn a_town_records_orders_until_someone_there_makes_the_good_on_gpu() -> Result<()> {
        let open = Business::store(EnterpriseState::Operating);
        let closed = Business::store(EnterpriseState::Closed);
        for (businesses, unserved) in [
            ([closed; 3], Shortage::ORDERS),
            ([open; 3], Shortage::ORDERS),
            (
                [open, Business::bakery(EnterpriseState::Closed), open],
                Shortage::ORDERS,
            ),
            ([open, Business::bakery(EnterpriseState::Forming), open], 0),
            (
                [open, Business::bakery(EnterpriseState::Operating), open],
                0,
            ),
        ] {
            assert_eq!(Shortage::at(businesses)?.unserved, unserved);
        }
        Ok(())
    }

    #[test]
    fn observed_home_flour_orders_survive_retries() -> Result<()> {
        let device = Device::headless(64)?;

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
        for ((seller, stock), quote) in STORES.into_iter().zip([5, 24, 24]).zip([10, 11, 1001]) {
            initial.set(Field::Flour, seller, stock);
            initial.set(flour(RetailAccount::Quote), seller, quote);
        }
        simulation.world.write_state(&initial.values);
        let state = provision(
            &mut simulation,
            Market::Input(Good::Flour),
            Provisioning::Standard,
        )?;
        let mut purchases = [0, 1, 2].map(|buyer| state.get(Field::Flour, buyer));
        purchases.sort();
        let orders = STORES.map(|seller| state.get(flour(RetailAccount::Orders), seller));
        let sales = STORES.map(|seller| state.get(Field::Sales, seller));
        let stock = STORES.map(|seller| state.get(Field::Flour, seller));
        eprintln!(
            "market=Flour orders={orders:?} sales={sales:?} stock={stock:?} purchases={purchases:?}"
        );
        assert_eq!(purchases, [0, 4, 4]);
        assert_eq!(orders, [8, 3, 0]);
        assert_eq!(sales, [5, 3, 0]);
        assert_eq!(stock, [0, 21, 24]);

        Ok(())
    }
}

mod dormant_rail {
    use crate::{Simulation, Trace};
    use anyhow::Result;
    use bad_econ_domain::{Experiment, Field, Phase, Scenario};
    use bad_econ_economy::transport::NetworkActivity;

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
                    simulation.world.write_state(&state.values);
                }
                simulation.phase(phase, Trace::Discard)?;
                assert_eq!(
                    simulation
                        .world
                        .config()
                        .railway
                        .as_ref()
                        .map(|rail| rail.activity),
                    Some(NetworkActivity::Active),
                );
            }
            assert_eq!(
                simulation.economy.network_activity,
                NetworkActivity::Dormant
            );
        }
        Ok(())
    }
}

mod shop_knowledge {
    use super::seller_feedback_canary::{BreadStores, Shelf};
    use super::tests::provision;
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

    fn shop(device: &Device, information: Information) -> Result<State> {
        let mut simulation = fixture(device)?;
        simulation
            .world
            .set_shop_discovery(information.discovery()?);
        provision(&mut simulation, Market::Household, Provisioning::Choice)
    }

    #[test]
    fn households_compare_bread_prices_only_at_shops_they_know_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        for information in [Information::Unaware, Information::Informed] {
            let checkout = shop(&device, information)?;
            let repeated = shop(&device, information)?;
            assert_eq!(checkout.values, repeated.values, "{information:?}");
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
