use super::{Result, model};

#[model]
mod grove {
    #[settings]
    pub struct Weather {
        warmth: u32,
    }

    #[derive(Debug, PartialEq)]
    pub struct Tree {
        pub age: u32,
        pub seeds: u32,
    }

    impl Tree {
        fn grow(&mut self, weather: Weather) {
            self.age += weather.warmth;
        }

        fn sprout(&mut self) {
            if self.age == 2 && self.seeds > 0 {
                self.seeds -= 1;
                self.spawn(Self { age: 0, seeds: 1 });
            }
        }

        fn fall(&self) {
            if self.age > 3 {
                self.despawn();
            }
        }
    }
}

#[test]
fn model_methods_grow_and_remove_entities_and_replay_a_turn_on_gpu() -> Result<()> {
    use grove::{Tree, Weather};
    let mut builder = grove::builder();
    builder
        .parameters(Weather { warmth: 1 })
        .create(129, |row| Tree {
            age: (row % 3) as u32,
            seeds: 1,
        });
    let mut world = builder.open(19)?;
    world.advance()?;
    let snapshot = world.checkpoint()?;
    let trees = world.entities::<Tree>()?;
    assert_eq!(trees.len(), 172);
    assert_eq!(trees[1], Tree { age: 2, seeds: 0 });
    assert_eq!(trees[129], Tree { age: 0, seeds: 1 });
    world.tune(Weather { warmth: 2 });
    world.advance()?;
    let changed = world.entities::<Tree>()?;
    assert_eq!(changed.len(), 129);
    assert!(changed.iter().all(|tree| tree.age <= 3));
    world.restore(&snapshot)?;
    world.advance()?;
    assert_eq!(world.entities::<Tree>()?, changed);
    Ok(())
}

#[model]
mod arena {
    pub struct Scout {
        pub target: u32,
    }

    #[derive(Debug, PartialEq)]
    pub struct Outpost {
        pub weight: u32,
        #[observe(signals)]
        pub signals: u32,
    }

    impl Scout {
        fn report(&self, sites: &mut [Outpost]) {
            let weight = sites[self.target as usize].weight;
            sites[self.target as usize].signals += weight;
        }
    }

    impl Outpost {
        #[every(2)]
        fn amplify(&mut self) {
            self.signals *= 2;
        }
    }
}

#[test]
fn model_contributions_reach_the_right_entity_before_the_next_rule_on_gpu() -> Result<()> {
    use arena::{Outpost, Scout};
    let mut builder = arena::builder();
    builder
        .create(2, |row| Outpost {
            weight: row as u32 + 1,
            signals: 0,
        })
        .create(513, |row| Scout {
            target: (row % 2) as u32,
        });
    let mut world = builder.open(3)?;
    assert_eq!(world.advance()?.metrics["signals"], 1538);
    assert_eq!(world.advance()?.metrics["signals"], 2307);
    let sites = world.entities::<Outpost>()?;
    assert_eq!(sites[0].signals, 3 * 257);
    assert_eq!(sites[1].signals, 3 * 512);
    Ok(())
}

#[model]
mod canal {
    pub struct Source {
        pub flow: u64,
    }

    #[derive(Debug, PartialEq)]
    pub struct Basin {
        pub source: u32,
        #[produced(water)]
        #[observe(inflow)]
        pub inflow: u64,
        #[consumed(water)]
        pub outflow: u64,
        #[conserved(water)]
        pub held: u64,
    }

    impl Basin {
        fn flow(&mut self, sources: &[Source]) {
            let amount = sources[self.source as usize].flow;
            self.held.produce(amount);
            self.held.consume(1);
        }
    }
}

#[test]
fn model_flows_reset_each_turn_and_invalid_reads_rewind_on_gpu() -> Result<()> {
    use canal::{Basin, Source};
    let basin = |source| Basin {
        source,
        held: 1,
        inflow: 0,
        outflow: 0,
    };
    let mut builder = canal::builder();
    builder
        .create(1, |_| Source { flow: 3 })
        .create(3, move |_| basin(0));
    let mut world = builder.open(8)?;
    assert_eq!(world.run(2)?.metrics["inflow"], 9);
    assert_eq!(world.entities::<Basin>()?[0].held, 5);
    let mut builder = canal::builder();
    builder
        .create(1, |_| Source { flow: 3 })
        .create(2, move |row| basin(row as u32));
    let mut world = builder.open(8)?;
    assert!(world.advance().is_err());
    assert_eq!(world.entities::<Basin>()?, [basin(0), basin(1)]);
    Ok(())
}

#[model]
mod deposits {
    #[derive(Debug, PartialEq)]
    pub struct Account {
        #[conserved(credits)]
        pub balance: u64,
    }

    #[derive(Debug, PartialEq)]
    pub struct Client {
        pub account: u32,
        #[conserved(credits)]
        pub cash: u64,
    }

    impl Client {
        fn deposit(&mut self, accounts: &mut [Account]) {
            self.cash
                .transfer(&mut accounts[self.account].balance, self.cash / 2 + 1);
        }
    }
}

#[test]
fn model_transfers_read_once_and_rewind_both_sides_on_overdraft_on_gpu() -> Result<()> {
    use deposits::{Account, Client};
    let mut builder = deposits::builder();
    builder
        .create(1, |_| Account { balance: 1 })
        .create(257, |_| Client {
            account: 0,
            cash: 4,
        });
    let mut world = builder.open(3)?;
    world.run(2)?;
    let accounts = world.entities::<Account>()?;
    let clients = world.entities::<Client>()?;
    assert_eq!(accounts, [Account { balance: 1029 }]);
    assert!(clients.iter().all(|client| client.cash == 0));
    assert!(world.advance().is_err());
    assert_eq!(world.entities::<Account>()?, accounts);
    assert_eq!(world.entities::<Client>()?, clients);
    Ok(())
}

#[model]
mod auctions {
    pub struct Offer {
        pub market: u32,
        pub price: u32,
        pub units: u64,
    }

    #[derive(Default, Debug, PartialEq)]
    pub struct Buyer {
        pub market: u32,
        pub seller: u32,
        pub first: u32,
        pub highest: u32,
        pub stock: u64,
        pub seen: u32,
        pub total: u32,
        pub local: bool,
        pub supplied: bool,
    }

    impl Buyer {
        fn compare(&mut self, offers: &[Offer]) {
            let best = offers
                .iter()
                .filter(|o| o.market == self.market)
                .min_by(|o| o.price);
            let first = offers.iter().find(|o| o.market == self.market);
            let stock = offers
                .iter()
                .filter(|o| o.market == self.market)
                .map(|o| o.units)
                .sum::<u64>();
            let seen = offers.iter().filter(|o| o.market == self.market).count();
            let total = offers
                .iter()
                .filter(|o| o.market == self.market)
                .map(|o| o.price)
                .sum::<u32>();
            let local = offers.iter().any(|o| o.market == self.market);
            let supplied = offers
                .iter()
                .filter(|o| o.market == self.market)
                .all(|o| o.units > 0);
            self.seller = best.index_or(u32::MAX);
            self.first = first.index_or(u32::MAX);
            self.stock = stock;
            self.seen = seen;
            self.total = total;
            self.local = local;
            self.supplied = supplied;
            if local {
                let highest = offers
                    .iter()
                    .filter(|o| o.market == self.market)
                    .max_by(|o| o.price);
                self.highest = highest.key_or(0);
            }
        }
    }

    #[derive(Default, Debug, PartialEq)]
    pub struct Exchange {
        pub first: u32,
        pub units: u64,
        pub vacant: bool,
    }

    impl Exchange {
        fn clear(&mut self, offers: &[Offer]) {
            let cheapest = offers.iter().group_by(|o| o.market, 3).min_by(|o| o.price);
            let totals = offers
                .iter()
                .group_by(|o| o.market, 3)
                .map(|o| o.units)
                .sum::<u64>();
            self.first = cheapest.at(1).index_or(u32::MAX);
            self.vacant = !cheapest.at(2).found();
            self.units = totals.at(1);
        }
    }
}

#[test]
fn model_queries_handle_empty_groups_ties_and_wide_totals_on_gpu() -> Result<()> {
    use auctions::{Buyer, Exchange, Offer};
    let mut builder = auctions::builder();
    builder
        .create(67, |index| Offer {
            market: (index % 2) as u32,
            price: if matches!(index, 31 | 33) { 1 } else { 7 },
            units: 1u64 << 33,
        })
        .create(3, |market| Buyer {
            market: market as u32,
            ..Buyer::default()
        })
        .create(1, |_| Exchange::default());
    let mut world = builder.open(5)?;
    world.advance()?;
    let buyers = world.entities::<Buyer>()?;
    assert_eq!(
        buyers[1],
        Buyer {
            market: 1,
            seller: 31,
            first: 1,
            highest: 7,
            stock: 33 << 33,
            seen: 33,
            total: 219,
            local: true,
            supplied: true
        }
    );
    assert_eq!(
        buyers[2],
        Buyer {
            market: 2,
            seller: u32::MAX,
            first: u32::MAX,
            supplied: true,
            ..Buyer::default()
        }
    );
    assert_eq!(
        world.entities::<Exchange>()?,
        [Exchange {
            first: 31,
            units: 33 << 33,
            vacant: true
        }]
    );
    Ok(())
}

#[test]
fn model_query_faults_rewind_the_entire_turn_on_gpu() -> Result<()> {
    use auctions::{Buyer, Exchange, Offer};
    for (market, units, fault) in [
        (1, u64::MAX, "ArithmeticOverflow"),
        (3, 1, "DanglingReference"),
    ] {
        let mut builder = auctions::builder();
        builder
            .create(2, move |index| Offer {
                market,
                price: 3,
                units: if index == 0 { units } else { 1 },
            })
            .create(1, |_| Buyer::default())
            .create(1, |_| Exchange::default());
        let mut world = builder.open(5)?;
        assert_eq!(
            world.advance().unwrap_err().to_string(),
            format!("day 0 raised {fault}")
        );
        assert_eq!(world.entities::<Buyer>()?, [Buyer::default()]);
        assert_eq!(world.entities::<Exchange>()?, [Exchange::default()]);
    }
    Ok(())
}

#[model]
mod services {
    pub struct Worker {
        pub office: Ref<Office>,
        pub wage: u32,
    }

    #[derive(Debug, Default, PartialEq)]
    pub struct Office {
        pub payroll: u32,
        pub first: u32,
        pub below: u32,
    }

    impl Office {
        fn settle(&mut self, workers: &[Worker]) {
            let payroll = workers
                .iter()
                .filter(|w| w.office.row() == self.index())
                .map(|w| w.wage)
                .sum::<u32>();
            let cheapest = workers
                .iter()
                .filter(|w| self.index() == w.office.row())
                .min_by(|w| w.wage);
            let below = workers
                .iter()
                .filter(|w| w.office.row() == self.index())
                .filter(|w| w.wage < payroll)
                .count();
            self.payroll = payroll;
            self.first = cheapest.index_or(u32::MAX);
            self.below = below;
        }
    }

    impl Worker {
        fn rotate(&mut self) {
            self.office = Ref::<Office>::new((self.office.row() + 1) % 3);
        }
    }
}

#[test]
fn model_relationship_queries_follow_changed_links_and_keep_original_indices_on_gpu() -> Result<()>
{
    use services::{Office, Worker};
    let mut builder = services::builder();
    builder
        .create(3, |_| Office::default())
        .create(67, |row| Worker {
            office: (row % 2) as u32,
            wage: 7,
        });
    let mut world = builder.open(13)?;
    world.advance()?;
    let offices = world.entities::<Office>()?;
    assert_eq!(
        offices[1],
        Office {
            payroll: 231,
            first: 1,
            below: 33
        }
    );
    assert_eq!(
        offices[2],
        Office {
            first: u32::MAX,
            ..Office::default()
        }
    );
    world.advance()?;
    let next = world.entities::<Office>()?;
    assert_eq!(
        next,
        [
            Office {
                first: u32::MAX,
                ..Office::default()
            },
            Office {
                payroll: 238,
                first: 0,
                below: 34
            },
            Office {
                payroll: 231,
                first: 1,
                below: 33
            }
        ]
    );
    Ok(())
}

#[model]
mod freight {
    pub struct Depot {
        pub count: u32,
        pub supply: u64,
        pub value: u64,
    }

    #[derive(Debug, Default, PartialEq)]
    pub struct Shipment {
        pub before: u64,
        pub amount: u64,
        pub reserved: u64,
        pub cost: u64,
    }

    fn weight(row: u32) -> u64 {
        (row % 4) as u64
    }

    fn demand(count: u32) -> u64 {
        (0u32..count).map(|i| weight(i)).sum::<u64>()
    }

    impl Depot {
        fn distribute(&self, shipments: &mut [Shipment]) {
            let total = demand(self.count);
            (0u32..self.count)
                .scan(|i| weight(i))
                .allocate((self.supply, 17u64), total, |i, _| weight(i))
                .allocate(self.value, self.supply, |_, _, units, _| units)
                .for_each(|i, before, units, reserve, cost| {
                    shipments[i].before += before;
                    shipments[i].amount += units;
                    shipments[i].reserved += reserve;
                    shipments[i].cost += cost;
                });
        }
    }
}

#[test]
fn model_scans_and_weighted_allocations_keep_rounding_across_groups_on_gpu() -> Result<()> {
    use freight::{Depot, Shipment};
    let mut builder = freight::builder();
    builder
        .create(1, |_| Depot {
            count: 67,
            supply: 41,
            value: 149,
        })
        .create(68, |_| Shipment::default());
    let mut world = builder.open(9)?;
    world.advance()?;
    let shipments = world.entities::<Shipment>()?;
    let total = (0..67).map(|row| row % 4).sum::<u64>();
    let units = |before| 41u64 * before / total;
    let cost = |before| 149u64 * units(before) / 41;
    let mut before = 0u64;
    for (row, shipment) in shipments.iter().take(67).enumerate() {
        let through = before + (row % 4) as u64;
        assert_eq!(
            *shipment,
            Shipment {
                before,
                amount: units(through) - units(before),
                reserved: 17 * through / total - 17 * before / total,
                cost: cost(through) - cost(before),
            }
        );
        before = through;
    }
    assert_eq!(shipments[67], Shipment::default());
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("reused weight across ordered stages")
            && plan.contains("shared weights for 2 allocations"),
        "{plan}"
    );
    Ok(())
}

#[model]
mod allocations {
    #[value]
    #[aggregate]
    struct Summary {
        #[maximum]
        highest: u32,
        units: u64,
    }

    pub struct Order {
        pub quantity: u32,
    }

    pub struct Price {
        pub amount: u32,
    }

    pub struct Basket {
        pub subtotal: u32,
        pub units: u64,
        pub highest: u32,
        pub code: u32,
        pub fee: u32,
    }

    impl Basket {
        fn price(&mut self, orders: &[Order], prices: &[Price]) {
            let summary = orders.iter().reduce(
                Summary {
                    highest: 0,
                    units: 0,
                },
                |stock, order| {
                    stock.highest = max(stock.highest, order.quantity);
                    stock.units += order.quantity as u64;
                },
            );
            let subtotal = orders
                .iter()
                .zip(prices.iter())
                .filter_map(|(order, price)| {
                    if price.amount > 1 {
                        Some(order.quantity * price.amount)
                    } else {
                        None
                    }
                })
                .sum::<u32>();
            let code = (2u32..5u32).fold(0u32, |acc, row| acc * 10 + row);
            let fee = (5u32..9u32)
                .zip(3u32..5u32)
                .map(|(a, b)| a * b)
                .sum::<u32>();
            self.units = summary.units;
            self.highest = summary.highest;
            self.subtotal = subtotal;
            self.code = code;
            self.fee = fee;
        }
    }
}

#[test]
fn model_zip_stops_at_the_shorter_source_and_folds_in_order_on_gpu() -> Result<()> {
    use allocations::{Basket, Order, Price};
    let mut builder = allocations::builder();
    builder
        .create(3, |i| Order {
            quantity: i as u32 + 1,
        })
        .create(2, |i| Price {
            amount: 1 + i as u32 * 3,
        })
        .create(1, |_| Basket {
            subtotal: 0,
            highest: 0,
            units: 0,
            code: 0,
            fee: 0,
        });
    let mut world = builder.open(19)?;
    world.advance()?;
    let basket = &world.entities::<Basket>()?[0];
    assert_eq!(basket.units, 6);
    assert_eq!(basket.highest, 3);
    assert_eq!(basket.subtotal, 8);
    assert_eq!(basket.code, 234);
    assert_eq!(basket.fee, 39);
    Ok(())
}

mod collections;
mod engine;
mod lazy;
mod stages;
mod timing;
mod transactions;
