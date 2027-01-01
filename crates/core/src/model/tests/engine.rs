use super::{Result, model};
use crate::model::projection;

#[model]
mod stations {
    #[identified]
    #[derive(Default)]
    pub struct Station {
        #[visible]
        pub cost: u32,
        pub fare: u32,
        pub quote: u32,
        pub tax: u32,
        pub revenue: u64,
        pub changes: u32,
        pub age: u32,
    }

    pub struct Ticket {
        pub station: Ref<Station>,
        pub price: u64,
        pub updates: u32,
    }

    impl Ticket {
        #[when_changed(station.cost)]
        fn reprice(&mut self) {
            self.updates += 1;
        }
    }

    #[value]
    struct Price {
        fare: u32,
        expires: u32,
    }

    fn assessment(cost: u32, age: u32) -> Price {
        Price {
            fare: cost * 2,
            expires: age + 2,
        }
    }

    impl Station {
        fn price(&self) -> Price {
            let expires = self.age + 1;
            Price {
                fare: self.cost * 3 + 1,
                expires,
            }
        }

        fn receipts(&self, sales: &[Ticket]) -> u64 {
            sales
                .related(|sale| sale.station)
                .map(|sale| sale.price)
                .sum::<u64>()
        }

        fn set_fare(&mut self) {
            self.fare = self.price().fare;
        }

        fn assess(&mut self) {
            let assessed = assessment(self.cost, self.age);
            self.tax = assessed.fare;
        }

        fn publish(&mut self) {
            self.quote = self.price().fare;
        }

        fn account(&mut self, tickets: &[Ticket]) {
            let paid = self.receipts(tickets);
            self.revenue = paid;
        }

        fn tick(&mut self) {
            let price = self.price();
            if self.fare == price.fare {
                self.age = price.expires;
            }
        }

        #[when_changed(cost)]
        fn watch(&mut self) {
            self.changes += 1;
        }

        #[at(2)]
        fn adjust(&mut self) {
            if self.index() != 2 {
                self.cost += 1;
            }
        }

        fn close(&self) {
            if self.day() == 3 && self.index() == 0 {
                self.despawn();
            }
        }
    }
}

#[test]
fn inferred_queries_and_cached_projections_follow_writes_and_replay_on_gpu() -> Result<()> {
    use stations::{Station, Ticket};
    let mut game = stations::builder();
    game.create(4, |i| Station {
        cost: i as u32,
        ..Station::default()
    })
    .create(130, |i| Ticket {
        station: 1 + (i % 3) as u32,
        price: 1u64 << 35,
        updates: 0,
    });
    let mut world = game.open(9)?;
    let mut fares = projection!(Station, |stable_id, quote| (stable_id, quote));
    world.advance()?;
    let opening = fares.changed(&world)?.unwrap();
    assert_eq!(opening, [(1, 1), (2, 4), (3, 7), (4, 10)]);
    let sales = projection!(Station, |revenue| revenue);
    assert_eq!(sales.range(&world, 1..3)?, [44u64 << 35, 43u64 << 35]);
    assert_eq!(fares.changed_rows(&world)?.changes.len(), 4);
    let frame = fares.frame(&world)?;
    let reused = fares.visible_buffer(&world, "cost")?;
    assert!(bad_econ_compute::gpu::tensor::same_buffer(
        &frame.buffer,
        &reused.buffer
    ));
    assert_eq!(fares.changed_buffer(&world)?.unwrap().capacity, 4);
    assert!(fares.changed_buffer(&world)?.is_none());
    let ages = projection!(Station, |age| age);
    let initial = ages.frame(&world)?;
    assert_eq!(
        world
            .device
            .read_counted(&frame.buffer, frame.stride, 0)?
            .len(),
        3 * frame.stride
    );
    #[cfg(target_os = "macos")]
    assert!(frame.metal()?.resource().size() >= 4);
    let save = world.checkpoint()?;
    world.advance()?;
    assert!(fares.changed(&world)?.is_none());
    assert!(fares.changed_rows(&world)?.changes.is_empty());
    assert_eq!(world.entities::<Station>()?[0].age, 2);
    let next = ages.frame(&world)?;
    assert_eq!(
        world
            .device
            .read_counted(&initial.buffer, initial.stride, 0)?,
        [1, 1, 2, 1, 3, 1]
    );
    assert_eq!(
        world.device.read_counted(&next.buffer, next.stride, 0)?,
        [1, 2, 2, 2, 3, 2]
    );
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("station_set_fare + station_publish derived, skipped 1 times")
            && plan.contains("station_assess derived, skipped 1 times"),
        "{plan}"
    );
    assert!(
        plan.contains("station_account derived, skipped 1 times"),
        "{plan}"
    );
    assert!(
        world
            .entities::<Ticket>()?
            .iter()
            .all(|ticket| ticket.updates == 1)
    );
    let before_close = fares.request(&world, 1..4)?;
    world.advance()?;
    assert!(fares.changed_rows(&world)?.changes.is_empty());
    world.advance()?;
    let tickets = world.entities::<Ticket>()?;
    let mut distribution = std::collections::BTreeMap::new();
    for ticket in &tickets {
        *distribution
            .entry((ticket.station, ticket.updates))
            .or_insert(0) += 1;
    }
    assert!(
        tickets
            .iter()
            .all(|ticket| ticket.updates == if ticket.station == 1 { 1 } else { 2 }),
        "{distribution:?}\n{plan}"
    );
    let patches = fares.changed_buffer(&world)?.unwrap();
    assert_eq!(patches.capacity, 3);
    assert_eq!(
        world
            .device
            .read_counted(&patches.buffer, patches.stride, 0)?
            .len(),
        3 * patches.stride
    );
    let delta = fares.changed_rows(&world)?;
    assert_eq!(delta.rows, 3);
    assert_eq!(
        delta
            .changes
            .iter()
            .map(|change| change.value)
            .collect::<Vec<_>>(),
        [(2, 7), (3, 7), (4, 13)]
    );
    assert_eq!(before_close.wait()?, opening[1..4]);
    assert_eq!(fares.changed(&world)?.unwrap(), [(2, 7), (3, 7), (4, 13)]);
    let changes = projection!(Station, |changes| changes);
    assert_eq!(changes.read(&world)?, [2, 1, 2]);
    assert_eq!(
        fares.by_id(&world, &[2, 1, 4, 2, u64::MAX])?,
        [Some((2, 7)), None, Some((4, 13)), Some((2, 7)), None]
    );
    world.restore(&save)?;
    assert_eq!(fares.changed(&world)?.unwrap(), opening);
    Ok(())
}

#[model]
mod construction {
    pub struct Mill {
        #[conserved(wood)]
        pub wood: u32,
    }
    pub struct Mine {
        #[conserved(ore)]
        pub ore: u32,
    }
    pub struct Workshop {
        pub mill: Ref<Mill>,
        pub mine: Ref<Mine>,
        #[conserved(wood)]
        pub wood: u32,
        #[conserved(ore)]
        pub ore: u32,
    }
    impl Workshop {
        fn stock(&mut self, mills: &mut [Mill], mines: &mut [Mine]) {
            let _filled = self.batch_transaction(|| {
                require(self.wood == 0);
                mills[self.mill.row()].wood.transfer(&mut self.wood, 3u32);
                mines[self.mine.row()].ore.transfer(&mut self.ore, 2u32);
            });
        }
    }
}

#[test]
fn supplier_batches_rotate_contested_secondary_stock_and_reserve_together_on_gpu() -> Result<()> {
    use construction::{Mill, Mine, Workshop};
    let mut game = construction::builder();
    game.create(2, |_| Mill { wood: 12 })
        .create(1, |_| Mine { ore: 12 })
        .create(8, |i| Workshop {
            mill: (i % 2) as u32,
            mine: 0,
            wood: 0,
            ore: 0,
        });
    let mut world = game.open(2)?;
    world.advance()?;
    let inventory = projection!(Workshop, |wood, ore| (wood, ore));
    assert_eq!(inventory.read(&world)?, [(3, 2), (0, 0)].repeat(4));
    world.advance()?;
    assert_eq!(world.entities::<Mine>()?[0].ore, 0);
    assert_eq!(world.entities::<Mill>()?[1].wood, 6);
    assert_eq!(
        inventory
            .read(&world)?
            .into_iter()
            .filter(|&stock| stock == (3, 2))
            .count(),
        6
    );
    Ok(())
}

#[model]
mod matching {
    pub struct Parent {
        pub key: u32,
    }
    pub struct Child {
        pub key: u32,
    }
    #[derive(Default)]
    pub struct Report {
        pub matched: u32,
        pub unmatched: u32,
        pub first: u32,
        pub second: u32,
        pub third: u32,
        pub remaining: u32,
        pub expanded: u32,
        pub nested: u32,
        pub combined: u32,
        pub materialized: u32,
        pub outer: u32,
        pub full: u32,
        pub low: u64,
        pub high: u64,
        pub lag: u64,
        pub mean: u64,
        pub windows: u64,
        pub by_parity: u32,
        pub ends: u32,
    }
    impl Report {
        fn collect(&mut self, parents: &[Parent], children: &[Child]) {
            let present = parents
                .iter()
                .semi_join_by(children.iter(), |p| p.key, |c| c.key)
                .count();
            let absent = parents
                .iter()
                .anti_join_by(children.iter(), |p| p.key, |c| c.key)
                .count();
            let mut pairs = parents
                .iter()
                .join_by(children.iter(), |p| p.key, |c| c.key);
            let first = pairs.next();
            let second = pairs.next();
            let third = pairs.next();
            let left = pairs.count();
            let expanded = parents
                .iter()
                .flat_map(|p| 0u32..p.key)
                .take(6)
                .sum::<u32>();
            let mut triples = parents.iter().flat_map(|p| {
                children
                    .iter()
                    .filter(|c| c.key == p.key)
                    .flat_map(|c| (0u32..p.key).map(|i| i + c.index() + p.index()))
            });
            let _front = triples.next();
            let _next = triples.next();
            let nested = triples.sum::<u32>();
            let combined = (2u32..4u32).chain(7u32..9u32).fold(0u32, |a, v| a * 10 + v);
            let stored = parents
                .iter()
                .flat_map(|p| {
                    children
                        .iter()
                        .filter(|c| c.key == p.key)
                        .map(|c| c.index() + 1)
                })
                .collect::<Vec<u32>>();
            let materialized = stored.iter().fold(0u32, |a, v| a * 10 + v);
            let outer = parents
                .iter()
                .left_join_by(children.iter(), |p| p.key, |c| c.key)
                .fold(0u32, |a, (_, other)| a * 10 + other.index_or(8u32) + 1);
            let combined_rows = parents
                .iter()
                .full_join_by(children.iter(), |p| p.key, |c| c.key)
                .map(|(p, c)| p.index_or(8u32) + c.index_or(8u32))
                .collect::<Vec<u32>>();
            let full = combined_rows.iter().fold(0u32, |a, v| a * 10 + v);
            let low = (1u32..7u32)
                .window_min_by(2, 2, |v| v % 2, |v| v as u64)
                .sum::<u64>();
            let high = (1u32..7u32)
                .window_max_by(2, 2, |v| v % 2, |v| 7u64 - v as u64)
                .sum::<u64>();
            let lag = (1u32..7u32)
                .window_lag_by(2, 2, |v| v % 2, |v| v as u64)
                .sum::<u64>();
            let mean = (1u32..7u32)
                .window_mean_by(2, 2, |v| v % 2, |v| v as u64)
                .sum::<u64>();
            let windows = (1u32..7u32)
                .window_sum_by(2, 2, |v| v % 2, |v| v as u64)
                .sum::<u64>();
            let by_parity = parents
                .iter()
                .join_by(children.iter(), |p| p.key & 1, |c| c.key & 1)
                .count();
            self.full = full;
            self.low = low;
            self.high = high;
            self.lag = lag;
            self.mean = mean;
            self.windows = windows;
            let final_parent = parents.iter().filter(|p| p.key == 2).last();
            let lowest = parents.iter().min_by_key(|p| p.key);
            let highest = parents.iter().max_by_key(|p| p.key);
            let empty = parents.iter().filter(|p| p.key == 0).last();
            self.ends = final_parent.index * 1000
                + lowest.index * 100
                + highest.index * 10
                + empty.index_or(7u32);
            self.by_parity = by_parity;
            self.combined = combined;
            self.materialized = materialized;
            self.outer = outer;
            self.matched = present;
            self.unmatched = absent;
            self.first = first.index;
            self.second = second.index;
            self.third = third.index;
            self.remaining = left;
            self.expanded = expanded;
            self.nested = nested;
        }
    }
}

#[test]
fn lazy_indexed_joins_resume_in_duplicate_keys_and_expand_ranges_on_gpu() -> Result<()> {
    use matching::{Child, Parent, Report};
    let mut game = matching::builder();
    game.create(4, |i| Parent {
        key: [2, 1, 3, 2][i],
    })
    .create(4, |i| Child {
        key: [2, 3, 2, 4][i],
    })
    .create(1, |_| Report::default());
    let mut world = game.open(1)?;
    world.advance()?;
    let report = &world.entities::<Report>()?[0];
    assert_eq!([report.matched, report.unmatched], [3, 1]);
    assert_eq!(
        [report.first, report.second, report.third, report.remaining],
        [0, 0, 2, 2]
    );
    assert_eq!(report.expanded, 4);
    assert_eq!(report.nested, 35);
    assert_eq!(report.combined, 2378);
    assert_eq!(report.windows, 31);
    assert_eq!(report.full, 293361);
    assert_eq!(
        [report.low, report.high, report.lag, report.mean],
        [13, 29, 3, 17]
    );
    assert_eq!(report.by_parity, 8);
    assert_eq!(report.ends, 3127);
    assert_eq!(report.materialized, 13213);
    assert_eq!(report.outer, 139213);
    Ok(())
}

#[model]
mod logistics {
    pub struct Road {
        pub from: u32,
        pub to: u32,
        pub time: u32,
    }
    pub struct Truck {
        #[sight(1.0)]
        pub location: Vec2,
        pub origin: u32,
        pub target: u32,
        pub next: u32,
        pub time: u32,
        pub nearby: u32,
        pub region: u32,
        pub connected: bool,
        pub component: u32,
        pub flow: u64,
    }

    impl Road {
        #[at(2)]
        fn reopen(&mut self) {
            if self.index() == 0 {
                self.time = 0;
            }
        }
        #[at(1)]
        fn close(&mut self) {
            if self.index() == 0 {
                self.time = 100;
            }
        }
    }
    impl Truck {
        fn plan(&mut self, roads: &[Road]) {
            let route = roads.shortest_path(
                4,
                self.origin,
                self.target,
                |e| e.from,
                |e| e.to,
                |e| e.time,
            );
            self.connected = roads.reachable(4, self.origin, self.target, |e| e.from, |e| e.to);
            self.component = roads.component(4, self.origin, |e| e.from, |e| e.to);
            self.flow = roads.max_flow(
                4,
                self.origin,
                self.target,
                |e| e.from,
                |e| e.to,
                |e| e.time,
            );
            let mut region = 0u32;
            for _other in self.in_region(self.location, Vec2::new(1.1f32, 0.1f32)) {
                region += 1;
            }
            self.region = region;
            self.next = route.next;
            self.time = route.distance_or(999u32);
            let other = self.nearest(self.location, 1.1f32);
            self.nearby = other.index_or(99u32);
        }
    }
}

#[test]
fn routes_and_nearest_neighbors_handle_ties_isolation_and_overflow_on_gpu() -> Result<()> {
    use logistics::{Road, Truck};
    let mut game = logistics::builder();
    game.create(4, |i| Road {
        from: [1, 0, 0, 2][i],
        to: [2, 1, 2, 3][i],
        time: [1, 4, 7, u32::MAX][i],
    })
    .create(4, |i| Truck {
        origin: i as u32,
        target: if i == 3 { 0 } else { 2 },
        location: crate::model::Vec2 {
            x: [0., 1., 2., 9.][i],
            y: 0.,
        },
        next: 0,
        time: 0,
        nearby: 0,
        region: 0,
        connected: false,
        component: 0,
        flow: 0,
    });
    let mut world = game.open(1)?;
    use crate::model::{Network, Path};
    use logistics::road;
    let mut paths = Network::<road::from, road::to, road::time>::new(8192)?;
    assert_eq!(
        paths.route(&world, 0, 2)?,
        Some(Path {
            next: 1,
            distance: 5
        })
    );
    assert_eq!(
        paths.routes(&world, 0, &[8191, 2, 0, 2])?,
        [
            None,
            Some(Path {
                next: 1,
                distance: 5
            }),
            Some(Path {
                next: 0,
                distance: 0
            }),
            Some(Path {
                next: 1,
                distance: 5
            }),
        ]
    );
    assert!(paths.routes(&world, 0, &[2, 8192]).is_err());
    assert_eq!(paths.cached_origins(), 1);
    world.advance()?;
    let network = projection!(Truck, |connected, component, flow, region| (
        connected, component, flow, region
    ));
    assert_eq!(
        network.read(&world)?,
        [
            (true, 0, 8, 1),
            (true, 0, 1, 2),
            (true, 0, 0, 1),
            (false, 0, 0, 0)
        ]
    );
    let routes = projection!(Truck, |next, time, nearby| (next, time, nearby));
    assert_eq!(
        routes.read(&world)?,
        [(1, 5, 1), (2, 1, 0), (2, 0, 1), (u32::MAX, 999, 99)]
    );
    world.advance()?;
    assert_eq!(
        paths.route(&world, 0, 2)?,
        Some(Path {
            next: 2,
            distance: 7
        })
    );
    let closed = world.checkpoint()?;
    world.advance()?;
    assert_eq!(
        paths.route(&world, 0, 2)?,
        Some(Path {
            next: 1,
            distance: 4
        })
    );
    world.restore(&closed)?;
    assert_eq!(
        paths.route(&world, 0, 2)?,
        Some(Path {
            next: 2,
            distance: 7
        })
    );
    Ok(())
}

#[model]
mod traffic {
    #[derive(Default, Debug, PartialEq)]
    pub struct Depot {
        #[queue]
        pub freight: [Scheduled<u64>; 3],
        pub delivered: u64,
    }
    impl Depot {
        #[at(0)]
        fn dispatch(&mut self) {
            self.freight.schedule(1u32, 2u64);
            self.freight.schedule(1u32, 3u64);
            self.freight.schedule(2u32, 4u64);
            self.freight.cancel(4u64);
        }
        #[when(freight)]
        fn unload(&mut self) {
            let amount = self.freight.payload();
            self.delivered = self.delivered * 10u64 + amount;
            if amount == 2u64 {
                self.freight.schedule(0u32, 7u64);
            }
        }
    }
}

#[test]
fn queued_payloads_cancel_and_drain_without_reentry_on_gpu() -> Result<()> {
    use traffic::Depot;
    let mut game = traffic::builder();
    game.create(32, |_| Depot::default());
    let mut world = game.open(7)?;
    world.advance()?;
    let save = world.checkpoint()?;
    world.advance()?;
    assert_eq!(world.entities::<Depot>()?[0].delivered, 23);
    world.advance()?;
    let delivered = world.entities::<Depot>()?;
    assert_eq!(delivered[0].delivered, 237);
    world.restore(&save)?;
    world.run(2)?;
    assert_eq!(delivered, world.entities::<Depot>()?);
    Ok(())
}

#[model]
mod results {
    pub struct Race {
        pub tier: i32,
        pub elapsed: u64,
    }

    #[derive(Default)]
    pub struct Display {
        pub by_time: u32,
        pub by_division: u32,
        pub computed: u32,
    }

    impl Display {
        fn rank(&mut self, races: &[Race]) {
            let by_time = races
                .iter()
                .sort_by_key(|race| race.elapsed)
                .fold(0u32, |acc, race| acc * 10 + race.index() + 1);
            let by_division = races
                .iter()
                .sort_by_key(|race| (race.tier, race.elapsed))
                .fold(0u32, |acc, race| acc * 10 + race.index() + 1);
            let computed = races
                .iter()
                .sort_by_key(|race| ((race.elapsed as u32) & 1u32))
                .fold(0u32, |acc, race| acc * 10 + race.index() + 1);
            self.computed = computed;
            self.by_time = by_time;
            self.by_division = by_division;
        }
    }

    impl Race {
        #[at(0)]
        fn correct_time(&mut self) {
            if self.index() == 0 {
                self.elapsed = 0u64;
            }
        }
    }
}

#[test]
fn signed_and_wide_composite_sorts_track_both_keys_on_gpu() -> Result<()> {
    use results::{Display, Race};
    let mut game = results::builder();
    game.create(5, |i| Race {
        tier: [-1, -1, i32::MIN, i32::MAX, -1][i],
        elapsed: [u64::MAX, 1u64 << 32, 0, 1, 1u64 << 32][i],
    })
    .create(1, |_| Display::default());
    let mut world = game.open(29)?;
    let order = projection!(Display, |by_time, by_division| (by_time, by_division));
    world.advance()?;
    assert_eq!(order.read(&world)?, [(34251, 32514)]);
    assert_eq!(world.entities::<Display>()?[0].computed, 23514);
    world.advance()?;
    assert_eq!(order.read(&world)?, [(13425, 31254)]);
    assert_eq!(world.entities::<Display>()?[0].computed, 12354);
    Ok(())
}

#[model]
mod colonies {
    #[identified]
    pub struct Grouping {
        pub size: u32,
    }

    impl Grouping {
        fn divide(&self) {
            if self.size > 1 {
                self.spawn(Self {
                    size: self.size / 2,
                });
                self.spawn(Self {
                    size: self.size - self.size / 2,
                });
                self.despawn();
            }
        }
    }
}

#[test]
fn multiple_lifecycle_events_share_the_opening_rows_and_assign_new_identities_on_gpu() -> Result<()>
{
    use colonies::Grouping;
    let mut game = colonies::builder();
    game.create(3, |i| Grouping { size: [1, 4, 7][i] });
    let mut world = game.open(7)?;
    world.advance()?;
    let sizes = projection!(Grouping, |stable_id, size| (stable_id, size));
    assert_eq!(
        sizes.read(&world)?,
        [(1, 1), (4, 2), (5, 3), (6, 2), (7, 4)]
    );
    world.run(3)?;
    assert_eq!(world.rows::<Grouping>(), 12);
    Ok(())
}

#[model]
mod parcels {
    pub struct Warehouse {
        #[conserved(goods)]
        pub stock: u32,
        #[conserved(cash)]
        pub revenue: u64,
    }

    pub struct Customer {
        pub source: Ref<Warehouse>,
        #[conserved(cash)]
        pub money: u64,
        #[conserved(goods)]
        pub goods: u32,
        pub lots: u32,
    }

    impl Customer {
        fn buy(&mut self, warehouses: &mut [Warehouse]) {
            let lots = self.batch_lots(9u32, || {
                self.money
                    .transfer(&mut warehouses[self.source.row()].revenue, 4u64);
                self.money
                    .transfer(&mut warehouses[self.source.row()].revenue, 1u64);
                warehouses[self.source.row()]
                    .stock
                    .transfer(&mut self.goods, 3u32);
            });
            self.lots = lots;
        }
    }
}

#[test]
fn partial_fills_keep_the_exchange_ratio_and_reserve_repeated_debits_on_gpu() -> Result<()> {
    use parcels::{Customer, Warehouse};
    let mut game = parcels::builder();
    game.create(1, |_| Warehouse {
        stock: 13,
        revenue: 0,
    })
    .create(3, |_| Customer {
        source: 0,
        money: 16,
        goods: 0,
        lots: 0,
    });
    let mut world = game.open(99)?;
    world.advance()?;
    let plan = world.execution_plan()?;
    assert!(
        plan.lines().any(|line| line.contains("Customer::buy")
            && line.contains("transaction")
            && line.contains("warehouses[*].revenue ~ warehouses[*].revenue")),
        "{plan}"
    );
    let orders = projection!(Customer, |money, goods, lots| (money, goods, lots));
    assert_eq!(orders.read(&world)?, [(1, 9, 3), (11, 3, 1), (16, 0, 0)]);
    assert_eq!(world.entities::<Warehouse>()?[0].revenue, 20);
    Ok(())
}

#[model]
mod orders {
    pub struct Depot {
        #[conserved(mass)]
        pub goods: u32,
    }
    pub struct Bank {
        #[conserved(cash)]
        pub funds: u32,
    }
    pub struct Bid {
        pub bank: Ref<Bank>,
        pub depot: Ref<Depot>,
        pub ordinal: u32,
        #[conserved(mass)]
        pub goods: u32,
        #[conserved(cash)]
        pub funds: u32,
    }
    impl Bid {
        fn clear(&mut self, depots: &mut [Depot], banks: &mut [Bank]) {
            let _lots = self.batch_lots_by(3u32, self.ordinal, || {
                reserve(banks[self.bank.row()].funds, 2u32);
                depots[self.depot.row()]
                    .goods
                    .transfer(&mut self.goods, 1u32);
                banks[self.bank.row()].funds.transfer(&mut self.funds, 2u32);
            });
        }
    }
}

#[test]
fn ranked_orders_draw_on_shared_suppliers_without_spending_reserves_on_gpu() -> Result<()> {
    use orders::{Bank, Bid, Depot};
    let mut game = orders::builder();
    game.create(2, |_| Depot { goods: 4 })
        .create(1, |_| Bank { funds: 13 })
        .create(4, |i| Bid {
            bank: 0,
            depot: (i % 2) as u32,
            ordinal: [1, 0, 2, 1][i],
            goods: 0,
            funds: 0,
        });
    let mut world = game.open(17)?;
    world.advance()?;
    assert_eq!(
        projection!(Bid, |goods, funds| (goods, funds)).read(&world)?,
        [(2, 4), (3, 6), (0, 0), (0, 0)]
    );
    assert_eq!(world.entities::<Bank>()?[0].funds, 3);
    let mut market = orders::builder();
    market
        .create(5, |_| Depot { goods: 41 })
        .create(7, |_| Bank { funds: 52 })
        .create(277, |i| Bid {
            bank: (i % 7) as u32,
            depot: (i % 5) as u32,
            ordinal: (i % 13) as u32,
            goods: 0,
            funds: 0,
        });
    let mut trading = market.open(17)?;
    trading.advance()?;
    let bids = trading.entities::<Bid>()?;
    let mut depots = [41u32; 5];
    let mut banks = [25u32; 7];
    let mut ranked = bids.iter().collect::<Vec<_>>();
    ranked.sort_by_key(|bid| bid.ordinal);
    for bid in ranked {
        let available = &mut depots[bid.depot as usize];
        let money = &mut banks[bid.bank as usize];
        let lots = 3.min(*available).min(*money);
        assert_eq!((bid.goods, bid.funds), (lots, lots * 2));
        *available -= lots;
        *money -= lots;
    }
    Ok(())
}

#[model]
mod notifications {
    #[event]
    pub struct Notice {
        pub receiver: Ref<Mailbox>,
        pub amount: u64,
        pub kind: u32,
    }
    pub struct Sender {
        pub receiver: Ref<Mailbox>,
    }
    #[derive(Default)]
    pub struct Mailbox {
        pub received: u64,
        pub count: u32,
    }
    impl Sender {
        fn notify(&self) {
            if self.day() == 0 {
                self.send(
                    2u32,
                    Notice {
                        receiver: self.receiver,
                        amount: 5u64,
                        kind: self.index() % 3,
                    },
                );
                self.send(
                    1u32,
                    Notice {
                        receiver: self.receiver,
                        amount: 1u64,
                        kind: 1u32,
                    },
                );
            }
        }
    }
    impl Notice {
        fn cancel(&mut self) {
            if self.kind == 0 {
                self.cancelled = true;
            }
        }
    }
    impl Mailbox {
        #[on(receiver)]
        fn deliver(&mut self, message: Notice) {
            self.received += message.amount;
        }
        #[on(receiver)]
        fn count(&mut self, _message: Notice) {
            self.count += 1;
        }
    }
}

#[test]
fn growing_structured_events_replay_cancel_and_reach_each_subscriber_on_gpu() -> Result<()> {
    use notifications::{Mailbox, Notice, Sender};
    let mut game = notifications::builder();
    game.create(2, |_| Mailbox::default())
        .create(258, |i| Sender {
            receiver: (i % 2) as u32,
        });
    let mut world = game.open(31)?;
    world.advance()?;
    assert_eq!(world.rows::<Notice>(), 516);
    let save = world.checkpoint()?;
    world.advance()?;
    assert_eq!(world.rows::<Notice>(), 172);
    world.advance()?;
    let totals = projection!(Mailbox, |received, count| (received, count));
    assert_eq!(totals.read(&world)?, [(559, 215); 2]);
    assert_eq!(world.rows::<Notice>(), 0);
    world.restore(&save)?;
    world.run(2)?;
    assert_eq!(totals.read(&world)?, [(559, 215); 2]);
    Ok(())
}

mod formulas {
    use crate::model::prelude::*;

    #[calculation]
    pub fn double(value: u32) -> u32 {
        value * 2
    }

    #[value]
    pub struct Sequence {
        pub step: u32,
    }

    #[calculation]
    impl Sequence {
        pub fn total(&self, last: u32) -> u32 {
            (0u32..last).map(|at| self.step * (at + 1)).sum::<u32>()
        }
    }

    #[calculation]
    pub fn triangular(last: u32) -> u32 {
        (0u32..last).map(|at| at + 1).sum::<u32>()
    }
}

#[model]
mod attendance {
    use super::formulas::{self, triangular as sum_to};
    pub struct Place {
        pub visits: u32,
        pub checksum: u32,
        pub doubled: u32,
        pub paired: u32,
    }
    pub struct Visitor {
        pub place: Ref<Place>,
        pub active: bool,
    }
    impl Visitor {
        fn rotate(&mut self) {
            self.active = !self.active;
        }

        fn leave(&self) {
            let keep = if self.day() == 0 { 512u32 } else { 8u32 };
            if self.index() >= keep {
                self.despawn();
            }
        }
    }
    impl Place {
        fn count_entries(&mut self) {
            let sequence = formulas::Sequence { step: 2u32 };
            let result = sequence.total(self.index());
            self.checksum = result - sum_to(self.index());
        }

        fn calculate(&mut self) {
            self.doubled = formulas::double(self.checksum);
        }

        fn pair(&mut self, visitors: &[Visitor]) {
            let members = visitors.related(|visitor| visitor.place);
            self.paired = members
                .zip(0u32..512u32)
                .map(|(visitor, offset)| visitor.index() + offset)
                .sum::<u32>();
        }

        fn admit(&mut self, visitors: &[Visitor]) {
            let count = visitors
                .related(|visitor| visitor.place)
                .filter(|visitor| visitor.active)
                .count();
            self.visits += count;
        }
    }
}

#[test]
fn queries_choose_lanes_before_dispatch_and_follow_live_sizes_on_gpu() -> Result<()> {
    use attendance::{Place, Visitor};
    let mut game = attendance::builder();
    game.create(8, |_| Place {
        visits: 0,
        checksum: 0,
        doubled: 0,
        paired: 0,
    })
    .create(65536, |i| Visitor {
        place: if i < 480 { 0 } else { 1 },
        active: i % 2 == 0,
    });
    let mut world = game.open(42)?;
    let opening = world.checkpoint()?;
    let automatic = world.execution_plan()?;
    for helper in [
        "formulas::double",
        "formulas::Sequence::total",
        "formulas::triangular",
    ] {
        assert!(
            automatic
                .lines()
                .any(|line| line.contains(helper) && line.contains("SSA values")),
            "{automatic}"
        );
    }
    assert!(
        automatic.contains("place_count_entries Search ->")
            && automatic.contains("place_calculate Single ->")
            && automatic.contains("Search -> Workgroup")
            && automatic.contains("8192 per owner")
            && automatic.contains("workgroup from"),
        "{automatic}"
    );
    let visits = projection!(Place, |visits| visits);
    world.advance()?;
    let first = visits.read(&world)?;
    assert_eq!(first, [240, 32528, 0, 0, 0, 0, 0, 0]);
    let middle = world.execution_plan()?;
    let lanes = crate::system::Lanes::Search;
    let parallel = lanes.under(world.lane_mode(lanes));
    assert!(
        middle.contains(&format!("Search -> {parallel:?}")) && middle.contains("64 per owner"),
        "{middle}"
    );
    crate::world::Profile::of(&mut world, 1)?;
    assert_eq!(
        projection!(Place, |paired| paired).read(&world)?,
        [229920, 16352, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(world.entities::<Place>()?[7].checksum, 28);
    assert_eq!(world.entities::<Place>()?[7].doubled, 56);
    let small = world.execution_plan()?;
    assert!(
        small.contains("Search -> Single") && small.contains("1 per owner"),
        "{small}"
    );
    world.advance()?;
    assert_eq!(visits.read(&world)?, [484, 32544, 0, 0, 0, 0, 0, 0]);
    world.restore(&opening)?;
    assert!(world.execution_plan()?.contains("Search -> Workgroup"));
    crate::world::Profile::of(&mut world, 1)?;
    assert_eq!(visits.read(&world)?, first);
    Ok(())
}

#[model]
mod passes {
    pub struct Hall {
        #[conserved(seats)]
        pub free: u32,
    }
    pub struct Guest {
        pub hall: Ref<Hall>,
        pub priority: i32,
        #[conserved(seats)]
        pub held: u32,
        pub admissions: u32,
    }
    impl Guest {
        fn enter(&mut self, halls: &mut [Hall]) {
            let _ok = self.batch_transaction_by(self.priority, || {
                require(self.held == 0);
                halls[self.hall.row()].free.transfer(&mut self.held, 1u32);
            });
        }
        #[when_changed(held)]
        fn record(&mut self) {
            self.admissions += self.held;
        }
    }
}

#[test]
fn sorted_requests_preserve_independent_queues_and_sparse_downloads_on_gpu() -> Result<()> {
    use passes::{Guest, Hall};
    let mut game = passes::builder();
    game.create(2, |_| Hall { free: 1 })
        .create(2048, |i| Guest {
            hall: (i % 2) as u32,
            priority: if (127..130).contains(&i) {
                -1
            } else {
                i as i32
            },
            held: 0,
            admissions: 0,
        });
    let mut world = game.open(111)?;
    let mut list = projection!(Guest, |admissions| admissions);
    assert_eq!(list.changed_rows(&world)?.changes.len(), 2048);
    world.advance()?;
    let before = world.device.readbacks.bytes();
    let delta = list.changed_rows(&world)?;
    let transferred = world.device.readbacks.bytes() - before;
    assert!(transferred < 128, "{transferred} bytes");
    assert_eq!(
        delta
            .changes
            .into_iter()
            .map(|row| (row.index, row.value))
            .collect::<Vec<_>>(),
        [(127, 1), (128, 1)]
    );
    world.advance()?;
    assert!(list.changed_rows(&world)?.changes.is_empty());
    Ok(())
}

#[model]
mod districts {
    pub struct Region {
        pub rate: u32,
    }
    pub struct City {
        #[cascade]
        pub region: Ref<Region>,
    }
    pub struct Home {
        #[cascade]
        pub city: Ref<City>,
        pub updates: u32,
    }
    pub struct Notice {
        pub code: u32,
    }
    impl Region {
        #[at(1)]
        fn adjust(&mut self) {
            if self.index() == 1 {
                self.rate += 5;
                self.rate += 1;
            }
        }
        fn leave(&self) {
            if self.day() == 2 && self.index() == 0 {
                self.despawn();
            }
        }
    }
    impl Home {
        #[when_changed(city.region.rate)]
        fn refresh(&mut self) {
            self.updates += 1;
        }
        fn draw_notice(&self) {
            if self.day() == 1 {
                if self.random(0) < 0.5f32 {
                    self.spawn(Notice { code: self.index() });
                } else {
                    self.spawn(Notice {
                        code: self.index() + 260,
                    });
                }
            }
        }
        fn announce(&self) {
            let code = self.index() + 1;
            if self.day() == 0 {
                if code < 3 {
                    self.spawn(Notice { code });
                } else if code == 4 {
                    self.spawn(Notice { code: 14 });
                }
                if code == 2 {
                    self.spawn(Notice { code: 22 });
                }
            }
        }
    }
}

#[test]
fn sparse_notifications_and_deletions_follow_a_chain_of_relationships_on_gpu() -> Result<()> {
    use districts::{City, Home, Notice, Region};
    let mut game = districts::builder();
    game.create(2, |_| Region { rate: 1 })
        .create(4, |i| City {
            region: (i % 2) as u32,
        })
        .create(260, |i| Home {
            city: (i % 4) as u32,
            updates: 0,
        })
        .create(0, |_| Notice { code: 0 });
    let mut world = game.open(13)?;
    world.advance()?;
    let codes = projection!(Notice, |code| code);
    assert_eq!(codes.read(&world)?, [1, 2, 14, 22]);
    let save = world.checkpoint()?;
    let counts = projection!(Home, |updates| updates);
    world.advance()?;
    assert_eq!(counts.read(&world)?, [1, 2].repeat(130));
    let sent = codes.read(&world)?;
    let mut senders = sent[4..].iter().map(|code| code % 260).collect::<Vec<_>>();
    senders.sort_unstable();
    assert_eq!(senders, (0..260).collect::<Vec<_>>());
    world.run(2)?;
    assert_eq!(world.rows::<City>(), 2);
    assert_eq!(counts.read(&world)?, [2; 130]);
    world.restore(&save)?;
    world.run(3)?;
    assert_eq!(codes.read(&world)?, sent);
    assert_eq!(counts.read(&world)?, [2; 130]);
    Ok(())
}

#[model]
mod aisles {
    pub struct Lot {
        pub aisle: Ref<Aisle>,
        pub item: u32,
    }
    #[derive(Default)]
    pub struct Aisle {
        pub sum: u64,
        pub scaled: u64,
        pub remaining: u64,
        pub listed: u32,
        pub refreshes: u32,
    }
    impl Lot {
        #[at(2)]
        fn adjust(&mut self) {
            if self.index() % 2 == 1 {
                self.item += 1;
            }
        }
        fn restock(&self) {
            if self.day() == 0 {
                self.spawn(Self {
                    aisle: self.aisle,
                    item: self.item,
                });
            }
        }
    }

    impl Aisle {
        #[when_changed(sum(Lot.aisle.item))]
        fn refresh(&mut self) {
            self.refreshes += 1;
        }
        fn display(&mut self, lots: &[Lot]) {
            let subset = lots
                .related(|lot| lot.aisle)
                .filter(|lot| lot.item < 300)
                .map(|lot| lot.item as u64)
                .collect::<Vec<u64>>();
            let all = lots
                .iter()
                .filter(|lot| lot.item >= 300)
                .map(|lot| lot.item)
                .collect::<Vec<u32>>();
            let raw = subset.iter().sum::<u64>();
            let scaled = subset.iter().map(|value| value * 2u64).sum::<u64>();
            let listed = all.iter().count();
            let rest = lots
                .related(|lot| lot.aisle)
                .filter(|lot| lot.item >= 300)
                .map(|lot| lot.item as u64)
                .collect::<Vec<u64>>();
            let high = rest.iter().sum::<u64>();
            let count = rest.iter().count();
            let tail = lots
                .related(|lot| lot.aisle)
                .map(|lot| lot.item)
                .collect::<Vec<u32>>();
            let matched = tail.iter().filter(|item| item >= 300u32).count();
            self.remaining = high + (count - matched) as u64;
            self.sum = raw;
            self.scaled = scaled;
            self.listed = listed;
        }
    }
}

#[test]
fn dynamic_collections_resize_with_linked_populations_and_restore_on_gpu() -> Result<()> {
    use aisles::{Aisle, Lot};
    let mut game = aisles::builder();
    game.create(3, |_| Aisle::default()).create(512, |i| Lot {
        aisle: (i % 2) as u32,
        item: i as u32,
    });
    let mut world = game.open(111)?;
    let remaining = projection!(Aisle, |remaining| remaining);
    let values = projection!(Aisle, |sum, scaled, listed| (sum, scaled, listed));
    let opening = world.checkpoint()?;
    world.advance()?;
    assert_eq!(remaining.read(&world)?, [42930, 43036, 0]);
    assert_eq!(
        values.read(&world)?,
        [(22350, 44700, 212), (22500, 45000, 212), (0, 0, 212)]
    );
    world.advance()?;
    assert_eq!(
        values.read(&world)?,
        [(44700, 89400, 424), (45000, 90000, 424), (0, 0, 424)]
    );
    world.advance()?;
    let plan = world.execution_plan()?;
    assert!(
        plan.lines().any(|line| line.contains("Aisle::display")
            && line.contains("Vector<u64")
            && line.contains("reused vector slot 0 for rest")
            && line.contains("streamed tail into count")
            && line.contains("Grouped owned")
            && line.contains("lots[*].item")),
        "{plan}"
    );
    let counts = projection!(Aisle, |refreshes| refreshes);
    assert_eq!(counts.read(&world)?, [2, 3, 1]);
    world.restore(&opening)?;
    world.advance()?;
    assert_eq!(counts.read(&world)?, [1, 1, 1]);
    assert_eq!(values.read(&world)?[0], (22350, 44700, 212));
    Ok(())
}

struct CapacityExceeded;
impl crate::fault::Fault for CapacityExceeded {}

#[model]
mod queues {
    use super::CapacityExceeded;
    use crate::fault::reject;

    pub struct Entry {
        pub gate: Ref<Gate>,
        pub cost: u32,
        pub active: bool,
    }

    #[derive(Default)]
    pub struct Gate {
        pub price: u32,
        pub visits: u32,
    }

    impl Entry {
        #[at(1)]
        fn activate(&mut self) {
            if self.index() % 4 == 0 {
                self.active = true;
                self.cost += 1;
            }
        }

        #[at(2)]
        fn cancel(&mut self) {
            if self.index() == 4 {
                self.active = false;
            }
        }
    }

    impl Gate {
        #[at(1)]
        fn increase(&mut self) {
            if self.index() < 2 {
                self.price += 1;
            }
        }

        #[when_changed(price, sum(Entry.gate.cost, active))]
        fn record(&mut self) {
            self.visits += 1;
            if self.visits > 2 {
                reject::<CapacityExceeded>();
            }
        }
    }
}

#[test]
fn overlapping_local_and_filtered_changes_report_the_failing_row_and_restore_on_gpu() -> Result<()>
{
    use queues::{Entry, Gate};
    let mut game = queues::builder();
    game.create(4, |_| Gate::default()).create(512, |i| Entry {
        gate: (i % 4) as u32,
        cost: 2,
        active: false,
    });
    let mut world = game.open(90)?;
    let visits = projection!(Gate, |visits| visits);
    world.run(2)?;
    assert_eq!(visits.read(&world)?, [2, 2, 1, 1]);
    let fault = world.inspect_turn()?;
    let witness = fault.culprit().expect("a typed fault").to_string();
    assert!(
        witness.contains("CapacityExceeded") && witness.contains("gate_record"),
        "{witness}"
    );
    assert_eq!(visits.read(&world)?, [2, 2, 1, 1]);
    Ok(())
}

#[model]
mod factories {
    pub struct Factory {
        pub stock: u32,
    }
    pub struct Part {
        pub serial: u32,
    }
    impl Factory {
        fn ship(&mut self) {
            if self.stock >= 3 {
                for offset in 0u32..3u32 {
                    self.spawn(Part {
                        serial: self.stock - offset,
                    });
                }
                self.stock -= 3;
            }
        }
    }
}

#[test]
fn a_bounded_spawn_loop_consumes_its_input_once_after_issuing_parts_on_gpu() -> Result<()> {
    use factories::{Factory, Part};
    let mut game = factories::builder();
    game.create(2, |i| Factory { stock: [6, 1][i] })
        .create(0, |_| Part { serial: 0 });
    let mut world = game.open(3)?;
    world.run(3)?;
    assert_eq!(
        projection!(Part, |serial| serial).read(&world)?,
        [6, 5, 4, 3, 2, 1]
    );
    assert_eq!(projection!(Factory, |stock| stock).read(&world)?, [0, 1]);
    Ok(())
}

#[model]
mod tariffs {
    pub struct Provider {
        pub rate: u32,
    }

    pub struct Home {
        pub provider: Ref<Provider>,
        pub charge: u32,
        pub bill: u64,
        pub active: bool,
        pub town: Ref<Town>,
    }

    #[derive(Default)]
    pub struct Town {
        pub revenue: u64,
        pub reserve: u64,
        pub customers: u32,
    }

    impl Provider {
        fn change(&mut self) {
            if self.day() == 1 && self.index() == 2 {
                self.rate += 4;
            }
        }
    }

    impl Home {
        fn subscribe(&mut self) {
            if self.day() == 2 && self.index() == 8 {
                self.provider = Ref::<Provider>::new(2);
            }
        }

        fn price(&mut self, providers: &[Provider]) {
            self.charge = if self.active {
                providers[self.provider.row()].rate * 3
            } else {
                0u32
            };
        }

        fn invoice(&mut self) {
            self.bill = self.charge as u64 + 1u64;
        }

        fn cancel(&mut self) {
            if self.day() == 1 && self.index() == 514 {
                self.town = Ref::<Town>::new(3);
            }
            if self.day() == 2 && self.index() == 2 {
                self.active = false;
            }
            if self.day() == 3 && self.index() == 2 {
                self.town = Ref::<Town>::new(1);
            }
            if self.day() == 4 && self.index() == 2 {
                self.active = true;
            }
        }
    }

    impl Town {
        fn subscribers(&mut self, homes: &[Home]) {
            self.customers = homes
                .related(|home| home.town)
                .filter(|home| home.active)
                .count();
        }

        fn subtotal(&self, homes: &[Home]) -> u64 {
            homes
                .iter()
                .filter(|home| home.active && self.index() == home.town.row())
                .map(|home| home.bill)
                .sum::<u64>()
        }

        fn total(&mut self, homes: &[Home]) {
            self.revenue = self.subtotal(homes) * 2u64;
        }

        fn reserve(&mut self, residents: &[Home]) {
            self.reserve = self.subtotal(residents) / 2u64;
        }
    }
}

#[test]
fn inferred_changes_cross_links_and_group_totals_after_restore_on_gpu() -> Result<()> {
    use tariffs::{Home, Provider, Town};
    let mut game = tariffs::builder();
    game.create(512, |_| Provider { rate: 1 })
        .create(1024, |i| Home {
            provider: (i % 512) as u32,
            charge: 0,
            bill: 0,
            active: true,
            town: (i / 256) as u32,
        })
        .create(4, |_| Town::default());
    let mut world = game.open(12)?;
    let revenue = projection!(Town, |revenue| revenue);
    world.advance()?;
    assert_eq!(revenue.read(&world)?, [2048; 4]);
    let plan = world.execution_plan()?;
    for relation in [
        "town_compute_shared_0",
        "update totals by difference",
        "update counts by difference",
        "linked Provider::rate",
        "local Home::provider",
        "local Home::charge",
        "group Home::active",
        "group Home::bill",
    ] {
        assert!(plan.contains(relation), "{plan}");
    }
    let opening = world.checkpoint()?;
    world.advance()?;
    let mut expected = [2072u64, 2048, 2040, 2080];
    assert_eq!(revenue.read(&world)?, expected);
    let customers = projection!(Town, |customers| customers);
    assert_eq!(customers.read(&world)?, [256, 256, 255, 257]);
    world.run(2)?;
    expected[0] = 2064;
    assert_eq!(customers.read(&world)?, [255, 256, 255, 257]);
    assert_eq!(revenue.read(&world)?, expected);
    let reserve = projection!(Town, |reserve| reserve);
    assert_eq!(
        reserve.read(&world)?,
        expected.iter().map(|value| value / 4).collect::<Vec<_>>()
    );
    world.restore(&opening)?;
    world.run(3)?;
    assert_eq!(customers.read(&world)?, [255, 256, 255, 257]);
    assert_eq!(revenue.read(&world)?, expected);
    world.run(2)?;
    expected[1] += 32;
    assert_eq!(customers.read(&world)?, [255, 257, 255, 257]);
    assert_eq!(revenue.read(&world)?, expected);
    Ok(())
}

#[model]
mod balances {
    pub struct Deposit {
        pub owner: Ref<Bank>,
        pub amount: u64,
        pub cleared: bool,
    }

    #[derive(Default)]
    pub struct Bank {
        pub total: u64,
        pub available: u64,
    }

    impl Deposit {
        fn settle(&mut self) {
            if self.day() == 1 && self.index() < 128 {
                self.amount += 1u64;
                self.cleared = true;
            }
            if self.day() == 2 && self.index() == 255 {
                self.amount += 1u64;
            }
        }
    }

    impl Bank {
        fn funds(&self, deposits: &[Deposit]) -> u64 {
            deposits
                .related(|row| row.owner)
                .filter(|row| row.cleared)
                .map(|row| row.amount)
                .sum::<u64>()
        }

        fn total(&mut self, deposits: &[Deposit]) {
            self.total = self.funds(deposits);
        }

        fn available(&mut self, holdings: &[Deposit]) {
            self.available = self.funds(holdings) / 2u64;
        }
    }
}

#[test]
fn simultaneous_edits_to_group_contributions_detect_overflow_and_rollback_on_gpu() -> Result<()> {
    use balances::{Bank, Deposit};
    let mut game = balances::builder();
    game.create(1, |_| Bank::default())
        .create(256, |row| Deposit {
            owner: 0,
            amount: match row {
                255 => u64::MAX - 128,
                _ => 0,
            },
            cleared: row >= 128,
        });
    let mut world = game.open(11)?;
    let totals = projection!(Bank, |total, available| (total, available));
    world.run(2)?;
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("update totals by difference") && plan.contains("local Bank::total"),
        "{plan}"
    );
    assert_eq!(totals.read(&world)?, [(u64::MAX, u64::MAX / 2)]);
    assert_eq!(
        world.advance().unwrap_err().to_string(),
        "day 2 raised ArithmeticOverflow"
    );
    assert_eq!(totals.read(&world)?, [(u64::MAX, u64::MAX / 2)]);
    Ok(())
}

#[model]
mod workshops {
    #[settings]
    pub struct Tariff {
        rate: u32,
    }

    #[derive(Default)]
    pub struct Workshop {
        pub cold: u64,
        pub capacity: u32,
        pub level: u32,
        pub quote: u64,
        pub tax: u64,
        pub orders: u32,
        pub served: u32,
    }

    pub struct Order {
        pub paid: bool,
    }

    impl Workshop {
        fn estimate(&mut self) {
            self.quote = ((self.capacity & 255u32) as u64) * 3u64;
        }

        fn publish(&mut self, tariff: Tariff) {
            self.tax = self.quote + tariff.rate as u64;
        }

        fn progress(&mut self) {
            if self.index() % 5 != 0 {
                self.level += 1;
            }
        }

        fn serve(&mut self) {
            if self.level >= 2 && self.capacity > 0 && self.level <= self.capacity {
                self.served += 1;
            }
        }

        fn order(&mut self, orders: &[Order]) {
            let paid = orders.iter().filter(|o| o.paid).count();
            self.orders += paid;
        }
    }
}

#[test]
fn requested_quotes_and_reused_predicates_preserve_daily_actions_on_gpu() -> Result<()> {
    use crate::table::{ColumnMarker, Width};
    use workshops::{Order, Tariff, Workshop, workshop};
    let mut builder = workshops::builder();
    builder
        .parameters(Tariff { rate: 2 })
        .create(257, |row| Workshop {
            capacity: row as u32,
            cold: 1u64 << 40,
            ..Workshop::default()
        })
        .create(64, |row| Order { paid: row % 2 == 0 });
    let mut world = builder.open(15)?;
    let layout = &world.table(workshop::quote::ID.table).layout;
    assert_eq!(layout.span(workshop::quote::ID).width, Width::Narrow);
    assert_eq!(layout.span(workshop::cold::ID).width, Width::Whole);
    assert!(layout.span(workshop::capacity::ID).start < layout.span(workshop::cold::ID).start);
    let quote = projection!(Workshop, |tax| tax);
    let actions = projection!(Workshop, |level, served, orders| (level, served, orders));
    assert_eq!(
        quote.evaluate(&mut world)?,
        (0..257).map(|i| (i & 255) * 3 + 2).collect::<Vec<u64>>()
    );
    world.tune(Tariff { rate: 5 });
    assert_eq!(quote.evaluate(&mut world)?[255], 770);
    assert_eq!(actions.read(&world)?, vec![(0, 0, 0); 257]);
    world.advance()?;
    let saved = world.checkpoint()?;
    world.run(3)?;
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("workshop_compute_shared_1 derived, skipped 3 times"),
        "{plan}"
    );
    let result = actions.read(&world)?;
    for (row, actual) in result.iter().enumerate() {
        let level = if row % 5 == 0 { 0u32 } else { 4 };
        assert_eq!(
            *actual,
            (level, level.min(row as u32).saturating_sub(1), 128)
        );
    }
    world.restore(&saved)?;
    world.run(3)?;
    assert_eq!(actions.read(&world)?, result);
    assert!(
        world
            .entities::<Workshop>()?
            .iter()
            .all(|r| r.cold == 1u64 << 40)
    );
    Ok(())
}

#[model]
mod gauges {
    #[derive(Default)]
    pub struct Gauge {
        pub reading: u32,
        pub offset: u32,
        pub scale: u32,
        pub bias: u32,
        pub unit: u32,
        pub limited: bool,
        pub packed: u64,
        pub full: u64,
        pub guarded: u64,
        pub adjusted: u64,
        pub position: u64,
        pub total: u32,
        pub quotient: u32,
        pub residue: u32,
    }

    fn low_bits(input: u32) -> u64 {
        let bits = input & 65535u32;
        bits as u64
    }

    fn extended(value: u64) -> u64 {
        value * 17u64
    }

    fn quotient(value: u32, divisor: u32) -> u32 {
        value / divisor
    }

    impl Gauge {
        fn divided(&self, divisor: u32) -> u32 {
            self::quotient(self.reading, divisor)
        }

        fn low(&self) -> u64 {
            low_bits(self.reading)
        }

        fn bound(&self, value: u64) -> u64 {
            if value < 65536u64 {
                let scaled = value * 65537u64;
                scaled
            } else {
                self.low()
            }
        }

        fn adjust(&mut self) {
            let row = self.index();
            if row % 13 == 0 || row % 32 == 31 || row % 32 == 0 {
                self.offset += 1;
                self.offset += 1;
            }
        }

        fn combine(&mut self) {
            let unneeded = self.reading & 255u32;
            let unused = unneeded * 3;
            self.total = self.offset + self.scale + self.bias + self.unit + (self.reading & 255u32);
        }

        fn extend(&mut self) {
            self.adjusted = extended((self.unit & 255u32) as u64);
        }

        fn encode(&mut self) {
            let sample = if self.limited {
                self.low()
            } else {
                (self.reading % 1009u32) as u64
            };
            self.packed = sample * 65537u64;
            self.guarded = self.bound(65535u64 + self.unit as u64);
            self.full = if self.limited {
                let sample = self.reading as u64;
                sample * 65537u64
            } else {
                sample * 65537u64
            };
        }

        fn locate(&mut self) {
            for rank in 0u32..3u32 {
                self.position = (rank as u64) * 2147483647u64;
            }
        }

        fn divide(&mut self) {
            let divisor = self.unit | 1u32;
            self.quotient = self.divided(divisor);
            self.residue = self.reading % divisor;
        }
    }
}

#[test]
fn inferred_widths_and_sparse_inputs_preserve_boundary_values_on_gpu() -> Result<()> {
    use crate::table::{ColumnMarker, Width};
    use gauges::{Gauge, gauge};
    let mut game = gauges::builder();
    game.create(513, |i| Gauge {
        reading: u32::MAX - i as u32,
        offset: 2,
        scale: 3,
        bias: 4,
        unit: i as u32,
        limited: i % 2 == 0,
        ..Gauge::default()
    });
    let mut world = game.open(8)?;
    let layout = &world.table(gauge::packed::ID.table).layout;
    assert_eq!(layout.span(gauge::adjusted::ID).width, Width::Narrow);
    assert_eq!(layout.span(gauge::packed::ID).width, Width::Narrow);
    assert_eq!(layout.span(gauge::full::ID).width, Width::Whole);
    assert_eq!(layout.span(gauge::guarded::ID).width, Width::Narrow);
    assert_eq!(layout.span(gauge::position::ID).width, Width::Narrow);
    world.run(3)?;
    let plan = world.execution_plan()?;
    assert!(
        plan.lines().any(|line| line.contains("Gauge::extend")
            && line.contains("resolved")
            && !line.contains("opaque")),
        "{plan}"
    );
    assert!(
        plan.lines().any(|line| line.contains("Gauge::divide ")
            && line.contains("resolved")
            && line.contains("fault")),
        "{plan}"
    );
    for name in ["offset", "scale", "bias", "unit", "reading"] {
        assert!(plan.contains(&format!("local Gauge::{name}")), "{plan}");
    }
    for (i, row) in world.entities::<Gauge>()?.iter().enumerate() {
        let value = u32::MAX - i as u32;
        let sample = if i % 2 == 0 {
            value & 65535
        } else {
            value % 1009
        };
        assert_eq!(row.adjusted, (i as u64 & 255) * 17);
        assert_eq!(row.packed, u64::from(sample) * 65537);
        let full = match row.limited {
            true => value,
            false => sample,
        };
        assert_eq!(row.full, u64::from(full) * 65537);
        let guarded = match i {
            0 => u32::MAX,
            _ => value & 65535,
        };
        assert_eq!(row.guarded, u64::from(guarded));
        assert_eq!(row.position, u64::from(u32::MAX - 1));
        assert_eq!(
            row.total,
            9 + i as u32
                + (value & 255)
                + 6 * u32::from(i % 13 == 0 || i % 32 == 31 || i % 32 == 0)
        );
        assert_eq!(row.quotient, value / (i as u32 | 1));
        assert_eq!(row.residue, value % (i as u32 | 1));
    }
    Ok(())
}

#[model]
mod batches {
    #[derive(Default)]
    pub struct Ledger {
        pub sales: u64,
        pub purchases: u64,
        pub wages: u64,
        pub rent: u64,
        pub tax: u64,
        pub fees: u64,
        pub net_sales: u64,
        pub net_cost: u64,
        pub overhead: u64,
        pub labor: u64,
        pub gross: u64,
        pub charges: u64,
    }
    impl Ledger {
        fn close(&mut self) {
            let fees = self.fees;
            self.net_cost = self.purchases + fees;
            self.overhead = self.rent + fees;
            let tax = self.tax;
            self.net_sales = self.sales - tax;
            self.labor = self.wages + tax;
            self.gross = self.sales + self.rent;
            self.charges = self.tax + self.fees;
        }
    }
    #[derive(Default)]
    pub struct Batch {
        pub size: u32,
        pub first: u32,
        pub last: u32,
        pub total: u32,
        pub limit: u32,
        pub selected: u32,
        pub check: u32,
        pub small: u32,
        pub doubled: u64,
        pub valid: bool,
        pub packed: u32,
        pub combined: u32,
        pub copied: u32,
        pub reused: u32,
    }
    fn adjust(i: u32) -> u32 {
        i * i + 1u32
    }
    impl Batch {
        fn repeated(&mut self) {
            let n = self.size;
            let subtotal = (0u32..n).map(|i| adjust(i)).sum::<u32>();
            let half = subtotal & 7u32;
            let other = (0u32..half).count();
            let repeated = (0u32..n).map(|row| adjust(row)).sum::<u32>();
            let n = half + 1u32;
            let changed = (0u32..n).map(|i| adjust(i)).sum::<u32>();
            self.reused = subtotal + repeated + other + changed;
        }

        fn copies(&mut self) {
            let at = (self.size % 8u32) as usize;
            let mut original = [0u32; 8usize];
            original[at] = self.size + 1u32;
            let mut changed = original;
            changed[at] = self.size + 2u32;
            let mut value = changed[at];
            if self.size % 3u32 == 0u32 {
                value += original[at] * 100u32;
            }
            let mut fresh = [0u32; 8usize];
            fresh[((self.size + 1u32) % 8u32) as usize] = 999u32;
            self.copied = value + fresh[at];
        }

        fn adjusted(&mut self) {
            let squares = (0u32..64u32)
                .map(|i| adjust(i))
                .filter(|v| v <= 10u32)
                .sum::<u32>();
            let larger = (0u32..64u32)
                .map(|i| adjust(i))
                .filter(|v| v > 10u32)
                .count();
            self.combined = squares + larger;
        }
        fn small_ranges(&mut self) {
            let offset = self.size;
            let empty = (5u32..5u32).count();
            let single = (3u32..4u32).map(|i| i + offset).sum::<u32>();
            let few = (5u32..9u32).filter(|i| i < 8u32).sum::<u32>();
            self.small = single + few + empty;
        }

        fn measure(&mut self) {
            let first = (0u32..128u32).filter(|i| i < 32u32).count();
            let offset = first + 1u32;
            let last = (0u32..128u32).filter(|i| i >= 96u32).count();
            let values = (0u32..8u32).map(|i| i * 2u32).collect::<[u32; 8]>();
            let total = values.iter().sum::<u32>();
            let even = (0u32..8u32).filter(|i| i >= 3u32).collect::<[u32; 8]>();
            let doubled = even
                .iter()
                .filter(|i| i < 6u32)
                .map(|i| (i * 2u32) as u64)
                .sum::<u64>();
            let checks = (0u32..8u32).map(|i| i * 2u32).collect::<[u32; 8]>();
            let valid = checks.iter().all(|i| i < 16u32);
            let selected_rows = (0u32..8u32).filter(|i| i >= 5u32).collect::<[u32; 8]>();
            let packed = selected_rows.iter().map(|i| i.index()).sum::<u32>();
            let limit = last + offset;
            let selected = (0u32..128u32).filter(|i| i < limit).count();
            self.first = first;
            self.last = last;
            self.total = total;
            self.limit = limit;
            self.selected = selected;
            self.doubled = doubled;
            self.valid = valid;
            self.packed = packed;
        }

        fn compute(&mut self) {
            let n = self.size;
            let mut value = 0u32;
            for i in 0u32..n {
                if i % 2 == 0 {
                    value += i + (n * 7u32 + 1u32);
                } else {
                    value += i * (n * 7u32 + 1u32);
                }
            }
            self.check = value;
        }
    }
}

#[test]
fn independent_traversals_share_work_and_keep_consumers_after_their_inputs_on_gpu() -> Result<()> {
    use batches::{Batch, Ledger};
    let mut game = batches::builder();
    game.create(65, |i| Batch {
        size: i as u32,
        ..Default::default()
    });
    let unit = 1u64 << 36;
    game.create(3, move |i| Ledger {
        sales: unit + i as u64,
        purchases: unit,
        wages: 2 * unit,
        rent: 7,
        tax: 3,
        fees: 1,
        ..Default::default()
    });
    let mut world = game.open(89)?;
    world.advance()?;
    for (index, row) in world.entities::<Ledger>()?.iter().enumerate() {
        assert_eq!(
            [
                row.net_sales,
                row.net_cost,
                row.overhead,
                row.labor,
                row.gross,
                row.charges
            ],
            [
                unit + index as u64 - 3,
                unit + 1,
                8,
                2 * unit + 3,
                unit + index as u64 + 7,
                4
            ]
        );
    }
    for batch in world.entities::<Batch>()? {
        let n = batch.size;
        let expected = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    i + n * 7 + 1
                } else {
                    i * (n * 7 + 1)
                }
            })
            .sum::<u32>();
        assert_eq!(batch.check, expected);
        assert_eq!(batch.small, n + 21);
        assert_eq!(batch.doubled, 24);
        assert!(batch.valid);
        assert_eq!(batch.packed, 3);
        assert_eq!(batch.combined, 78);
        let total = |end| (0..end).map(|i| i * i + 1).sum::<u32>();
        let half = total(n) & 7;
        assert_eq!(batch.reused, 2 * total(n) + half + total(half + 1));
        let retained = if n.is_multiple_of(3) {
            (n + 1) * 100
        } else {
            0
        };
        assert_eq!(batch.copied, n + 2 + retained);
        assert_eq!(
            [
                batch.first,
                batch.last,
                batch.total,
                batch.limit,
                batch.selected
            ],
            [32, 32, 56, 65, 65]
        );
    }
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("ledger_close_part_1")
            && plan.contains("one traversal for first, last")
            && plan.contains("streamed values into sum")
            && plan.contains("streamed even into sum")
            && plan.contains("streamed checks into all")
            && plan.contains("shared adjust across 2 reductions")
            && plan.contains("reused traversal subtotal for repeated")
            && !plan.contains("reused traversal subtotal for changed")
            && !plan.contains("streamed selected_rows")
            && plan.contains("direct lookup for empty")
            && plan.contains("expanded 1 entries for single")
            && plan.contains("expanded 4 entries for few"),
        "{plan}"
    );
    Ok(())
}

#[model]
mod sensors {
    #[derive(Default)]
    pub struct Sensor {
        pub active: bool,
        pub input: u32,
        pub low: u32,
        pub high: u32,
        pub result: u32,
    }

    fn score(input: u32) -> u32 {
        let shifted = (input + 1) * 2 + 3;
        let scale = (input + 2) * 3 + 1;
        shifted * scale + shifted + scale
    }

    fn predict(input: u32) -> u32 {
        let first = score(input) + score(input + 1);
        let second = score(input + 2) + score(input + 3);
        first + second + score(input + 4)
    }

    impl Sensor {
        fn sample(&mut self) {
            self.input = if self.active {
                self.input + 1
            } else {
                self.input
            };
        }

        fn lower(&mut self) {
            self.low = score(self.input) + 1;
        }

        fn upper(&mut self) {
            self.high = score(self.input) + 2;
        }

        fn choose(&mut self) {
            if self.active {
                self.result = predict(self.input);
            } else {
                self.result = self.low;
            }
        }
    }
}

#[test]
fn split_branches_and_cached_helper_arguments_follow_partial_edits_on_gpu() -> Result<()> {
    use sensors::Sensor;
    let mut game = sensors::builder();
    game.create(259, |row| Sensor {
        active: row % 17 == 0,
        input: row as u32,
        ..Sensor::default()
    });
    let mut world = game.open(7)?;
    world.run(3)?;
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("sensor_choose_otherwise") && plan.contains("sensor_compute_shared_"),
        "{plan}"
    );
    let score = |n: u32| (2 * n + 6) * (3 * n + 8) - 1;
    for (row, sensor) in world.entities::<Sensor>()?.iter().enumerate() {
        let n = row as u32 + 3 * u32::from(row % 17 == 0);
        assert_eq!(sensor.input, n);
        assert_eq!(sensor.low, score(n) + 1);
        assert_eq!(sensor.high, score(n) + 2);
        let result = match sensor.active {
            true => (n..n + 5).map(score).sum::<u32>(),
            false => sensor.low,
        };
        assert_eq!(sensor.result, result);
    }
    Ok(())
}

#[model]
mod offers {
    use super::CapacityExceeded;
    use crate::fault::reject;

    #[value(mutable)]
    #[ranked(Prices, 4usize)]
    #[derive(Clone, Copy)]
    struct Price {
        cost: u32,
        units: u32,
        total: u64,
    }

    #[derive(Default)]
    pub struct Book {
        pub offset: u32,
        pub winner: u32,
        pub cost: u32,
        pub units: u32,
        pub total: u64,
    }

    fn exact(rank: u32) -> u32 {
        if rank >= 2 {
            reject::<CapacityExceeded>();
        }
        max(3u32 - rank, rank)
    }

    impl Book {
        fn select_offer(&mut self) {
            let best = (0u32..4u32).min_by_bounded(|rank| rank, |rank| exact(rank));
            self.winner = best.index;
            let mut prices = Prices::empty();
            for slot in 0u32..4u32 {
                prices.set(
                    slot,
                    &Price {
                        cost: slot,
                        units: slot + 2,
                        total: slot as u64 + 10u64,
                    },
                );
            }
            let at = (best.index + self.offset) & 3u32;
            let mut chosen = prices.get(at);
            chosen.cost += best.key;
            prices.set(at, &chosen);
            let mut saved = prices.get(at);
            let other = (self.offset | 1u32) & 3u32;
            prices.set(
                other,
                &Price {
                    cost: 100u32,
                    units: 99u32,
                    total: 0u64,
                },
            );
            saved.units += 1;
            prices.set(at, &saved);
            self.cost = prices.get(at).cost;
            self.units = prices.get(at).units;
            self.total = prices.get(at).total;
        }
    }
}

#[test]
fn bounded_scores_skip_losing_ties_and_slot_edits_preserve_other_fields_on_gpu() -> Result<()> {
    use offers::Book;
    let mut game = offers::builder();
    game.create(67, |i| Book {
        offset: i as u32,
        ..Book::default()
    });
    let mut world = game.open(11)?;
    world.advance()?;
    for book in world.entities::<Book>()? {
        let at = (book.offset + 1) & 3;
        assert_eq!(book.winner, 1);
        assert_eq!(book.cost, at + 2);
        assert_eq!(book.units, at + 3);
        assert_eq!(book.total, u64::from(at) + 10);
    }
    Ok(())
}

#[model]
mod consumption {
    pub struct Tariff {
        pub price: u32,
    }
    pub struct Customer {
        pub district: Ref<District>,
        pub tariff: Ref<Tariff>,
        pub quantity: u32,
        pub cancelled: bool,
    }
    #[derive(Default)]
    pub struct District {
        pub demand: u64,
        pub eligible: u32,
        pub bill: u64,
    }

    impl Tariff {
        fn raise(&mut self) {
            if self.day() == 1 && self.index() == 0 {
                self.price += 3;
            }
        }
    }

    impl Customer {
        fn consume(&mut self) {
            if self.day() == 1 && self.index() == 0 {
                self.quantity += 1;
            }
            if self.day() == 2 && self.index() == 1 {
                self.quantity = 7;
                self.district = Ref::<District>::new(1);
                self.tariff = Ref::<Tariff>::new(0);
            }
            if self.day() == 3 && self.index() == 0 {
                self.cancelled = true;
            }
        }
    }

    impl District {
        fn enroll(&mut self) {
            if self.day() == 4 && self.index() == 1 {
                self.spawn(Customer {
                    district: Ref::<District>::new(1),
                    tariff: Ref::<Tariff>::new(0),
                    quantity: 4,
                    cancelled: false,
                });
            }
        }
        fn measure(&mut self, customers: &[Customer]) {
            self.demand = customers
                .iter()
                .filter(|row| row.quantity >= 3)
                .filter(|c| !c.cancelled && c.district.row() == self.index())
                .map(|c| c.quantity as u64 * 2u64)
                .sum::<u64>();
        }
        fn count(&mut self, customers: &[Customer]) {
            self.eligible = customers
                .related(|c| c.district)
                .filter(|c| c.quantity >= 3 && !c.cancelled)
                .count();
        }
        fn total(&mut self, customers: &[Customer], tariffs: &[Tariff]) {
            self.bill = customers
                .related(|c| c.district)
                .join(tariffs.iter(), |c| c.tariff)
                .map(|(c, t)| c.quantity as u64 * t.price as u64)
                .sum::<u64>();
        }
    }
}

#[test]
fn computed_contributions_follow_predicates_and_joined_edits_on_gpu() -> Result<()> {
    use consumption::{Customer, District, Tariff};
    let mut game = consumption::builder();
    game.create(2, |_| Tariff { price: 2 })
        .create(1024, |i| Customer {
            district: (i / 512) as u32,
            tariff: (i % 2) as u32,
            quantity: 2,
            cancelled: false,
        })
        .create(2, |_| District::default());
    let mut world = game.open(11)?;
    let districts = projection!(District, |demand, eligible, bill| (demand, eligible, bill));
    world.advance()?;
    assert_eq!(districts.read(&world)?, [(0, 0, 2048); 2]);
    let start = world.checkpoint()?;
    world.advance()?;
    assert_eq!(districts.read(&world)?, [(6, 1, 3589), (0, 0, 3584)]);
    world.advance()?;
    assert_eq!(districts.read(&world)?, [(6, 1, 3585), (14, 1, 3619)]);
    world.advance()?;
    let expected = [(0, 0, 3585), (14, 1, 3619)];
    assert_eq!(districts.read(&world)?, expected);
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("linked Tariff::price")
            && plan.matches("update totals by difference").count() >= 2
            && plan.contains("update counts by difference"),
        "{plan}"
    );
    world.run(2)?;
    assert_eq!(districts.read(&world)?, [(0, 0, 3585), (22, 2, 3639)]);
    world.restore(&start)?;
    world.run(3)?;
    assert_eq!(districts.read(&world)?, expected);
    Ok(())
}

#[model]
mod short_queries {
    #[derive(Default)]
    pub struct Counter {
        pub small: u32,
        pub total: u64,
        pub first: u32,
    }

    impl Counter {
        fn sum(&mut self) {
            let index = self.index();
            let small = (0u32..8u32)
                .map(|i| i * (index + 1u32) + index)
                .sum::<u32>();
            let total = (0u32..27u32)
                .filter(|i| i % 3u32 != index % 3u32)
                .map(|i| (i as u64 + index as u64) * 4294967297u64)
                .sum::<u64>();
            self.small = small;
            self.total = total;
        }

        fn choose(&mut self) {
            let index = self.index();
            let best = (0u32..19u32)
                .filter(|i| i >= index % 23u32)
                .min_by(|i| (i + index) % 5u32);
            self.first = best.index_or(99u32);
        }
    }
}

#[test]
fn short_queries_keep_wide_totals_and_stable_ties_with_partial_tiles_on_gpu() -> Result<()> {
    use short_queries::Counter;
    let mut game = short_queries::builder();
    game.create(8195, |_| Counter::default());
    let mut world = game.open(48)?;
    let plan = world.execution_plan()?;
    if world.device.capabilities.platform == crate::capabilities::Platform::MetalSimdgroups {
        assert!(plan.contains("Search -> Tile("), "{plan}");
    }
    world.advance()?;
    for (row, result) in world.entities::<Counter>()?.into_iter().enumerate() {
        let index = row as u32;
        let total = (0..27u32)
            .filter(|i| i % 3 != index % 3)
            .map(|i| u64::from(i + index) * 4294967297)
            .sum::<u64>();
        let best = (index % 23..19).min_by_key(|i| (i + index) % 5);
        assert_eq!(result.first, best.unwrap_or(99));
        assert_eq!(result.total, total);
        assert_eq!(result.small, 28 + 36 * index);
    }
    Ok(())
}
