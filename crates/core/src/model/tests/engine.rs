use super::{Result, model};
use crate::model::projection;

#[model]
mod stations {
    #[identified]
    #[derive(Default)]
    pub struct Station {
        pub cost: u32,
        pub fare: u32,
        pub quote: u32,
        pub revenue: u64,
        pub changes: u32,
        pub age: u32,
    }

    pub struct Ticket {
        pub station: Ref<Station>,
        pub price: u64,
    }

    impl Station {
        fn price(&self) -> u32 {
            self.cost * 3 + 1
        }

        fn receipts(&self, sales: &[Ticket]) -> u64 {
            sales
                .related(|sale| sale.station)
                .map(|sale| sale.price)
                .sum::<u64>()
        }

        fn set_fare(&mut self) {
            self.fare = self.price();
        }

        fn publish(&mut self) {
            self.quote = self.price();
        }

        fn account(&mut self, tickets: &[Ticket]) {
            let paid = self.receipts(tickets);
            self.revenue = paid;
        }

        fn tick(&mut self) {
            let previous = self.age;
            self.age = previous + 1;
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
    });
    let mut world = game.open(9)?;
    let mut fares = projection!(Station, |stable_id, quote| (stable_id, quote));
    world.advance()?;
    let opening = fares.changed(&world)?.unwrap();
    assert_eq!(opening, [(1, 1), (2, 4), (3, 7), (4, 10)]);
    let sales = projection!(Station, |revenue| revenue);
    assert_eq!(sales.range(&world, 1..3)?, [44u64 << 35, 43u64 << 35]);
    let save = world.checkpoint()?;
    world.advance()?;
    assert!(fares.changed(&world)?.is_none());
    assert_eq!(world.entities::<Station>()?[0].age, 2);
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("station_publish derived, skipped 1 times"),
        "{plan}"
    );
    assert!(
        plan.contains("station_account derived, skipped 1 times"),
        "{plan}"
    );
    let before_close = fares.request(&world, 1..4)?;
    world.run(2)?;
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
            self.matched = present;
            self.unmatched = absent;
            self.first = first.index;
            self.second = second.index;
            self.third = third.index;
            self.remaining = left;
            self.expanded = expanded;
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
    });
    let mut world = game.open(1)?;
    world.advance()?;
    let routes = projection!(Truck, |next, time, nearby| (next, time, nearby));
    assert_eq!(
        routes.read(&world)?,
        [(1, 5, 1), (2, 1, 0), (2, 0, 1), (u32::MAX, 999, 99)]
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
    let orders = projection!(Customer, |money, goods, lots| (money, goods, lots));
    assert_eq!(orders.read(&world)?, [(1, 9, 3), (11, 3, 1), (16, 0, 0)]);
    assert_eq!(world.entities::<Warehouse>()?[0].revenue, 20);
    Ok(())
}
