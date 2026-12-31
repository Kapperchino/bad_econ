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
            self.inflow += amount;
            self.held += amount;
            self.outflow += 1;
            self.held -= 1;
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
