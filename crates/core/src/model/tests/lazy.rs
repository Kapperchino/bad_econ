use super::{Result, model};

#[model]
mod stream {
    pub struct Item {
        pub price: u32,
    }

    #[derive(Debug, Default, PartialEq)]
    pub struct Report {
        pub limit: u32,
        pub first: u32,
        pub some: bool,
        pub every: bool,
        pub subtotal: u32,
        pub code: u32,
        pub empty: u32,
        pub visits: u32,
        pub cursor: u32,
    }

    impl Report {
        fn search(&mut self, items: &[Item]) {
            let prices = (0u32..99u32).map(|i| items[i].price);
            let minimum = 0u32;
            let qualifying = prices.filter(|price| price > minimum);
            let minimum = 3u32;
            let first = qualifying.find(|price| price > minimum);
            let some = prices.any(|price| price == 2);
            let every = prices.all(|price| price < 4);
            let subtotal = qualifying
                .skip(1)
                .take(self.limit)
                .map(|price| price * 2)
                .sum::<u32>();
            let empty = prices.take(0).count();
            self.first = first.index;
            self.some = some;
            self.every = every;
            self.subtotal = subtotal;
            self.empty = empty;
        }

        fn resume(&mut self, items: &[Item]) {
            let mut choices = items.iter().filter(|item| item.price > 0).take(2);
            let a = choices.next();
            let b = choices.nth(0);
            let c = choices.next();
            self.cursor = a.index * 100 + b.index * 10 + c.index_or(9);
        }

        fn inspect(&mut self, items: &[Item]) {
            let unused = (0u32..9u32).map(|i| items[i + 100].price);
            let prices = (0u32..99u32).map(|i| items[i].price);
            if self.limit > 7 {
                let invalid = unused.count();
                self.visits = invalid;
            }
            let window = prices.skip_while(|p| p < 2).take_while(|p| p < 4);
            let mut code = 0u32;
            for price in window {
                code = code * 10 + price;
            }
            self.code = code;
            self.visits = prices.take(4).filter(|p| p > 0).count();
        }
    }
}

#[test]
fn iterators_stop_before_invalid_rows_and_defer_unused_branches_on_gpu() -> Result<()> {
    use stream::{Item, Report};
    let mut game = stream::builder();
    game.create(4, |i| Item {
        price: [0, 2, 3, 4][i],
    })
    .create(1, |_| Report {
        limit: 2,
        ..Report::default()
    });
    let mut world = game.open(11)?;
    world.advance()?;
    assert_eq!(
        world.entities::<Report>()?,
        [Report {
            limit: 2,
            first: 3,
            some: true,
            every: false,
            subtotal: 14,
            code: 23,
            empty: 0,
            visits: 3,
            cursor: 129,
        }]
    );
    let mut game = stream::builder();
    game.create(4, |i| Item {
        price: [0, 2, 3, 4][i],
    })
    .create(1, |_| Report {
        limit: 3,
        ..Report::default()
    });
    let mut world = game.open(11)?;
    assert!(
        world
            .advance()
            .unwrap_err()
            .to_string()
            .contains("DanglingReference")
    );
    Ok(())
}

#[model]
mod matching {
    pub struct Left {
        pub key: u32,
    }

    pub struct Right {
        pub key: u32,
    }

    #[derive(Default, Debug, PartialEq)]
    pub struct Report {
        pub order: u32,
        pub matches: u32,
        pub pairs: u32,
        pub positions: u32,
        pub first: u32,
    }

    impl Report {
        fn read(&mut self, left: &[Left], right: &[Right]) {
            let sorted = right.iter().sort_by_key(|r| r.key);
            let window = sorted.skip(1u32).take(3u32);
            let begin = window.first();
            let middle = window.nth(1u32);
            let end = window.last();
            let missing = window.nth(u32::MAX);
            let count = left
                .iter()
                .sort_by_key(|l| l.key)
                .take(u32::MAX)
                .skip(2u32)
                .count();
            let order = sorted.fold(0u32, |code, r| code * 10 + r.index());
            let join =
                left.iter()
                    .filter(|l| l.key != 11)
                    .join_by(right.iter(), |l| l.key, |r| r.key);
            let matches = join.count();
            let pairs = join
                .map(|(l, r)| (l.index() + 1) * 10 + r.index())
                .sum::<u32>();
            let first = join
                .take(2)
                .fold(0u32, |code, (_, r)| code * 10 + r.index());
            self.positions = begin.index * 10000
                + middle.index * 1000
                + end.index * 100
                + count * 10
                + missing.index_or(9);
            self.order = order;
            self.matches = matches;
            self.pairs = pairs;
            self.first = first;
        }
    }

    impl Right {
        fn change(&mut self) {
            if self.index() == 0 {
                self.key = 7;
            }
        }
    }
}

#[test]
fn sorted_indexes_preserve_all_key_bits_and_join_duplicate_rows_on_gpu() -> Result<()> {
    use matching::{Left, Report, Right};
    let mut game = matching::builder();
    game.create(4, |i| Left {
        key: [7, u32::MAX, 7, 11][i],
    })
    .create(5, |i| Right {
        key: [u32::MAX, 7, u32::MAX - 1, 7, 0][i],
    })
    .create(1, |_| Report::default());
    let mut world = game.open(7)?;
    let plan = world.execution_plan()?;
    assert!(
        plan.lines()
            .any(|line| line.contains("report_read") && line.contains("1 indexes")),
        "{plan}"
    );
    for name in ["begin", "middle", "end", "missing", "count"] {
        assert!(
            plan.contains(&format!("direct lookup for {name}")),
            "{plan}"
        );
    }
    world.advance()?;
    assert_eq!(
        world.entities::<Report>()?,
        [Report {
            order: 41_320,
            positions: 13_229,
            matches: 5,
            pairs: 11 + 13 + 20 + 31 + 33,
            first: 13,
        }]
    );
    world.advance()?;
    assert_eq!(
        world.entities::<Report>()?,
        [Report {
            order: 40_132,
            positions: 1_329,
            matches: 6,
            pairs: 10 + 11 + 13 + 30 + 31 + 33,
            first: 1,
        }]
    );
    Ok(())
}
