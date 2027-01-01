use super::{Result, model};

#[model]
mod parcels {
    #[derive(Default, Debug, PartialEq)]
    pub struct Bag {
        pub size: u32,
        pub rate: u64,
        pub code: u64,
        pub planned: u64,
        pub split: u64,
    }

    impl Bag {
        fn count_weighted(&mut self) {
            let mut code = 0u64;
            let shares = (0u32..4u32)
                .take(self.size)
                .allocate(10_000_000_000u64, self.size, |_| 1u64)
                .allocate(10u64, 10_000_000_000, |_, scaled| scaled);
            for (_, _, share) in shares {
                code = code * 10 + share;
            }
            self.split = code;
        }

        fn divide(&mut self) {
            let shares = (3u32..7u32)
                .take(self.size)
                .scan(|i| (i - 2) as u64)
                .distribute(12u64, |_, before| self.rate * before)
                .or_else(self.size as u64, |_| 1u64);
            let mut code = 0u64;
            for (_, amount, total) in shares {
                code = code * 10 + amount;
                self.planned = total;
            }
            self.code = code;
        }
    }
}

#[test]
fn ordered_distribution_uses_exclusive_prefixes_and_falls_back_only_for_zero_total_on_gpu()
-> Result<()> {
    use parcels::Bag;
    let mut game = parcels::builder();
    game.create(3, |i| Bag {
        size: [3, 4, 0][i],
        rate: [1, 0, 1][i],
        ..Bag::default()
    });
    let mut world = game.open(7)?;
    world.advance()?;
    let bags = world.entities::<Bag>()?;
    assert_eq!(bags[0].code, 39);
    assert_eq!(bags[0].planned, 4);
    assert_eq!(bags[1].code, 3333);
    assert_eq!(bags[1].planned, 0);
    assert_eq!(bags[2].code, 0);
    assert_eq!(
        [bags[0].split, bags[1].split, bags[2].split],
        [334, 2323, 0]
    );
    let mut game = parcels::builder();
    game.create(1, |_| Bag {
        size: 3,
        rate: u64::MAX,
        ..Bag::default()
    });
    let mut world = game.open(7)?;
    assert!(
        world
            .advance()
            .unwrap_err()
            .to_string()
            .contains("ArithmeticOverflow")
    );
    assert_eq!(world.entities::<Bag>()?[0].code, 0);
    Ok(())
}
