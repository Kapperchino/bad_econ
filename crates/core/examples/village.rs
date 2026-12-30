use bad_econ_core::model::{Result, model};

#[model]
mod harvest {
    #[settings]
    pub struct Season {
        pub rain: f32,
    }

    pub struct Village {
        pub levy: u64,
        #[conserved(grain)]
        #[observe(stores)]
        pub stores: u64,
        #[conserved(grain)]
        #[observe(delivered)]
        pub delivered: u64,
    }

    pub struct Farm {
        pub home: u32,
        #[conserved(grain)]
        #[observe(reserves)]
        pub reserves: u64,
    }

    impl Farm {
        fn share(&self, due: u64) -> u64 {
            min(due, self.reserves)
        }

        fn contribute(&mut self, villages: &mut [Village], season: Season) {
            if self.random(0) < season.rain {
                let due = villages[self.home as usize].levy;
                let amount = self.share(due);
                self.reserves -= amount;
                villages[self.home as usize].stores += amount;
            }
        }
    }

    impl Village {
        #[every(3)]
        fn distribute(&mut self) {
            self.delivered += self.stores;
            self.stores = 0;
        }
    }
}

fn main() -> Result<()> {
    let mut builder = harvest::builder();
    builder
        .parameters(harvest::Season { rain: 0.65 })
        .create(4, |id| harvest::Village {
            levy: id as u64 + 1,
            stores: 0,
            delivered: 0,
        })
        .create(10_000, |id| harvest::Farm {
            home: (id % 4) as u32,
            reserves: 20,
        });
    let mut world = builder.open(7)?;
    for _ in 0..6 {
        let report = world.advance()?;
        println!(
            "Day {}   reserves {}   stores {}   delivered {}",
            report.day,
            report.metrics["reserves"],
            report.metrics["stores"],
            report.metrics["delivered"]
        );
    }
    Ok(())
}
