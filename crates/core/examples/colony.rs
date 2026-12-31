use bad_econ_core::model::{Result, model};

#[model]
mod colony {
    pub struct Depot {
        #[conserved(ore)]
        pub ore: u64,
        #[consumed(ore)]
        pub refined: u64,
        #[conserved(cells)]
        pub batteries: u32,
        #[produced(cells)]
        #[observe(made)]
        pub assembled: u32,
    }

    pub struct Rover {
        pub base: Ref<Depot>,
        #[conserved(cells)]
        #[observe(reserves)]
        pub batteries: u32,
        #[consumed(cells)]
        #[observe(working)]
        pub spent: u32,
    }

    impl Depot {
        fn assemble(&mut self) {
            if self.ore >= 2 {
                self.ore.consume(2);
                self.batteries.produce(3);
            }
        }

        fn supply(&mut self, rovers: &mut [Rover]) {
            let next = rovers
                .iter()
                .filter(|r| r.base.row() == self.index())
                .min_by(|r| r.batteries);
            if next.found() {
                self.batteries
                    .transfer(&mut rovers[next.index].batteries, self.batteries);
            }
        }
    }

    impl Rover {
        fn explore(&mut self) {
            if self.batteries > 0 {
                self.batteries.consume(1);
            }
        }
    }
}

fn main() -> Result<()> {
    let mut game = colony::builder();
    game.create(128, |_| colony::Depot {
        ore: 12,
        refined: 0,
        batteries: 0,
        assembled: 0,
    })
    .create(384, |row| colony::Rover {
        base: (row % 128) as u32,
        batteries: 2,
        spent: 0,
    });
    let mut world = game.open(7)?;
    for _ in 0..10 {
        let turn = world.advance()?;
        println!(
            "Day {}   cells made {}   active rovers {}   cells left {}",
            turn.day, turn.metrics["made"], turn.metrics["working"], turn.metrics["reserves"]
        );
    }
    Ok(())
}
