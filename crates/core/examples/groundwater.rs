use bad_econ_core::model::{Result, model};

#[model]
mod watershed {
    pub struct Soil {
        #[conserved(water)]
        #[observe(surface)]
        pub surface: u64,
        #[conserved(water)]
        #[observe(aquifer)]
        pub aquifer: u64,
    }

    impl Soil {
        fn absorb(&mut self) {
            if self.surface >= 8 {
                let initial = self.surface;
                let mut remaining = initial;
                for _ in 0..24 {
                    remaining -= remaining / 8;
                }
                self.surface = remaining;
                self.aquifer += initial - remaining;
            }
        }
    }
}

fn main() -> Result<()> {
    let mut builder = watershed::builder();
    builder.create(4_097, |index| watershed::Soil {
        surface: if index.is_multiple_of(17) {
            512 + index as u64
        } else {
            0
        },
        aquifer: 0,
    });
    let mut world = builder.open(7)?;
    for _ in 0..4 {
        let report = world.advance()?;
        let surface = report.metrics["surface"];
        let aquifer = report.metrics["aquifer"];
        println!("Day {}   surface {surface}   aquifer {aquifer}", report.day);
    }
    Ok(())
}
