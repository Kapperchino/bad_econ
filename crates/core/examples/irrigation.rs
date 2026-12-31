use bad_econ_core::model::{Result, model};

#[model]
mod irrigation {
    #[value]
    #[aggregate]
    struct Requests {
        demand: u64,
        #[maximum]
        driest: u32,
    }

    pub struct Canal {
        pub first: u32,
        pub end: u32,
        #[conserved(water)]
        #[observe(reserve)]
        pub reserve: u64,
        pub peak_demand: u32,
    }

    pub struct Plot {
        pub demand: u32,
        #[conserved(water)]
        pub soil: u64,
        #[consumed(water)]
        #[observe(used)]
        pub used: u64,
    }

    impl Canal {
        fn irrigate(&mut self, plots: &mut [Plot]) {
            let requests = (self.first..self.end).reduce(
                Requests {
                    demand: 0,
                    driest: 0,
                },
                |totals, row| {
                    let need = plots[row].demand;
                    totals.demand += need as u64;
                    totals.driest = max(totals.driest, need);
                },
            );
            let release = min(self.reserve, requests.demand);
            (self.first..self.end)
                .allocate(release, requests.demand, |row| plots[row].demand as u64)
                .for_each(|row, amount| {
                    plots[row].soil += amount;
                });
            self.reserve -= release;
            self.peak_demand = requests.driest;
        }
    }

    impl Plot {
        fn grow(&mut self) {
            self.soil.consume(min(self.soil, self.demand as u64));
        }
    }
}

fn main() -> Result<()> {
    use irrigation::{Canal, Plot};
    let mut game = irrigation::builder();
    game.create(4, |row| Canal {
        first: row as u32 * 67,
        end: (row as u32 + 1) * 67,
        reserve: 400,
        peak_demand: 0,
    })
    .create(268, |row| Plot {
        demand: (row % 7) as u32,
        soil: 0,
        used: 0,
    });
    let mut world = game.open(7)?;
    for _ in 0..4 {
        let turn = world.advance()?;
        println!(
            "Day {}   water used {}   reserve {}",
            turn.day, turn.metrics["used"], turn.metrics["reserve"]
        );
    }
    Ok(())
}
