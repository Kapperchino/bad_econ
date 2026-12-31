use bad_econ_core::model::{Result, model, projection};

#[model]
mod islands {
    pub struct Panel {
        pub grid: Ref<Grid>,
        pub watts: u32,
        pub online: bool,
    }

    pub struct Installer {
        pub grid: Ref<Grid>,
        pub remaining: u32,
    }

    #[derive(Default)]
    pub struct Grid {
        pub demand: u64,
        pub supplied: u64,
        pub revisions: u32,
    }

    impl Installer {
        fn install(&mut self) {
            if self.remaining >= 2 {
                for slot in 0u32..2u32 {
                    self.spawn(Panel {
                        grid: self.grid,
                        watts: 300 + slot * 50,
                        online: true,
                    });
                }
                self.remaining -= 2;
            }
        }
    }

    impl Panel {
        #[at(2)]
        fn storm(&mut self) {
            if self.grid.row() == 0 {
                self.online = false;
            }
        }

        #[at(4)]
        fn reconnect(&mut self) {
            self.online = true;
        }
    }

    impl Grid {
        #[at(2)]
        fn start_pumps(&mut self) {
            self.demand += 400;
        }

        #[when_changed(demand, sum(Panel.grid.watts, online))]
        fn dispatch(&mut self, panels: &[Panel]) {
            let available = panels
                .related(|panel| panel.grid)
                .filter(|panel| panel.online)
                .map(|panel| panel.watts as u64)
                .sum::<u64>();
            self.supplied = min(self.demand, available);
            self.revisions += 1;
        }
    }
}

fn main() -> Result<()> {
    use islands::{Grid, Installer, Panel};
    let mut game = islands::builder();
    game.create(2, |_| Grid {
        demand: 1000,
        ..Grid::default()
    })
    .create(2, |row| Installer {
        grid: row as u32,
        remaining: 4,
    })
    .create(2, |row| Panel {
        grid: row as u32,
        watts: 450,
        online: true,
    });
    let mut world = game.open(7)?;
    let report = projection!(Grid, |demand, supplied, revisions| (
        demand, supplied, revisions
    ));
    for _ in 0..6 {
        let day = world.advance()?.day;
        for (grid, (demand, supplied, revisions)) in report.read(&world)?.into_iter().enumerate() {
            println!("Day {day}   grid {grid}   {supplied}/{demand} W   dispatches {revisions}");
        }
    }
    Ok(())
}
