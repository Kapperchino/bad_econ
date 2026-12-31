use bad_econ_core::model::{Result, model};

#[model]
mod shipyard {
    pub struct Warehouse {
        #[conserved(credits)]
        #[observe(revenue)]
        pub till: u64,
        #[conserved(parts)]
        pub kits: u32,
        pub price: u64,
    }

    pub struct Project {
        pub supplier: Ref<Warehouse>,
        pub duration: u32,
        #[conserved(credits)]
        pub budget: u64,
        #[conserved(parts)]
        pub reserved: u32,
        #[consumed(parts)]
        pub used: u32,
        #[timer]
        pub launch: u32,
        #[observe(ships)]
        pub complete: bool,
    }

    pub struct Harbor {
        #[observe(waiting)]
        pub queued: u32,
        #[observe(next_launch)]
        pub next: u32,
    }

    impl Project {
        fn start(&mut self, stores: &mut [Warehouse]) {
            let price = stores[self.supplier.row()].price;
            let funded = self.transaction(|| {
                require(self.launch == 0 && !self.complete);
                self.budget
                    .transfer(&mut stores[self.supplier.row()].till, price);
                stores[self.supplier.row()]
                    .kits
                    .transfer(&mut self.reserved, 1u32);
            });
            if funded {
                self.launch.schedule(self.duration);
            }
        }

        #[when(launch)]
        fn launch_ship(&mut self) {
            self.reserved.consume(1u32);
            self.complete = true;
        }
    }

    impl Harbor {
        fn plan(&mut self, projects: &[Project]) {
            let mut waiting = 0u32;
            for project in projects {
                if !project.complete && project.launch == 0 {
                    waiting += 1;
                }
            }
            let next = projects
                .iter()
                .filter(|p| p.launch > 0)
                .min_by(|p| p.launch);
            self.queued = waiting;
            self.next = next.key_or(0);
        }
    }
}

fn main() -> Result<()> {
    use shipyard::{Harbor, Project, Warehouse};
    let mut game = shipyard::builder();
    game.create(2, |row| Warehouse {
        till: 0,
        kits: 4,
        price: 10 + row as u64,
    })
    .create(8, |row| Project {
        supplier: (row % 2) as u32,
        duration: 1 + (row % 3) as u32,
        budget: 12,
        reserved: 0,
        used: 0,
        launch: 0,
        complete: false,
    })
    .create(1, |_| Harbor { queued: 0, next: 0 });
    let mut world = game.open(7)?;
    for _ in 0..7 {
        let turn = world.advance()?;
        println!(
            "Day {}   waiting {}   ships {}   revenue {}   next launch {}",
            turn.day,
            turn.metrics["waiting"],
            turn.metrics["ships"],
            turn.metrics["revenue"],
            turn.metrics["next_launch"]
        );
    }
    Ok(())
}
