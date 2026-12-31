use bad_econ_core::model::{LatticeShape, Result, Vec2, model};
use bad_econ_core::system::Purpose;
use std::time::Instant;

pub struct Step;
pub struct Litter;

impl Purpose for Step {
    const NAME: &'static str = "step";
}

impl Purpose for Litter {
    const NAME: &'static str = "litter";
}

#[model]
mod land {
    use super::{Litter, Step};

    pub struct Patch {
        pub grass: f32,
        pub grazers: u32,
    }

    #[spare_percent(50)]
    pub struct Sheep {
        #[sight(1.5)]
        pub position: Vec2,
        pub energy: f32,
        pub hunter: Option<Ref<Wolf>>,
    }

    #[spare_percent(50)]
    pub struct Wolf {
        pub position: Vec2,
        pub energy: f32,
        pub prey: Option<Ref<Sheep>>,
    }

    #[settings]
    pub struct Nature {
        pub side: f32,
        pub regrowth: f32,
        pub bite: f32,
        pub sheep_hunger: f32,
        pub wolf_hunger: f32,
        pub meal: f32,
        pub sheep_litter: f32,
        pub wolf_litter: f32,
    }

    impl Patch {
        fn regrow(&mut self, nature: Nature) {
            self.grass = min(self.grass + nature.regrowth, 1.0);
            self.grazers = 0;
        }
    }

    impl Sheep {
        #[named(roam)]
        fn roam(&mut self, draw: Draw<Step>, nature: Nature) {
            let step = Vec2::new(draw.unit(0) - 0.5, draw.unit(1) - 0.5);
            self.position = (self.position + step).wrapped(nature.side);
        }

        fn arrive(&self, patches: &mut [Patch]) {
            let here = patches.cell(self.position.x as u32, self.position.y as u32);
            patches[here].grazers += 1;
        }

        fn graze(&mut self, patches: &mut [Patch], nature: Nature) {
            let here = patches.cell(self.position.x as u32, self.position.y as u32);
            let share = min(
                patches[here].grass / patches[here].grazers as f32,
                nature.bite,
            );
            patches[here].grass += -share;
            self.energy += share - nature.sheep_hunger;
        }
    }

    impl Wolf {
        #[named(stalk)]
        fn stalk(
            &mut self,
            near: Near<sheep::position>,
            draw: Draw<Step>,
            flock: &mut [Sheep],
            nature: Nature,
        ) {
            let mut closest = 1000.0f32;
            let mut prey = Link::<Sheep>::none();
            let mut step = Vec2::new(draw.unit(0) - 0.5, draw.unit(1) - 0.5);
            for other in near.within(self.position, 1.5) {
                if other.distance_squared < closest {
                    closest = other.distance_squared;
                    prey = Link::<Sheep>::some(other.id);
                    step = other.offset;
                }
            }
            if prey.is_some() {
                flock[prey.target().row()].hunter.claim();
            }
            self.prey = prey;
            self.position = (self.position + step).wrapped(nature.side);
        }

        fn feast(&mut self, flock: &[Sheep], nature: Nature) {
            let prey = self.prey;
            self.energy -= nature.wolf_hunger;
            if prey.is_some() {
                let hunter = flock[prey.target().row()].hunter;
                if hunter.is_some() && hunter.target().row() == self.index() {
                    self.energy += nature.meal;
                }
            }
            self.prey = Link::<Sheep>::none();
        }
    }

    impl Sheep {
        fn fall(&self) {
            if self.hunter.is_some() || self.energy <= 0.0 {
                self.despawn();
            }
        }
    }

    impl Wolf {
        fn starve(&self) {
            if self.energy <= 0.0 {
                self.despawn();
            }
        }
    }

    impl Sheep {
        #[named(breed_sheep)]
        fn breed(&mut self, draw: Draw<Litter>, nature: Nature) {
            if draw.unit(0) < nature.sheep_litter * self.energy {
                self.energy *= 0.5;
                self.spawn(Self {
                    position: self.position,
                    energy: self.energy,
                    hunter: Link::<Wolf>::none(),
                });
            }
        }
    }

    impl Wolf {
        #[named(breed_wolves)]
        fn breed(&mut self, draw: Draw<Litter>, nature: Nature) {
            if draw.unit(0) < nature.wolf_litter * self.energy {
                self.energy *= 0.5;
                self.spawn(Self {
                    position: self.position,
                    energy: self.energy,
                    prey: Link::<Sheep>::none(),
                });
            }
        }
    }
}

use land::{Nature, Patch, Sheep, Wolf};

fn scattered(row: usize, salt: u32) -> f32 {
    let mixed = (row as u32 ^ salt.rotate_left(16)).wrapping_mul(0x9e37_79b1);
    ((mixed ^ mixed >> 15).wrapping_mul(0x85eb_ca77) >> 8) as f32 / (1 << 24) as f32
}

fn main() -> Result<()> {
    let side = std::env::args()
        .nth(1)
        .map_or(Ok(1000), |side| side.parse::<usize>())?;
    let patches = side * side;
    let place = move |row: usize, salt: u32| Vec2 {
        x: scattered(row, salt) * side as f32,
        y: scattered(row, salt + 1) * side as f32,
    };
    let mut builder = land::builder();
    builder
        .parameters(Nature {
            side: side as f32,
            regrowth: 0.03,
            bite: 0.2,
            sheep_hunger: 0.05,
            wolf_hunger: 0.1,
            meal: 0.6,
            sheep_litter: 0.04,
            wolf_litter: 0.1,
        })
        .grid(LatticeShape::new(side, side), |row| Patch {
            grass: scattered(row, 1),
            grazers: 0,
        })
        .create(patches / 2, move |row| Sheep {
            position: place(row, 2),
            energy: 1.0,
            hunter: None,
        })
        .create(patches / 40, move |row| Wolf {
            position: place(row, 4),
            energy: 1.0,
            prey: None,
        });
    let mut world = builder.open(7)?;
    world.run(1)?;
    let started = Instant::now();
    (0..15).try_for_each(|_| -> Result<()> {
        world.run(20)?;
        println!(
            "day {:>3}: {:>8} sheep, {:>8} wolves",
            world.moment.day,
            world.rows::<Sheep>(),
            world.rows::<Wolf>(),
        );
        Ok(())
    })?;
    let elapsed = started.elapsed().as_secs_f64();
    bad_econ_diagnostics::Throughput {
        device: &world.device.name,
        workgroup: world.device.workgroup(),
        workload: "savanna",
        rows: patches,
        milliseconds: &[elapsed * 1000.0 / f64::from(300)],
    }
    .record()?;
    println!("{patches} patches: {:.1} days/s", 300.0 / elapsed);
    Ok(())
}
