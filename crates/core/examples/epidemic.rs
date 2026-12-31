use bad_econ_core::model::{Result, Vec2, model};
use bad_econ_core::system::Purpose;
use std::time::Instant;

pub struct Walk;
pub struct Exposure;

impl Purpose for Walk {
    const NAME: &'static str = "walk";
}

impl Purpose for Exposure {
    const NAME: &'static str = "exposure";
}

#[model]
mod outbreak {
    use super::{Exposure, Walk};

    pub enum Health {
        Susceptible,
        Sick,
        Immune,
    }

    pub struct Person {
        #[sight(1.0)]
        pub position: Vec2,
        pub health: Health,
        pub days_left: u32,
    }

    #[derive(Default)]
    pub struct Town {
        pub susceptible: u32,
        pub sick: u32,
        pub immune: u32,
    }

    #[settings]
    pub struct Disease {
        pub contagion: f32,
        pub lasting: u32,
        pub stride: f32,
        pub field: f32,
    }

    impl Person {
        #[named(wander)]
        fn wander(&mut self, draw: Draw<Walk>, disease: Disease) {
            let step = Vec2::new(draw.unit(0) - 0.5, draw.unit(1) - 0.5) * disease.stride;
            self.position = (self.position + step).wrapped(disease.field);
        }

        #[named(catch)]
        fn catch(&mut self, draw: Draw<Exposure>, disease: Disease) {
            match self.health {
                Health::Susceptible => {
                    let mut spared = 1.0f32;
                    for other in self.nearby(self.position, 1.0) {
                        if other.health == Health::Sick {
                            spared *= 1.0 - disease.contagion;
                        }
                    }
                    if draw.unit(0) > spared {
                        self.health = Health::Sick;
                        self.days_left = disease.lasting;
                    }
                }
                Health::Sick => {
                    self.days_left -= 1;
                    if self.days_left == 0 {
                        self.health = Health::Immune;
                    }
                }
                Health::Immune => {}
            }
        }
    }

    impl Town {
        fn report(&mut self, people: Census<person::health>) {
            self.susceptible = people.of(Health::Susceptible);
            self.sick = people.of(Health::Sick);
            self.immune = people.of(Health::Immune);
        }
    }
}
use outbreak::{Disease, Health, Person, Town};

fn main() -> Result<()> {
    let people = std::env::args()
        .nth(1)
        .map_or(Ok(1_000_000), |count| count.parse::<usize>())?;
    let field = (people as f32 / 2.0).sqrt();
    let mut builder = outbreak::builder();
    builder
        .parameters(Disease {
            contagion: 0.05,
            lasting: 14,
            stride: 0.5,
            field,
        })
        .create(people, move |row| {
            let column = row as f32 * 0.618_034;
            let (health, days_left) = match row.is_multiple_of(10_000) {
                true => (Health::Sick, 14),
                false => (Health::Susceptible, 0),
            };
            Person {
                position: Vec2 {
                    x: column.fract() * field,
                    y: row as f32 / people as f32 * field,
                },
                health,
                days_left,
            }
        })
        .create(1, |_| Town::default());
    let mut world = builder.open(7)?;
    world.run(1)?;
    let started = Instant::now();
    (0..10).try_for_each(|_| -> Result<()> {
        world.run(20)?;
        let town = &world.entities::<Town>()?[0];
        println!(
            "day {:>3}: {:>9} susceptible, {:>9} sick, {:>9} immune",
            world.moment.day, town.susceptible, town.sick, town.immune
        );
        Ok(())
    })?;
    let elapsed = started.elapsed().as_secs_f64();
    bad_econ_diagnostics::Throughput {
        device: &world.device.name,
        workgroup: world.device.workgroup(),
        workload: "epidemic",
        rows: people,
        milliseconds: &[elapsed * 1000.0 / f64::from(200)],
    }
    .record()?;
    println!("{people} people: {:.1} days/s", 200.0 / elapsed);
    Ok(())
}
