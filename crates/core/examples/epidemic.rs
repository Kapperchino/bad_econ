use anyhow::Result;
use bad_econ_core::prelude::*;
use std::time::Instant;

pub struct Walk;
pub struct Exposure;

impl Purpose for Walk {
    const NAME: &'static str = "walk";
}

impl Purpose for Exposure {
    const NAME: &'static str = "exposure";
}

#[states]
pub enum Health {
    Susceptible,
    Sick,
    Immune,
}

#[table]
pub struct Person {
    #[sight(1.0)]
    position: Vec2,
    health: Health,
    days_left: u32,
}

#[table]
pub struct Town {
    susceptible: u32,
    sick: u32,
    immune: u32,
}

#[parameters]
pub struct Disease {
    contagion: f32,
    lasting: u32,
    stride: f32,
    field: f32,
}

#[system(over = Person)]
fn wander(mut person: PersonRow, draw: Draw<Walk>, disease: Disease) {
    let step = Vec2::new(draw.unit(0) - 0.5, draw.unit(1) - 0.5) * disease.stride;
    person.set_position((person.position() + step).wrapped(disease.field));
}

#[system(over = Person)]
fn catch(
    mut person: PersonRow,
    people: Persons,
    near: Near<person::position>,
    draw: Draw<Exposure>,
    disease: Disease,
) {
    match person.health() {
        Health::Susceptible => {
            let mut spared = 1.0f32;
            for other in near.within(person.position(), 1.0) {
                if people.at(other.id).health() == Health::Sick {
                    spared *= 1.0 - disease.contagion;
                }
            }
            if draw.unit(0) > spared {
                person.set_health(Health::Sick);
                person.set_days_left(disease.lasting);
            }
        }
        Health::Sick => {
            person.sub_days_left(1);
            if person.days_left() == 0 {
                person.set_health(Health::Immune);
            }
        }
        Health::Immune => {}
    }
}

#[system(over = Town)]
fn report(mut town: TownRow, people: Census<person::health>) {
    town.set_susceptible(people.of(Health::Susceptible));
    town.set_sick(people.of(Health::Sick));
    town.set_immune(people.of(Health::Immune));
}

fn main() -> Result<()> {
    let people = std::env::args()
        .nth(1)
        .map_or(Ok(1_000_000), |count| count.parse::<usize>())?;
    let field = (people as f32 / 2.0).sqrt();
    let mut builder = WorldBuilder::default();
    builder
        .parameters(Disease {
            contagion: 0.05,
            lasting: 14,
            stride: 0.5,
            field,
        })
        .populate::<Person>(people, move |persons, row| {
            let column = row as f32 * 0.618_034;
            persons.set_position(
                row,
                Vec2 {
                    x: column.fract() * field,
                    y: row as f32 / people as f32 * field,
                },
            );
            if row.is_multiple_of(10_000) {
                persons.set_health(row, Health::Sick);
                persons.set_days_left(row, 14);
            }
        })
        .populate::<Town>(1, |_, _| {})
        .step(wander)
        .step(catch)
        .step(report);
    let mut world = builder.open(7)?;
    world.run(1)?;
    let started = Instant::now();
    (0..10).try_for_each(|_| {
        world.run(20)?;
        let town = world.read::<Town>()?;
        println!(
            "day {:>3}: {:>9} susceptible, {:>9} sick, {:>9} immune",
            world.moment.day,
            town.susceptible(0),
            town.sick(0),
            town.immune(0)
        );
        Ok::<_, anyhow::Error>(())
    })?;
    println!(
        "{people} people: {:.1} days/s",
        200.0 / started.elapsed().as_secs_f64()
    );
    Ok(())
}
