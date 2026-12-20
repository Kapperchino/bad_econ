use anyhow::Result;
use bad_econ_core::prelude::*;
use std::time::Instant;

#[table]
pub struct Bird {
    #[sight(1.0)]
    position: Vec2,
    velocity: Vec2,
}

#[parameters]
pub struct Flock {
    sight: f32,
    space: f32,
    cohesion: f32,
    alignment: f32,
    separation: f32,
    top_speed: f32,
    field: f32,
}

#[system(over = Bird)]
fn steer(mut bird: BirdRow, birds: Birds, near: Near<bird::position>, flock: Flock) {
    let mut together = Vec2::zero();
    let mut heading = Vec2::zero();
    let mut apart = Vec2::zero();
    let mut seen = 0.0f32;
    for other in near.within(bird.position(), flock.sight).except(bird.id()) {
        seen += 1.0;
        together += other.offset;
        heading += birds.at(other.id).velocity();
        if other.distance_squared < flock.space * flock.space {
            apart -= other.offset;
        }
    }
    let crowd = max(seen, 1.0);
    let velocity = bird.velocity();
    let pull = together / crowd * flock.cohesion;
    let turn = (heading / crowd - velocity) * (flock.alignment * min(seen, 1.0));
    let push = apart * flock.separation;
    bird.set_velocity((velocity + pull + turn + push).limited(flock.top_speed));
}

#[system(over = Bird)]
fn fly(mut bird: BirdRow, flock: Flock) {
    let next = bird.position() + bird.velocity();
    bird.set_position(next.wrapped(flock.field));
}

fn scattered(row: usize, salt: u32) -> f32 {
    let mixed = (row as u32 ^ salt.rotate_left(16)).wrapping_mul(0x9e37_79b1);
    ((mixed ^ mixed >> 15).wrapping_mul(0x85eb_ca77) >> 8) as f32 / (1 << 24) as f32
}

fn main() -> Result<()> {
    let birds = std::env::args()
        .nth(1)
        .map_or(Ok(1_000_000), |count| count.parse::<usize>())?;
    let field = (birds as f32 / 4.0).sqrt();
    let mut builder = WorldBuilder::default();
    builder
        .parameters(Flock {
            sight: 1.0,
            space: 0.3,
            cohesion: 0.005,
            alignment: 0.05,
            separation: 0.05,
            top_speed: 0.2,
            field,
        })
        .populate::<Bird>(birds, move |flock, row| {
            flock.set_position(
                row,
                Vec2 {
                    x: scattered(row, 1) * field,
                    y: scattered(row, 2) * field,
                },
            );
            flock.set_velocity(
                row,
                Vec2 {
                    x: scattered(row, 3) * 0.2 - 0.1,
                    y: scattered(row, 4) * 0.2 - 0.1,
                },
            );
        })
        .step(steer)
        .step(fly);
    let mut world = builder.open(7)?;
    world.run(20)?;
    let steps = 200;
    let started = Instant::now();
    world.run(steps)?;
    let elapsed = started.elapsed().as_secs_f64();
    let flock = world.read::<Bird>()?;
    let speeds = (0..birds)
        .map(|row| flock.velocity(row))
        .map(|velocity| f64::from(velocity.x.hypot(velocity.y)))
        .sum::<f64>();
    println!(
        "{birds} birds: {:.1} steps/s, {:.2} billion birds/s, mean speed {:.4}",
        f64::from(steps) / elapsed,
        f64::from(steps) * birds as f64 / elapsed / 1e9,
        speeds / birds as f64,
    );
    Ok(())
}
