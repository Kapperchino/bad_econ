use bad_econ_core::model::{Result, Vec2, model};
use std::time::Instant;

#[model]
mod sky {
    pub struct Bird {
        #[sight(1.0)]
        pub position: Vec2,
        pub velocity: Vec2,
    }

    #[settings]
    pub struct Flock {
        sight: f32,
        space: f32,
        cohesion: f32,
        alignment: f32,
        separation: f32,
        top_speed: f32,
        field: f32,
    }

    impl Bird {
        fn steer(&mut self, flock: Flock) {
            let mut together = Vec2::zero();
            let mut heading = Vec2::zero();
            let mut apart = Vec2::zero();
            let mut seen = 0.0f32;
            for other in self.nearby(self.position, flock.sight) {
                seen += 1.0;
                together += other.offset();
                heading += other.velocity;
                if other.distance_squared() < flock.space * flock.space {
                    apart -= other.offset();
                }
            }
            let crowd = max(seen, 1.0);
            let pull = together / crowd * flock.cohesion;
            let turn = (heading / crowd - self.velocity) * (flock.alignment * min(seen, 1.0));
            let push = apart * flock.separation;
            self.velocity = (self.velocity + pull + turn + push).limited(flock.top_speed);
        }

        fn fly(&mut self, flock: Flock) {
            self.position = (self.position + self.velocity).wrapped(flock.field);
        }
    }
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
    let mut builder = sky::builder();
    builder
        .parameters(sky::Flock {
            sight: 1.0,
            space: 0.3,
            cohesion: 0.005,
            alignment: 0.05,
            separation: 0.05,
            top_speed: 0.2,
            field,
        })
        .create(birds, move |row| sky::Bird {
            position: Vec2 {
                x: scattered(row, 1) * field,
                y: scattered(row, 2) * field,
            },
            velocity: Vec2 {
                x: scattered(row, 3) * 0.2 - 0.1,
                y: scattered(row, 4) * 0.2 - 0.1,
            },
        });
    let mut world = builder.open(7)?;
    world.run(20)?;
    let steps = 200;
    let started = Instant::now();
    world.run(steps)?;
    let elapsed = started.elapsed().as_secs_f64();
    bad_econ_diagnostics::Throughput {
        device: &world.device.name,
        workgroup: world.device.workgroup(),
        workload: "flock",
        rows: birds,
        milliseconds: &[elapsed * 1000.0 / f64::from(steps)],
    }
    .record()?;
    let flock = world.entities::<sky::Bird>()?;
    let speeds = flock
        .iter()
        .map(|bird| bird.velocity)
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
