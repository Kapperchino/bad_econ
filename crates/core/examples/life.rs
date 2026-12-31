use bad_econ_core::model::{LatticeShape, Result, model};
use std::time::Instant;

#[model]
mod life {
    pub struct Square {
        pub alive: bool,
    }

    impl Square {
        fn live(&mut self) {
            let mut count = 0u32;
            for other in self.neighbors() {
                count += other.alive as u32;
            }
            self.alive = count == 3 || (count == 2 && self.alive);
        }
    }
}

fn main() -> Result<()> {
    let side = std::env::args()
        .nth(1)
        .map_or(Ok(4096), |side| side.parse::<usize>())?;
    let shape = LatticeShape::new(side, side);
    let mut builder = life::builder();
    builder.grid(shape, |index| life::Square {
        alive: (index as u32).wrapping_mul(0x9e37_79b1) >> 30 == 0,
    });
    let mut world = builder.open(7)?;
    world.run(20)?;
    let steps = 500;
    let started = Instant::now();
    world.run(steps)?;
    let elapsed = started.elapsed().as_secs_f64();
    bad_econ_diagnostics::Throughput {
        device: &world.device.name,
        workgroup: world.device.workgroup(),
        workload: "life",
        rows: shape.rows(),
        milliseconds: &[elapsed * 1000.0 / f64::from(steps)],
    }
    .record()?;
    let squares = world.entities::<life::Square>()?;
    let alive = squares.iter().filter(|square| square.alive).count();
    println!(
        "{side}x{side}: {:.1} steps/s, {:.2} billion squares/s, {alive} alive",
        f64::from(steps) / elapsed,
        f64::from(steps) * shape.rows() as f64 / elapsed / 1e9,
    );
    Ok(())
}
