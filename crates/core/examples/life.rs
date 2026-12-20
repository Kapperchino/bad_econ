use anyhow::Result;
use bad_econ_core::prelude::*;
use std::time::Instant;

#[table]
pub struct Square {
    alive: bool,
}

#[system(over = Square)]
fn live(mut square: SquareRow, squares: Squares) {
    let mut neighbours = 0u32;
    for other in squares.around(square.id()) {
        neighbours += u32::cast_from(squares.at(other).alive());
    }
    square.set_alive(neighbours == 3 || (neighbours == 2 && square.alive()));
}

fn main() -> Result<()> {
    let side = std::env::args()
        .nth(1)
        .map_or(Ok(4096), |side| side.parse::<usize>())?;
    let shape = LatticeShape::new(side, side);
    let mut builder = WorldBuilder::default();
    builder
        .lattice::<Square>(shape, |squares, row| {
            squares.set_alive(row, (row as u32).wrapping_mul(0x9e37_79b1) >> 30 == 0);
        })
        .step(live);
    let mut world = builder.open(7)?;
    world.run(20)?;
    let steps = 500;
    let started = Instant::now();
    world.run(steps)?;
    let elapsed = started.elapsed().as_secs_f64();
    let squares = world.read::<Square>()?;
    let alive = (0..shape.rows()).filter(|&row| squares.alive(row)).count();
    println!(
        "{side}x{side}: {:.1} steps/s, {:.2} billion squares/s, {alive} alive",
        f64::from(steps) / elapsed,
        f64::from(steps) * shape.rows() as f64 / elapsed / 1e9,
    );
    Ok(())
}
