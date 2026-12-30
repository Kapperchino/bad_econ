use anyhow::Result;
use bad_econ_compute::storage::words::{divide, minus, native};
use bad_econ_core::prelude::*;

pub struct Water;
pub struct Surface;
pub struct Aquifer;

impl Quantity for Water {
    const NAME: &'static str = "water";
}

impl Metric for Surface {
    const NAME: &'static str = "surface";
}

impl Metric for Aquifer {
    const NAME: &'static str = "aquifer";
}

#[table]
pub struct Soil {
    #[opening]
    #[policy(Conserved<Water>)]
    #[policy(Observed<Surface>)]
    surface: Ticks,
    #[opening]
    #[policy(Conserved<Water>)]
    #[policy(Observed<Aquifer>)]
    aquifer: Ticks,
}

#[system(over = Soil)]
fn absorb(mut cell: SoilRow) {
    if native(cell.surface()) >= 8u64 {
        let initial = cell.surface();
        let mut remaining = initial;
        for _ in 0..24u32 {
            remaining = minus(remaining, divide(remaining, 8u32));
        }
        cell.set_surface(remaining);
        cell.add_aquifer(minus(initial, remaining));
    }
}

fn main() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Soil>(4_097, |soil, row| {
            if row.is_multiple_of(17) {
                soil.set_surface(row, 512 + row as u64);
            }
        })
        .step(absorb);
    let mut world = builder.open(7)?;
    for _ in 0..4 {
        let report = world.advance()?;
        let surface = report.metrics[Surface::NAME];
        let aquifer = report.metrics[Aquifer::NAME];
        println!("Day {}   surface {surface}   aquifer {aquifer}", report.day);
    }
    Ok(())
}
