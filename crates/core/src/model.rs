use crate::{system::Purpose, table::Table};

pub use crate::{
    model,
    table::{LatticeShape, Vec2, Vec3},
    world::WorldBuilder,
};
pub use anyhow::Result;

#[doc(hidden)]
pub mod backend {
    pub use bad_econ_compute;
    pub use cubecl;
}

pub trait Entity: Table + Sized {
    fn store(self, rows: &mut Self::Mirror, index: usize);
    fn load(rows: &Self::Mirror, index: usize) -> Self;
}

pub struct Chance;

impl Purpose for Chance {
    const NAME: &'static str = "chance";
}

#[cfg(test)]
mod tests;
