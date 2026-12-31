mod network;
mod selectivity;
#[doc(hidden)]
pub use selectivity::Selectivity;
#[doc(hidden)]
pub mod vector;
pub use network::{Network, Path};
mod frame;
pub use frame::Frame;
mod projection;
pub mod query;
pub mod search;
pub use bad_econ_macros::projection;
pub use projection::{ChangedRow, Delta, PendingProjection, Projection, decode};

use crate::{system::Purpose, table::Table};
use cubecl::prelude::*;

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

pub mod prelude {
    pub use super::{
        backend::{bad_econ_compute, cubecl},
        filled,
    };
    pub use crate::{calculation, value};
    pub use cubecl::prelude::{Array as Scratch, *};
}

#[cube]
pub fn filled<T: Numeric>(value: T, #[comptime] count: usize) -> Array<T> {
    let mut values = Array::<T>::new(count);
    for index in 0..count {
        values[index] = value;
    }
    values
}

#[cube]
pub fn deadline(day: u32, delay: u32, faults: &mut crate::fault::Faults) -> u32 {
    let due = day + delay + 1u32;
    faults.raise(
        comptime!(crate::fault::FaultId::of::<crate::fault::ArithmeticOverflow>()),
        due <= day,
    );
    due
}

pub trait Entity: Table + Sized {
    const VISIBILITY: Option<&'static str> = None;
    fn store(self, rows: &mut Self::Mirror, index: usize);
    fn load(rows: &Self::Mirror, index: usize) -> Self;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Scheduled<T> {
    pub due: u32,
    pub payload: T,
}

pub struct Chance;

impl Purpose for Chance {
    const NAME: &'static str = "chance";
}

#[cfg(test)]
mod tests;
