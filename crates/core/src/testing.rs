use crate::{
    play::Play,
    system::System,
    table::Table,
    world::{TableStore, World},
};
use anyhow::Result;
use bad_econ_compute::Device;
pub use bad_econ_compute::testing::device;

pub fn run_cases<T: Table, C>(
    device: &Device,
    cases: impl IntoIterator<Item = C, IntoIter: ExactSizeIterator>,
    fill: impl Fn(&mut T::Mirror, usize, C),
    rule: impl System,
) -> Result<T::Mirror> {
    let cases = TableStore::filled::<T, T::Mirror, C>(device, cases, fill);
    let world = World::holding(device, [cases]);
    Play::new(&world).run(rule);
    world.read::<T>()
}
