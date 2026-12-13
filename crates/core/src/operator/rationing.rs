use super::clearing::{Side, Sorted};
use super::segments::{SegmentBuffers, Segments};
use crate::Ticks;
use bad_econ_compute::{
    Device,
    storage::words::{bounded_product_ratio, equal, minimum, minus, zero},
    system::{ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sharing {
    InTurn,
    ProRata,
}

#[derive(Clone, Copy, Debug)]
pub struct Rationing {
    pub side: Side,
    pub against: Side,
}

#[cube]
fn total(side: &Segments, group: u32) -> Ticks {
    let past = side.past(group);
    let mut total = zero();
    if past > 0 && side.target(max(past, 1) - 1) == group {
        total = side.through(past - 1);
    }
    total
}

#[derive(CubeType, CubeLaunch)]
struct RationInput {
    side: Segments,
    against: Segments,
}

#[cube]
impl RationInput {
    fn share(&mut self, row: u32) {
        let group = self.side.target(row);
        let wanted = total(&self.side, group);
        let served = minimum(total(&self.against, group), wanted);
        if !equal(served, wanted) {
            let until = bounded_product_ratio(self.side.through(row), served, wanted);
            let from = bounded_product_ratio(self.side.start(row), served, wanted);
            self.side.ration(row, minus(until, from));
        }
    }
}

struct RationRows;

#[cube]
impl Kernel for RationRows {
    type Input = RationInput;

    fn execute(mut input: RationInput, space: &Partitioning) {
        let count = input.side.count();
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row < count {
                    input.share(row);
                }
            }
        }
    }
}

impl Rationing {
    pub fn run(&self, device: &Device, side: Sorted<'_>, against: Sorted<'_>) {
        let segments = |sorted: Sorted<'_>, side: Side| {
            SegmentBuffers::new(
                device,
                sorted.counts,
                sorted.rows,
                side.group,
                side.quantity,
            )
        };
        let rationed = segments(side, self.side);
        let limit = segments(against, self.against);
        RationRows::launch_tiled(
            device,
            Tiling::whole(ITEMS, side.rows.capacity, device.workgroup()),
            |_| RationInputLaunch {
                side: rationed.launch(),
                against: limit.launch(),
            },
        );
    }
}
