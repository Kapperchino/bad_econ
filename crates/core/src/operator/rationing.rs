use super::clearing::{Side, Sorted};
use super::segments::{SegmentBuffers, Segments};
use crate::{Ticks, stream::FieldSpan};
use bad_econ_compute::{
    Device,
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    storage::words::{bounded_product_ratio, equal, minimum, minus, positive, zero},
    system::{ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sharing {
    InTurn,
    ProRata,
    CheapestFirst,
}

#[derive(Clone, Copy, Debug)]
pub struct Rationing {
    pub side: Side,
    pub against: Side,
    pub tier: Option<FieldSpan>,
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
    #[cube(comptime)]
    tier: Option<FieldSpan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TierEnd {
    First,
    Past,
}

#[derive(CubeType)]
struct TierProbe {
    side: Segments,
    group: u32,
    price: u32,
    #[cube(comptime)]
    price_field: FieldSpan,
    #[cube(comptime)]
    end: TierEnd,
}

#[cube]
impl SortedProbe for TierProbe {
    fn precedes(&self, index: u32) -> bool {
        let group = self.side.target(index);
        let price = self.side.word(index, self.price_field);
        let within = match comptime!(self.end) {
            TierEnd::First => price < self.price,
            TierEnd::Past => price <= self.price,
        };
        group < self.group || (group == self.group && within)
    }
}

#[cube]
fn tier_row(
    side: &Segments,
    row: u32,
    #[comptime] price_field: FieldSpan,
    #[comptime] end: TierEnd,
) -> u32 {
    let probe = TierProbe {
        side: side.clone(),
        group: side.target(row),
        price: side.word(row, price_field),
        price_field,
        end,
    };
    partition_point::<TierProbe>(&probe, 0u32, side.count())
}

#[cube]
impl RationInput {
    fn share(&mut self, row: u32) {
        let group = self.side.target(row);
        let mut before = zero();
        let mut through = total(&self.side, group);
        match comptime!(self.tier) {
            Some(price) => {
                before = self
                    .side
                    .start(tier_row(&self.side, row, price, TierEnd::First));
                through = self
                    .side
                    .through(tier_row(&self.side, row, price, TierEnd::Past) - 1);
            }
            None => (),
        }
        let offered = minus(through, before);
        let served = minimum(positive(total(&self.against, group), before), offered);
        if !equal(served, offered) {
            let until = minus(self.side.through(row), before);
            let from = minus(self.side.start(row), before);
            self.side.ration(
                row,
                minus(
                    bounded_product_ratio(until, served, offered),
                    bounded_product_ratio(from, served, offered),
                ),
            );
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
                tier: self.tier,
            },
        );
    }
}
