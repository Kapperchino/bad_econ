use crate::{Ticks, proven};
use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    words::{bounded_product_ratio, equal, lt, maximum, minus, plus, ticks, zero},
};
use cubecl::prelude::*;

#[cube]
pub fn checked_add(a: Ticks, b: Ticks, control: &mut [u32]) -> Ticks {
    plus(a, b).record(control)
}

#[cube]
pub fn checked_sub(
    a: Ticks,
    b: Ticks,
    control: &mut [u32],
    #[comptime] fault: FaultFlags,
) -> Ticks {
    if lt(a, b) {
        KernelFaults::new(comptime!(fault)).record(control);
    }
    minus(a, b)
}

#[cube]
pub fn funded(available: Ticks, due: Ticks) -> Ticks {
    select(lt(available, due), zero(), due)
}

#[derive(CubeType)]
pub struct Funding {
    pub paid: Ticks,
    pub remaining: Ticks,
}

#[proven(
    available == result.remaining + result.paid,
    result.paid <= available,
    result.paid <= claim,
    result.remaining <= available
)]
pub fn cover(available: Ticks, claim: Ticks) -> Funding {
    let paid = funded(available, claim);
    let remaining = minus(available, paid);
    Funding { paid, remaining }
}

#[cube]
pub fn prefix(weight: Ticks, amount: Ticks, total: Ticks) -> Ticks {
    let denominator = maximum(total, ticks(1, 0));
    if equal(weight, denominator) {
        amount
    } else {
        bounded_product_ratio(weight, amount, denominator)
    }
}

#[derive(CubeType)]
pub struct Allocation {
    pub before: Ticks,
    pub through: Ticks,
    pub share: Ticks,
}

#[proven(
    result.before + result.share == result.through,
    result.before <= result.through,
    result.through <= amount,
    result.share <= amount
)]
pub fn allocate(first: Ticks, last: Ticks, amount: Ticks, total: Ticks) -> Allocation {
    let end = minimum(last, total);
    let start = minimum(first, end);
    let before = prefix(start, amount, total);
    let through = prefix(end, amount, total);
    let share = minus(through, before);
    Allocation {
        before,
        through,
        share,
    }
}
