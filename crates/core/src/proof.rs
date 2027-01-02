use crate::{Ticks, proven};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    words::{
        bounded_product_ratio, divide, equal, lt, maximum, minus, native, plus, quotient, ticks,
        zero,
    },
};

#[device_fn]
pub fn capped(available: Ticks) -> u32 {
    u32::cast_from(min(native(available), u64::cast_from(u32::MAX)))
}

#[device_fn]
pub fn capacity(resource: Ticks, rate: u32) -> u32 {
    capped(divide(resource, rate))
}

#[device_fn]
pub fn wide_capacity(resource: Ticks, rate: Ticks) -> u32 {
    let available = quotient(native(resource), native(rate));
    u32::cast_from(min(available, u64::cast_from(u32::MAX)))
}

#[device_fn]
pub fn least(first: u32, second: u32) -> u32 {
    min(first, second)
}

#[device_fn]
pub fn checked_add(a: Ticks, b: Ticks, control: &mut [u32]) -> Ticks {
    plus(a, b).record(control)
}

#[device_fn]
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

#[device_fn]
pub fn funded(available: Ticks, due: Ticks) -> Ticks {
    select(lt(available, due), zero(), due)
}

#[derive(KernelType)]
pub struct Reservation {
    pub count: u32,
    pub cost: Ticks,
    pub work: Ticks,
    pub cash_left: Ticks,
    pub slots_left: Ticks,
}

#[proven(
    result.count <= requested,
    result.count <= slots,
    result.cost <= cash,
    result.slots_left <= slots,
    result.cash_left <= cash,
    result.work == minutes * result.count,
    result.work + result.slots_left * minutes == slots * minutes,
    result.cost == result.work * wage,
    cash == result.cash_left + result.cost,
    slots == result.slots_left + result.count
)]
pub fn reserve_shifts(
    cash: Ticks,
    slots: Ticks,
    requested: u32,
    minutes: u32,
    wage: u32,
) -> Reservation {
    let price = product(minutes, wage);
    let payable = wide_capacity(cash, price);
    let openings = capped(slots);
    let offered = least(requested, payable);
    let count = least(offered, openings);
    let cost = scaled(count, price);
    let work = product(minutes, count);
    let taken = widen(count);
    let cash_left = minus(cash, cost);
    let slots_left = minus(slots, taken);
    Reservation {
        count,
        cost,
        work,
        cash_left,
        slots_left,
    }
}

#[derive(KernelType)]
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

#[device_fn]
pub fn prefix(weight: Ticks, amount: Ticks, total: Ticks) -> Ticks {
    let denominator = maximum(total, ticks(1, 0));
    if equal(weight, denominator) {
        amount
    } else {
        bounded_product_ratio(weight, amount, denominator)
    }
}

#[derive(KernelType)]
pub struct Allocation {
    pub before: Ticks,
    pub through: Ticks,
    pub share: Ticks,
}

#[proven(
    result.before + result.share == result.through,
    result.share <= weight,
    result.through <= total
)]
pub fn advance(counted: Ticks, weight: Ticks, total: Ticks) -> Allocation {
    let before = minimum(counted, total);
    let available = minus(total, before);
    let share = minimum(available, weight);
    let through = plus(before, share);
    Allocation {
        before,
        share,
        through,
    }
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
