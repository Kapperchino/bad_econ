use super::{JobRange, OrderScratch, order_slot};
use crate::simulation::economy::*;

pub(in crate::simulation) mod labor;
pub(in crate::simulation) mod payroll;
pub(in crate::simulation) mod quantity;

#[derive(CubeType)]
struct UniformCapacity {
    available: u32,
    overflow: u32,
}

#[cube]
pub(in crate::simulation::economy) fn bounded_capacity(
    balance: Ticks,
    amount: Ticks,
    limit: u32,
) -> u32 {
    let product = times(amount, limit);
    if !product.faults.is_empty() || lt(balance, product.value) {
        let mut low = 0;
        let mut high = limit;
        while low < high {
            let middle = low + ceildiv(high - low, 2);
            let product = times(amount, middle);
            let fits = product.faults.is_empty() && !lt(balance, product.value);
            low = select(fits, middle, low);
            high = select(fits, high, middle - 1);
        }
        low
    } else {
        limit
    }
}

#[cube]
impl UniformCapacity {
    fn limit(&self) -> u32 {
        min(self.available, self.overflow)
    }

    fn decision(&self, prior: KernelEventStatus, preceding: u32) -> UnitDecision {
        let before = min(preceding, self.limit());
        let overflow = before >= self.overflow;
        let mut status = KernelEventStatus::new(comptime!(EventStatus::Rejected));
        if prior.contains(comptime!(EventStatus::Accepted)) && preceding < self.limit() {
            status.set(comptime!(EventStatus::Accepted));
        }
        if overflow || prior.contains(comptime!(EventStatus::Faulted)) {
            status.set(comptime!(EventStatus::Faulted));
        }
        UnitDecision { status, overflow }
    }
}

#[derive(CubeType)]
struct UnitDecision {
    status: KernelEventStatus,
    overflow: bool,
}
