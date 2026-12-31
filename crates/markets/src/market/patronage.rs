use super::pricing::ProductOrders;
use crate::*;
use bad_econ_domain::codes::word_codes;
use bad_econ_world::tables::RefusalView;

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Visits {
        Quiet = 0 => QUIET_WORD,
        Served = 1 => SERVED_WORD,
        Short = 2,
    }
}

impl Visits {
    pub const KINDS: u32 = 3;
}

#[calculation]
pub fn firms_reached(firms: u32, orders: u32) -> u32 {
    let pairs = (firms as u64) * (orders as u64);
    let ways = max((firms as u64) + (orders as u64), 2u64) - 1;
    quotient(pairs + ways / 2, ways) as u32
}

#[value]
pub struct Patronage {
    pub firms: u32,
    visited: u32,
    short: u32,
}

#[calculation]
impl Patronage {
    pub fn of(firms: u32, orders: &ProductOrders, refusal: &RefusalView) -> Self {
        let refused = refusal.orders;
        let visited = max(firms_reached(firms, refusal.served + refused), 1);
        let short = max(min(firms_reached(firms, refused), visited), 1);
        let visited = select(equal(orders.requested, zero()), 0, visited);
        Patronage {
            firms,
            visited,
            short: select(equal(orders.unfilled, zero()), 0, min(short, visited)),
        }
    }

    pub fn count(&self, visits: Code<Visits>) -> u32 {
        match visits.bits() {
            Visits::QUIET_WORD => self.firms - self.visited,
            Visits::SERVED_WORD => self.visited - self.short,
            _ => self.short,
        }
    }

    pub fn orders(
        &self,
        orders: &ProductOrders,
        visits: Code<Visits>,
        control: &mut [u32],
    ) -> ProductOrders {
        let unfilled = ratio(orders.unfilled, self.firms, max(self.short, 1)).record(control);
        ProductOrders {
            good: orders.good,
            requested: select(visits.is(Visits::Quiet), zero(), orders.requested),
            unfilled: select(visits.is(Visits::Short), unfilled, zero()),
        }
    }
}
