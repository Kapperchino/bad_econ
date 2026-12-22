use super::{
    eligibility::{Marketplace, Trader},
    exchange,
};
use crate::*;
use bad_econ_core::operator::Opening;
use bad_econ_world::{business::merchant, stock::each_good};

#[derive(CubeType, Clone, Copy)]
struct Load {
    expected: u64,
    stock: u64,
}

#[cube]
impl Load {
    fn of(profiles: &Profiles<Reading>, seller: &Trader, good: u32) -> Load {
        let firm = &seller.actor;
        let stock = native(firm.inventory(each_good(good)));
        let daily = select(
            profiles.at(Ref::beside(firm.id())).kind().bits() == good,
            firm.demand(),
            seller.retail.retail_demand(each_good(good)),
        );
        Load {
            expected: min(max(native(daily), 1u64), stock),
            stock,
        }
    }

    fn together(profiles: &Profiles<Reading>, seller: &Trader, goods: u32) -> Load {
        let mut load = Load {
            expected: 0u64,
            stock: 0u64,
        };
        for index in 0..comptime!(Good::COUNT as u32) {
            let good = index + 1;
            if (goods >> good) & 1 == 1 {
                let one = Load::of(profiles, seller, good);
                load.expected += one.expected;
                load.stock += one.stock;
            }
        }
        load
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Counter {
    Shop,
    Warehouse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Start {
    Now,
    Later,
}

impl Start {
    pub fn of(tier: u32) -> Self {
        match tier {
            0 => Self::Now,
            _ => Self::Later,
        }
    }
}

#[cube]
pub fn opening(
    market: &Marketplace<'_>,
    seller: &Trader,
    good: u32,
    goods: u32,
    available: Ticks,
    #[comptime] counter: Counter,
    #[comptime] start: Start,
) -> Opening {
    let mut capacity = u64::MAX.runtime();
    let mut expected = native(available);
    let mut offered = native(available);
    if merchant(&seller.actor) {
        let own = Load::of(market.profiles, seller, good);
        capacity = native(exchange::capacity(
            market.config,
            &seller.actor,
            &seller.retail,
        ));
        expected = match comptime!(counter) {
            Counter::Shop => min(expected, own.expected),
            Counter::Warehouse => 0u64.runtime(),
        };
        offered = min(
            offered,
            shared(market.profiles, seller, goods, &own, capacity),
        );
    }
    Opening {
        capacity: wide(capacity),
        stock: available,
        expected: wide(expected),
        offered: match comptime!(start) {
            Start::Now => wide(offered),
            Start::Later => zero(),
        },
    }
}

#[cube]
fn shared(profiles: &Profiles<Reading>, seller: &Trader, goods: u32, own: &Load, room: u64) -> u64 {
    let all = Load::together(profiles, seller, goods);
    if all.stock <= room {
        own.stock
    } else if all.expected >= room {
        room * own.expected / max(all.expected, 1u64)
    } else {
        own.expected
            + (room - all.expected) * (own.stock - own.expected)
                / max(all.stock - all.expected, 1u64)
    }
}

#[cube]
fn wide(amount: u64) -> Ticks {
    ticks(u32::cast_from(amount), u32::cast_from(amount >> 32u64))
}
