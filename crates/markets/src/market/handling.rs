use super::exchange;
use crate::*;
use bad_econ_core::operator::Opening;
use bad_econ_domain::RetailAccount;

#[derive(CubeType, Clone, Copy)]
struct Load {
    expected: u64,
    stock: u64,
}

#[cube]
impl Load {
    fn of(economy: &EconomyView<'_>, seller: u32, good: u32) -> Load {
        let ledger = &economy.ledger;
        let stock = native(ledger.good_value(GoodAccount::Inventory, good, seller));
        let daily = select(
            economy.profiles.at(Ref::new(seller)).kind().bits() == good,
            ledger.value(Field::Demand, seller),
            ledger.value_at(
                LedgerField::retail(ledger.config, good, comptime!(RetailAccount::Demand)),
                seller,
            ),
        );
        Load {
            expected: min(max(native(daily), 1u64), stock),
            stock,
        }
    }

    fn together(economy: &EconomyView<'_>, seller: u32, goods: u32) -> Load {
        let mut load = Load {
            expected: 0u64,
            stock: 0u64,
        };
        for index in 0..comptime!(Good::COUNT as u32) {
            let good = index + 1;
            if (goods >> good) & 1 == 1 {
                let one = Load::of(economy, seller, good);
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
    economy: &EconomyView<'_>,
    seller: u32,
    good: u32,
    goods: u32,
    available: Ticks,
    #[comptime] counter: Counter,
    #[comptime] start: Start,
) -> Opening {
    let mut capacity = u64::MAX.runtime();
    let mut expected = native(available);
    let mut offered = native(available);
    if pricing::merchant(&economy.ledger, seller) {
        let own = Load::of(economy, seller, good);
        capacity = native(exchange::capacity(&economy.ledger, seller));
        expected = match comptime!(counter) {
            Counter::Shop => min(expected, own.expected),
            Counter::Warehouse => 0u64.runtime(),
        };
        offered = min(offered, shared(economy, seller, goods, &own, capacity));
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
fn shared(economy: &EconomyView<'_>, seller: u32, goods: u32, own: &Load, room: u64) -> u64 {
    let all = Load::together(economy, seller, goods);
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
