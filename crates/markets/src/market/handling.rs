use super::exchange;
use crate::*;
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
            economy.actors.kind(seller).bits() == good,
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

#[cube]
pub fn room(economy: &EconomyView<'_>, seller: u32) -> Ticks {
    select(
        pricing::merchant(&economy.ledger, seller),
        exchange::capacity(&economy.ledger, seller),
        ticks(u32::MAX, u32::MAX),
    )
}

#[cube]
pub fn handled(economy: &EconomyView<'_>, seller: u32, good: u32, goods: u32) -> Ticks {
    let room = native(exchange::capacity(&economy.ledger, seller));
    let all = Load::together(economy, seller, goods);
    let own = Load::of(economy, seller, good);
    let share = if all.stock <= room {
        own.stock
    } else if all.expected >= room {
        room * own.expected / max(all.expected, 1u64)
    } else {
        own.expected
            + (room - all.expected) * (own.stock - own.expected)
                / max(all.stock - all.expected, 1u64)
    };
    ticks(u32::cast_from(share), u32::cast_from(share >> 32u64))
}
