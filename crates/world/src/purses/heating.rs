use super::cohorts::{Adjustment, BANDS, portion};
use crate::tables::{Band, PurseRow, PurseView};
use bad_econ_compute::storage::words::{narrowed, native, quotient};
use bad_econ_core::table::At;
use cubecl::prelude::*;

#[cube]
fn missing(purse: &PurseView, rank: u32, target: u64) -> u64 {
    let at = At::<Band>::new(rank);
    let wanted = target * u64::cast_from(purse.people(at));
    let heat = native(purse.wood(at)) + 2 * native(purse.coal(at));
    wanted - min(wanted, heat)
}

#[cube]
pub(super) fn gather(purse: &mut PurseRow, gathered: u64, target: u64, people: u64) {
    let each = quotient(gathered, people);
    let mut covered = 0u64;
    let mut equal_shares = true;
    for rank in 0..comptime!(BANDS) {
        let members = u64::cast_from(purse.people(At::<Band>::new(rank)));
        let due = missing(&purse.view(), rank, target);
        let base = each * members;
        equal_shares = equal_shares && due >= base && due <= base + members;
        covered += due;
    }
    if equal_shares && gathered == covered {
        for rank in 0..comptime!(BANDS) {
            let at = At::<Band>::new(rank);
            let held = native(purse.wood(at));
            let share = missing(&purse.view(), rank, target);
            purse.set_wood(at, narrowed(held + share));
        }
    }
}

#[derive(CubeType)]
pub struct Heating {
    pub comfort: u64,
    pub minimum: u64,
    pub days: u32,
}

#[derive(CubeType)]
pub struct Fire {
    pub coal: u64,
    pub wood: u64,
    pub served: u64,
}

#[cube]
impl Heating {
    pub(super) fn burn(&self, coal: u64, wood: u64, members: u32) -> Fire {
        let people = u64::cast_from(max(members, 1));
        let reserve = self.minimum * u64::cast_from(self.days);
        let available = min(coal, self.comfort + reserve) * 2 + min(wood, self.comfort + reserve);
        let need = min(
            self.comfort,
            max(self.minimum, available - min(available, reserve)),
        );
        let pairs = min(coal, quotient(need, 2 * people) * people);
        let remaining = need - pairs * 2;
        let logs = min(wood, remaining);
        let unmet = remaining - logs;
        let homes = min(unmet, people);
        let extra = min(coal - pairs, max(homes, (unmet + 1) >> 1u64));
        let heat = min(extra, homes) + min(extra, unmet - homes);
        Fire {
            coal: pairs + extra,
            wood: logs,
            served: min(need, pairs * 2 + logs + heat),
        }
    }

    pub(super) fn serve(&self, purse: &mut PurseRow, coal: u64, wood: u64) -> Fire {
        let mut members = 0u32;
        let mut held_coal = 0u64;
        let mut held_wood = 0u64;
        for rank in 0..comptime!(BANDS) {
            let at = At::<Band>::new(rank);
            members += purse.people(at);
            held_coal += native(purse.coal(at));
            held_wood += native(purse.wood(at));
        }
        let mut coal_share = Adjustment::new(held_coal, coal, members);
        let mut wood_share = Adjustment::new(held_wood, wood, members);
        let mut seen = 0u32;
        let mut total = Fire {
            coal: 0u64,
            wood: 0u64,
            served: 0u64,
        };
        for rank in 0..comptime!(BANDS) {
            let at = At::<Band>::new(rank);
            let people = purse.people(at);
            let own_coal = coal_share.next(native(purse.coal(at)), people);
            let own_wood = wood_share.next(native(purse.wood(at)), people);
            let home = Heating {
                comfort: portion(self.comfort, seen + people, members)
                    - portion(self.comfort, seen, members),
                minimum: portion(self.minimum, seen + people, members)
                    - portion(self.minimum, seen, members),
                days: self.days,
            };
            let used = home.burn(own_coal, own_wood, people);
            seen += people;
            purse.set_coal(at, narrowed(own_coal - used.coal));
            purse.set_wood(at, narrowed(own_wood - used.wood));
            purse.set_warmed(at, u32::cast_from(used.served));
            total.coal += used.coal;
            total.wood += used.wood;
            total.served += used.served;
        }
        if members == 0 {
            let used = self.burn(coal, wood, 1);
            total.coal = used.coal;
            total.wood = used.wood;
            total.served = used.served;
        }
        total
    }
}
