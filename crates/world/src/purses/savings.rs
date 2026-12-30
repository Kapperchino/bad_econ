use super::{
    HOUSEHOLD_CASH, Savers,
    cohorts::{Adjustment, BANDS, Cohort, Cohorts, portion},
    store,
};
use crate::tables::{Band, PurseRow, PurseView, purse};
use bad_econ_compute::{
    gpu::random::mix,
    storage::words::{Ticks, narrowed, native, quotient_up},
};
use bad_econ_core::{
    groups::{Layer, Parted, Split, Spread},
    table::{At, Reads},
};
use bad_econ_domain::HOUSEHOLD_BANDS;
use cubecl::prelude::*;

const _: () = assert!(BANDS <= u32::BITS);

#[derive(CubeType)]
pub struct SavingsPlan {
    pub stock: Ticks,
    pub target: Ticks,
    pub goal: Ticks,
}

#[derive(CubeType)]
pub(super) struct Orders {
    pub savers: Savers,
    claims: Array<u64>,
    threshold: u64,
}

#[cube]
impl SavingsPlan {
    pub(super) fn orders<A>(
        &self,
        purse: &PurseView<A>,
        cash: &Spread,
        price: u64,
        lot: u32,
    ) -> Orders
    where
        A: Reads<purse::bread> + 'static,
    {
        let people = cash.members();
        let goal = quotient_up(native(self.goal), u64::cast_from(max(people, 1)));
        let unit = max(price, 1u64);
        let threshold = goal + unit;
        let mut held = 0u64;
        for rank in 0..comptime!(BANDS) {
            held += native(purse.bread(At::<Band>::new(rank)));
        }
        let mut meals = Adjustment::new(held, native(self.stock), people);
        let mut claims = Array::<u64>::new(comptime!(HOUSEHOLD_BANDS));
        let mut seen = 0u32;
        let mut savers = Savers::empty();
        for rank in 0..cash.bands() {
            let money = cash.band(rank);
            let bread = meals.next(native(purse.bread(At::<Band>::new(rank))), money.members);
            let due = portion(native(self.target), seen + money.members, people)
                - portion(native(self.target), seen, people);
            seen += money.members;
            let mut claim = 0u64;
            savers.stocked_bands |= u32::cast_from(bread >= due) << rank;
            if bread >= due && money.amount >= threshold {
                claim = savers.include(&money, goal, unit, mix(lot + rank));
            }
            claims[rank as usize] = claim;
        }
        Orders {
            savers,
            claims,
            threshold,
        }
    }
}

#[cube]
impl Orders {
    pub(super) fn settle(
        &self,
        purse: &mut PurseRow,
        cash: &Spread,
        good: u32,
        units: u32,
        price: u64,
        lot: u32,
    ) {
        let total = native(self.savers.units);
        let members = u64::cast_from(self.savers.members);
        let supplied = min(u64::cast_from(units), total);
        let first = min(supplied, members);
        let mut ordinary = Split::new(narrowed(first), narrowed(members));
        let mut extra = Split::new(narrowed(supplied - first), narrowed(total - members));
        let mut settled = Spread::empty(comptime!(HOUSEHOLD_CASH));
        let mut buyers = Cohorts::empty();
        for rank in 0..cash.bands() {
            let money = cash.band(rank);
            if money.members > 0 {
                let band = Cohort::at(&purse.view(), rank);
                let claim = self.claims[rank as usize];
                let mut split = Parted {
                    poorer: money,
                    richer: Layer::empty(),
                };
                if claim > 0 {
                    split = money.part(
                        self.threshold,
                        mix(lot + rank),
                        comptime!(HOUSEHOLD_CASH.shape),
                    );
                }
                let eligible = min(claim, u64::cast_from(split.richer.members));
                let bought = native(ordinary.next(narrowed(eligible)))
                    + native(extra.next(narrowed(claim - eligible)));
                let mut waiting = band;
                let mut unspent = money;
                if bought > 0 {
                    unspent = split.poorer;
                    waiting = band.part(unspent.members);
                }
                buyers.admit(&mut settled, &unspent, &waiting);
                if bought > 0 {
                    buyers.restock(
                        &mut settled,
                        &split.richer,
                        &band.without(&waiting),
                        good,
                        u32::cast_from(bought),
                        price,
                    );
                }
            }
        }
        store(purse, &settled);
        buyers.store(purse);
    }
}
