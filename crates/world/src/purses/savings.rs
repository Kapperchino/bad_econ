use super::{
    HOUSEHOLD_CASH, Savers,
    cohorts::{Adjustment, BANDS, Cohort, Cohorts, portion},
};
use crate::tables::{Band, PurseRow, PurseView, purse};
use bad_econ_core::model::prelude::*;
use bad_econ_core::{
    gpu::random::mix,
    storage::words::{Ticks, native, quotient_up},
};
use bad_econ_core::{
    groups::{Layer, Parted, Spread},
    table::{At, Reads},
};
use bad_econ_domain::HOUSEHOLD_BANDS;

const _: () = assert!(BANDS <= u32::BITS);

#[value]
pub struct SavingsPlan {
    pub stock: Ticks,
    pub target: Ticks,
    pub goal: Ticks,
}

#[value]
pub(super) struct Orders {
    pub savers: Savers,
    claims: Scratch<u64>,
    threshold: u64,
}

#[calculation]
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
        let goal = quotient_up(native(self.goal), max(people, 1) as u64);
        let unit = max(price, 1u64);
        let threshold = goal + unit;
        let mut held = 0u64;
        for rank in 0..const { BANDS } {
            held += native(purse.bread[At::<Band>::new(rank)]);
        }
        let mut meals = Adjustment::new(held, native(self.stock), people);
        let mut claims = Scratch::<u64>::new(const { HOUSEHOLD_BANDS });
        let mut savers = Savers::empty();
        let bands = (0u32..cash.bands()).scan(|rank| cash.band(rank).members as u64);
        for (rank, before) in bands {
            let seen = before as u32;
            let money = cash.band(rank);
            let bread = meals.next(native(purse.bread[At::<Band>::new(rank)]), money.members);
            let due = portion(native(self.target), seen + money.members, people)
                - portion(native(self.target), seen, people);
            let mut claim = 0u64;
            savers.stocked_bands |= ((bread >= due) as u32) << rank;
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

#[value]
struct Claim {
    rank: u32,
    money: Layer,
    split: Parted,
    eligible: u64,
    extra: u64,
}

#[calculation]
impl Orders {
    fn purchase(&self, cash: &Spread, lot: u32, rank: u32) -> Claim {
        let money = cash.band(rank);
        let amount = self.claims[rank as usize];
        let mut split = Parted {
            poorer: money,
            richer: Layer::empty(),
        };
        if amount > 0 && money.members > 0 {
            split = money.part(
                self.threshold,
                mix(lot + rank),
                const { HOUSEHOLD_CASH.shape },
            );
        }
        let eligible = min(amount, split.richer.members as u64);
        Claim {
            rank,
            money,
            split,
            eligible,
            extra: amount - eligible,
        }
    }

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
        let members = self.savers.members as u64;
        let supplied = min(units as u64, total);
        let first = min(supplied, members);
        let purchases = (0u32..cash.bands())
            .map(|rank| self.purchase(cash, lot, rank))
            .allocate(first, members, |claim| claim.eligible)
            .allocate(supplied - first, total - members, |claim, _| claim.extra);
        let mut settled = Spread::empty(const { HOUSEHOLD_CASH });
        let mut buyers = Cohorts::empty();
        for (claim, ordinary, extra) in purchases {
            if claim.money.members > 0 {
                let band = Cohort::at(&purse.view(), claim.rank);
                let bought = ordinary + extra;
                let mut waiting = band;
                let mut unspent = claim.money;
                if bought > 0 {
                    unspent = claim.split.poorer;
                    waiting = band.part(unspent.members);
                }
                buyers.admit(&mut settled, &unspent, &waiting);
                if bought > 0 {
                    buyers.restock(
                        &mut settled,
                        &claim.split.richer,
                        &band.without(&waiting),
                        good,
                        bought as u32,
                        price,
                    );
                }
            }
        }
        buyers.settle(purse, &settled);
    }
}
