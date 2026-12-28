use super::{
    Fortune, HOUSEHOLD_CASH,
    cohorts::{Adjustment, BANDS, portion},
};
use crate::{
    hardship::{COLD, HUNGER},
    policy::POLICY_SCALE,
    tables::{Band, PurseView, Trial},
};
use bad_econ_compute::{
    gpu::random::mix,
    storage::words::{Ticks, native, quotient, quotient_up},
};
use bad_econ_core::{groups::Spread, table::At};
use bad_econ_domain::TRIALS;
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct FamilyBudget {
    pub food: u32,
    pub price: u32,
    pub rent: Ticks,
    pub bread: Ticks,
    pub income: Ticks,
    pub arrears: Ticks,
    pub days: u32,
}

#[cube]
impl FamilyBudget {
    fn savings(&self, food: u64, rent: u64, bread: u64, income: u64) -> u64 {
        let days = u64::cast_from(max(self.days, 1));
        let purchases = food - min(food, quotient(bread, days));
        let cost = purchases * u64::cast_from(self.price) + rent;
        let daily = quotient(income, u64::cast_from(comptime!(POLICY_SCALE)));
        (cost - min(cost, daily)) * days
    }

    pub fn covered(&self, cash: Ticks) -> bool {
        native(cash)
            >= self.savings(
                u64::cast_from(self.food),
                native(self.rent),
                native(self.bread),
                native(self.income),
            )
    }

    pub(super) fn supported(&self, purse: &PurseView, fortune: &Fortune, cash: &Spread) -> u32 {
        let mut stock = 0u64;
        let mut earnings = 0u64;
        let mut owed = 0u64;
        let mut workers = 0u32;
        for rank in 0..comptime!(BANDS) {
            let at = At::<Band>::new(rank);
            stock += native(purse.bread(at));
            earnings += native(purse.income(at));
            owed += native(purse.arrears(at));
            workers += purse.working(at);
        }
        let people = fortune.people;
        let mut meals = Adjustment::new(stock, native(self.bread), people);
        let mut pay = Adjustment::new(
            earnings,
            native(self.income),
            select(workers > 0, workers, people),
        );
        let mut debt = Adjustment::new(
            owed,
            native(self.arrears),
            select(workers < people, people - workers, people),
        );
        let mut secure = 0u32;
        let mut seen = 0u32;
        for rank in 0..comptime!(BANDS) {
            let money = cash.band(rank);
            if money.members > 0 {
                let at = At::<Band>::new(rank);
                let working = min(purse.working(at), money.members);
                let bread = meals.next(native(purse.bread(at)), money.members);
                let income = pay.next(
                    native(purse.income(at)),
                    select(workers > 0, working, money.members),
                );
                let arrears = debt.next(
                    native(purse.arrears(at)),
                    select(workers < people, money.members - working, money.members),
                );
                let next = seen + money.members;
                let food = u64::cast_from(self.food);
                let rent = native(self.rent);
                let need = self.savings(
                    portion(food, next, people) - portion(food, seen, people),
                    portion(rent, next, people) - portion(rent, seen, people),
                    bread,
                    income,
                );
                let required = quotient_up(need, u64::cast_from(money.members));
                let able = money.reaching(
                    required,
                    mix(fortune.lot + rank),
                    comptime!(HOUSEHOLD_CASH.shape),
                );
                let first = rank * comptime!(TRIALS as u32);
                let hungry = purse.sufferers(At::<Trial>::new(first + comptime!(HUNGER)));
                let cold = purse.sufferers(At::<Trial>::new(first + comptime!(COLD)));
                let exposed = min(money.members, max(hungry, cold));
                let healthy = money.members - exposed;
                let supported = portion(u64::cast_from(able), healthy, money.members);
                secure += select(arrears == 0, u32::cast_from(supported), 0);
                seen = next;
            }
        }
        secure
    }
}
