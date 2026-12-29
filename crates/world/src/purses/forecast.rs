use super::{
    Fortune, HOUSEHOLD_CASH, Heating, Restock, Savers, SavingsPlan,
    cohorts::{Adjustment, BANDS, portion},
    stored,
};
use crate::{
    kinds::good_word,
    stock::each_good,
    tables::{ActorView, Band, PurseView},
};
use bad_econ_compute::{
    gpu::random::mix,
    storage::words::{native, quotient, quotient_up},
};
use bad_econ_core::{
    groups::Layer,
    table::{At, Reading},
};
use bad_econ_domain::Good;
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct FuelPrices {
    pub coal: u64,
    pub wood: u64,
    pub lumps: u64,
    pub logs: u64,
    pub capacity: u64,
    pub clothes: u64,
    pub luxury: u64,
}

#[derive(CubeType, CubeTypeMut)]
pub struct Outlook {
    pub coal: u64,
    pub wood: u64,
    pub burned_coal: u64,
    pub burned_wood: u64,
    pub unmet: u64,
    pub buyers: Savers,
    pub luxury: Savers,
}

#[cube]
impl Outlook {
    fn empty() -> Outlook {
        Outlook {
            coal: 0u64,
            wood: 0u64,
            burned_coal: 0u64,
            burned_wood: 0u64,
            unmet: 0u64,
            buyers: Savers::empty(),
            luxury: Savers::empty(),
        }
    }

    fn include(
        &mut self,
        money: &Layer,
        heating: &Heating,
        prices: &FuelPrices,
        coal: u64,
        wood: u64,
        bread: u64,
        target: u64,
        loaf: u64,
        goal: u64,
        lot: u32,
    ) {
        let people = u64::cast_from(max(money.members, 1));
        let food = target - min(bread, target);
        let meals = select(bread == 0 || food > target / 2, food, 0u64);
        let cash = money.amount - min(meals, quotient(money.amount, loaf)) * loaf;
        let reserve = heating.comfort * (u64::cast_from(heating.days) + 1);
        let heat = 2 * coal + wood;
        let missing = reserve - min(heat, reserve);
        let balance = Layer {
            members: money.members,
            amount: cash,
            height: money.height,
        };
        let mut coal_budget = 0u64;
        let mut wood_budget = 0u64;
        if missing > 0 && cash > 0 {
            coal_budget =
                balance.spendable(max(prices.coal, 1u64), lot, comptime!(HOUSEHOLD_CASH.shape));
            wood_budget =
                balance.spendable(max(prices.wood, 1u64), lot, comptime!(HOUSEHOLD_CASH.shape));
        }
        let wood_available =
            prices.wood > 0 && self.wood < prices.logs && wood_budget >= prices.wood;
        let prefer = self.coal < prices.lumps
            && prices.coal > 0
            && coal_budget >= prices.coal
            && (!wood_available || prices.coal <= prices.wood * 2);
        let price = select(prefer, prices.coal, prices.wood);
        let budget = select(prefer, coal_budget, wood_budget);
        let good = select(prefer, good_word(Good::Coal), good_word(Good::Wood));
        let wanted = Restock::units(good, missing, money.members);
        let stock = select(prefer, prices.lumps - self.coal, prices.logs - self.wood);
        let available = min(stock, prices.capacity - self.coal - self.wood);
        let units = select(
            price > 0,
            min(available, min(wanted, quotient(budget, max(price, 1u64)))),
            0u64,
        );
        let lumps = select(prefer, units, 0u64);
        let logs = units - lumps;
        self.coal += lumps;
        self.wood += logs;
        let fire = heating.burn(coal + lumps, wood + logs, money.members);
        self.burned_coal += fire.coal;
        self.burned_wood += fire.wood;
        self.unmet += heating.comfort - fire.served;
        if bread >= target && money.amount > 0 {
            let protected = goal + quotient_up(units * price, people);
            self.buyers.include(money, protected, prices.clothes, lot);
            self.luxury.include(money, protected, prices.luxury, lot);
        }
    }
}

#[cube]
pub(super) fn single(
    household: &ActorView,
    fortune: &Fortune,
    plan: &SavingsPlan,
    heating: &Heating,
    prices: &FuelPrices,
) -> Outlook {
    let mut result = Outlook::empty();
    let money = Layer {
        members: 1u32,
        amount: fortune.cash,
        height: 0u32,
    };
    result.include(
        &money,
        heating,
        prices,
        native(household.inventory(each_good(good_word(Good::Coal)))),
        native(household.inventory(each_good(good_word(Good::Wood)))),
        native(plan.stock),
        native(plan.target),
        max(native(household.food_price()), 1u64),
        native(plan.goal),
        fortune.lot,
    );
    result
}

#[cube]
pub(super) fn forecast(
    household: &ActorView,
    purse: &PurseView<Reading>,
    fortune: &Fortune,
    plan: &SavingsPlan,
    heating: &Heating,
    prices: &FuelPrices,
) -> Outlook {
    let cash = stored(purse);
    let people = cash.members();
    let goal = quotient_up(native(plan.goal), u64::cast_from(max(people, 1)));
    let mut bread = 0u64;
    let mut coal = 0u64;
    let mut wood = 0u64;
    for rank in 0..comptime!(BANDS) {
        let at = At::<Band>::new(rank);
        bread += native(purse.bread(at));
        coal += native(purse.coal(at));
        wood += native(purse.wood(at));
    }
    let mut meals = Adjustment::new(bread, native(plan.stock), people);
    let mut lumps = Adjustment::new(
        coal,
        native(household.inventory(each_good(good_word(Good::Coal)))),
        people,
    );
    let mut logs = Adjustment::new(
        wood,
        native(household.inventory(each_good(good_word(Good::Wood)))),
        people,
    );
    let mut result = Outlook::empty();
    let mut seen = 0u32;
    for rank in 0..comptime!(BANDS) {
        let at = At::<Band>::new(rank);
        let money = cash.band(rank);
        if money.members > 0 {
            let past = seen + money.members;
            let home = Heating {
                comfort: portion(heating.comfort, past, people)
                    - portion(heating.comfort, seen, people),
                minimum: portion(heating.minimum, past, people)
                    - portion(heating.minimum, seen, people),
                days: heating.days,
            };
            let target = portion(native(plan.target), past, people)
                - portion(native(plan.target), seen, people);
            result.include(
                &money,
                &home,
                prices,
                lumps.next(native(purse.coal(at)), money.members),
                logs.next(native(purse.wood(at)), money.members),
                meals.next(native(purse.bread(at)), money.members),
                target,
                max(native(household.food_price()), 1u64),
                goal,
                mix(fortune.lot + rank),
            );
            seen = past;
        }
    }
    result
}
