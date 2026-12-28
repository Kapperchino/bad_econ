use crate::households::food;
use crate::*;
use bad_econ_domain::food::FoodIncome;
use bad_econ_world::{
    stock::{consume_final, each_good, stock_with_transit},
    tables::{ActorRow, ActorView},
};

#[derive(CubeType)]
pub struct HeatingDemand {
    comfort: u32,
    freezing: u32,
    people: u32,
}

#[cube]
pub fn freezing_need(config: &EconomyConfig, living: u32) -> u32 {
    living * (max(config.heating_per_person, 2) - 2)
}

#[cube]
impl HeatingDemand {
    pub fn of(config: &EconomyConfig, household: &ActorView) -> Self {
        HeatingDemand {
            comfort: household.heating_need().extract(LOW_WORD),
            freezing: freezing_need(config, household.living_members().extract(LOW_WORD)),
            people: 1u32,
        }
    }

    pub fn shared_by(&self, people: u32) -> Self {
        HeatingDemand {
            comfort: self.comfort,
            freezing: self.freezing,
            people,
        }
    }

    pub fn reserve(
        &self,
        config: &EconomyConfig,
        household: &ActorView,
        good: u32,
        control: &mut [u32],
    ) -> Ticks {
        self.stock_target(config, household, good, self.comfort, control)
    }

    pub fn purchase_target(
        &self,
        config: &EconomyConfig,
        parameters: &EconomyParameters,
        household: &ActorView,
        good: u32,
        control: &mut [u32],
    ) -> Ticks {
        let need = select(
            comptime!(config.food.income == FoodIncome::PurchasingPower)
                && parameters.early_round(),
            self.freezing,
            self.comfort,
        );
        self.stock_target(config, household, good, need, control)
    }

    fn stock_target(
        &self,
        config: &EconomyConfig,
        household: &ActorView,
        good: u32,
        need: u32,
        control: &mut [u32],
    ) -> Ticks {
        let coal = good == good_word(Good::Coal);
        let other = select(coal, good_word(Good::Wood), good_word(Good::Coal));
        let units = select(coal, 2u32, 1u32);
        let other_units = select(coal, 1u32, 2u32);
        let other_stock = stock_with_transit(household, other).record(control);
        let target = times32(need, food::HouseholdRation::shopping_days(config));
        let remaining = positive(
            target,
            times(minimum(other_stock, target), other_units).record(control),
        );
        divide_up(remaining, units, control)
    }

    pub fn serve(&self, config: &EconomyConfig, household: &mut ActorRow, control: &mut [u32]) {
        let coal_stock = household.inventory(each_good(good_word(Good::Coal)));
        let wood_stock = household.inventory(each_good(good_word(Good::Wood)));
        let mut need = self.comfort;
        if comptime!(config.food.income == FoodIncome::PurchasingPower) {
            let freezing = self.freezing;
            let reserve = times32(freezing, food::HouseholdRation::shopping_days(config) - 1);
            let limit = plus(reserve, ticks(need, 0)).record(control);
            let coal = minimum(coal_stock, limit);
            let wood = minimum(wood_stock, limit);
            let available = plus(times(coal, 2).record(control), wood).record(control);
            need = minimum(
                ticks(need, 0),
                maximum(ticks(freezing, 0), positive(available, reserve)),
            )
            .extract(LOW_WORD);
        }
        let mut served = 0u32;
        if need > 0 {
            let coal = minimum(coal_stock, ticks(need / self.people / 2 * self.people, 0));
            let remaining = need - coal.extract(LOW_WORD) * 2;
            let wood = minimum(wood_stock, ticks(remaining, 0));
            let unmet = remaining - wood.extract(LOW_WORD);
            let additional = minimum(minus(coal_stock, coal), ticks(unmet.div_ceil(2), 0));
            let burned_coal = plus(coal, additional).record(control);
            consume_final(household, good_word(Good::Coal), coal_stock, burned_coal);
            consume_final(household, good_word(Good::Wood), wood_stock, wood);
            served = min(
                need,
                burned_coal.extract(LOW_WORD) * 2 + wood.extract(LOW_WORD),
            );
        }
        household.set_heating_served(ticks(served, 0));
    }
}
