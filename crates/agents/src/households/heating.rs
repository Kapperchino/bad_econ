use crate::households::food;
use crate::*;
use bad_econ_domain::food::FoodIncome;
use bad_econ_world::{
    purses::{Heating, Wallets},
    stock::{consume_final, each_good, stock_with_transit},
    tables::{ActorRow, ActorView},
};

#[derive(CubeType)]
pub struct HeatingDemand {
    comfort: u32,
    freezing: u32,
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

    pub fn purchase_need(&self, config: &EconomyConfig, parameters: &EconomyParameters) -> u32 {
        select(
            comptime!(config.food.income == FoodIncome::PurchasingPower)
                && parameters.early_round(),
            self.freezing,
            self.comfort,
        )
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

    pub fn schedule(&self, config: &EconomyConfig) -> Heating {
        Heating {
            comfort: u64::cast_from(self.comfort),
            minimum: u64::cast_from(select(
                comptime!(config.food.income == FoodIncome::PurchasingPower),
                self.freezing,
                self.comfort,
            )),
            days: food::HouseholdRation::shopping_days(config) - 1,
        }
    }

    pub fn serve(&self, config: &EconomyConfig, household: &mut ActorRow, wallets: &Wallets) {
        let coal = good_word(Good::Coal);
        let wood = good_word(Good::Wood);
        let coal_stock = household.inventory(each_good(coal));
        let wood_stock = household.inventory(each_good(wood));
        let heating = self.schedule(config);
        let used = wallets.heat(household.id().row(), coal_stock, wood_stock, &heating);
        consume_final(household, coal, coal_stock, narrowed(used.coal));
        consume_final(household, wood, wood_stock, narrowed(used.wood));
        household.set_heating_served(narrowed(used.served));
    }
}
