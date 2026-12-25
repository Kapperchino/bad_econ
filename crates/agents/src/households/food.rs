use crate::*;
use bad_econ_domain::food::{FoodIncome, FoodPolicy};
use bad_econ_world::tables::ActorView;

const BAKING_FLOUR_UNITS: u32 = 25;
const BAKING_BREAD_UNITS: u32 = 64;

#[derive(CubeType)]
pub(crate) struct ConvertedFood {
    pub quantity: Ticks,
    pub remainder: u32,
}

#[derive(CubeType)]
pub struct BreadDemand {
    pub gross_income: Ticks,
    pub expected_income: Ticks,
    pub daily_savings: Ticks,
    pub minimum: u32,
    pub members: u32,
    pub price: u32,
}

#[derive(CubeType)]
pub struct HouseholdRation {
    desired: u32,
    nutrition: u32,
}

#[cube]
impl HouseholdRation {
    pub fn of(household: &ActorView) -> Self {
        HouseholdRation {
            desired: household.food_need().extract(LOW_WORD),
            nutrition: household.nutrition_need().extract(LOW_WORD),
        }
    }

    pub fn shopping_days(config: &EconomyConfig) -> u32 {
        2 * config.coverage
    }

    pub fn minimum(&self) -> u32 {
        select(self.nutrition > 0, self.nutrition, self.desired)
    }

    pub fn reserve(&self, config: &EconomyConfig) -> u32 {
        match comptime!(config.food.income) {
            FoodIncome::PurchasingPower => self.minimum(),
            FoodIncome::Nominal => self.desired,
        }
    }

    pub fn purchase(&self, config: &EconomyConfig, parameters: &EconomyParameters) -> u32 {
        select(
            comptime!(config.food.income == FoodIncome::PurchasingPower)
                && parameters.early_round(),
            self.minimum(),
            self.desired,
        )
    }

    pub fn consumption_reserve(&self, config: &EconomyConfig) -> Ticks {
        times32(self.nutrition, Self::shopping_days(config) - 1)
    }
}

#[derive(CubeType)]
pub struct HomeKitchen {
    flour_units: u32,
    bread_units: u32,
    remainder: u32,
}

#[cube]
impl HomeKitchen {
    pub fn available(config: &EconomyConfig, household: &ActorView) -> bool {
        comptime!(config.home_production == HomeProduction::Available)
            && household.land_plots().extract(LOW_WORD) > 0
    }

    pub fn budget_days(config: &EconomyConfig, household: &ActorView, day: u32) -> u32 {
        let seasonal = HomeKitchen::available(config, household) && config.home.seasonal();
        select(
            seasonal,
            max(
                90,
                farming::CropCalendar::new(config).on(day).days_to_harvest(),
            ),
            90,
        )
    }

    pub fn flour_capacity(config: &EconomyConfig, household: &ActorView, days: u32) -> Ticks {
        let budget = household.household_budget().extract(LOW_WORD);
        let paid = household.hours().extract(LOW_WORD);
        times32(
            (max(budget, paid) - paid) / max(config.home.baking_minutes, 1),
            days,
        )
    }

    pub fn of(config: &EconomyConfig, household: &ActorView) -> Self {
        let calibrated = config.food.wheat_kg_per_hectare > 0;
        HomeKitchen {
            flour_units: select(calibrated, BAKING_FLOUR_UNITS, 1u32),
            bread_units: select(calibrated, BAKING_BREAD_UNITS, 1u32),
            remainder: household.baking_remainder().extract(LOW_WORD),
        }
    }

    pub fn flour_for_bread(&self, control: &mut [u32], bread: Ticks) -> Ticks {
        let missing = positive(
            times(bread, self.flour_units).record(control),
            ticks(self.remainder, 0),
        );
        divide_up(missing, self.bread_units, control)
    }

    fn scaled_bread(&self, flour: Ticks) -> CheckedTicks {
        let scaled = times(flour, self.bread_units);
        let mut total = plus(scaled.value, ticks(self.remainder, 0));
        total.faults.insert(scaled.faults);
        total
    }

    pub fn bread_from_flour(&self, flour: Ticks) -> Ticks {
        divide(self.scaled_bread(flour).value, self.flour_units)
    }

    pub(crate) fn bake(&self, control: &mut [u32], flour: Ticks) -> ConvertedFood {
        let total = self.scaled_bread(flour).record(control);
        let quantity = divide(total, self.flour_units);
        ConvertedFood {
            quantity,
            remainder: minus(total, times(quantity, self.flour_units).record(control))
                .extract(LOW_WORD),
        }
    }
}

#[cube]
impl BreadDemand {
    pub fn target(&self, config: &EconomyConfig) -> u32 {
        let portion = self.members * config.household_need;
        let desired = match comptime!(config.food.income) {
            FoodIncome::PurchasingPower => self.affordable(portion),
            FoodIncome::Nominal => portion * self.portions(config),
        };
        config.food.rationed(desired, self.minimum)
    }

    fn affordable(&self, portion: u32) -> u32 {
        let income = native(
            plus(
                divide(self.expected_income, POLICY_SCALE),
                self.daily_savings,
            )
            .value,
        );
        let loaves = quotient(quotient(income, 5) * 4, u64::cast_from(max(self.price, 1)));
        max(
            max(self.minimum, portion),
            u32::cast_from(min(
                loaves,
                u64::cast_from(portion * comptime!(FoodPolicy::MAXIMUM_PORTIONS)),
            )),
        )
    }

    fn portions(&self, config: &EconomyConfig) -> u32 {
        let earners = match comptime!(config.household_members) {
            HouseholdMembers::Multiple => max(self.members, 1),
            HouseholdMembers::Single => u32::new(1),
        };
        let salary = quotient(native(self.gross_income), u64::cast_from(earners));
        select(
            salary >= u64::cast_from(config.food.rich_salary),
            10u32,
            select(
                salary >= u64::cast_from(config.food.medium_salary),
                2u32,
                1u32,
            ),
        )
    }
}
