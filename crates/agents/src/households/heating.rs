use crate::households::food;
use crate::*;
use bad_econ_domain::food::FoodIncome;

#[derive(CubeType)]
pub struct HeatingDemand {
    household: u32,
    comfort: u32,
    freezing: u32,
}

#[cube]
impl HeatingDemand {
    pub fn new(ledger: &Ledger<'_>, household: u32) -> Self {
        let config = ledger.config;
        HeatingDemand {
            household,
            comfort: ledger.number(Field::HeatingNeed, household),
            freezing: ledger.number(Field::LivingMembers, household)
                * (max(config.heating_per_person, 2) - 2),
        }
    }

    pub fn reserve(&self, ledger: &Ledger<'_>, control: &mut [u32], good: u32) -> Ticks {
        self.stock_target(ledger, control, good, self.comfort)
    }

    pub fn purchase_target(
        &self,
        ledger: &Ledger<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        good: u32,
    ) -> Ticks {
        let config = ledger.config;
        let need = select(
            comptime!(config.food.income == FoodIncome::PurchasingPower)
                && parameters.early_round(),
            self.freezing,
            self.comfort,
        );
        self.stock_target(ledger, control, good, need)
    }

    fn stock_target(
        &self,
        ledger: &Ledger<'_>,
        control: &mut [u32],
        good: u32,
        need: u32,
    ) -> Ticks {
        let household = self.household;
        let config = ledger.config;
        let coal = good == good_word(Good::Coal);
        let other = select(coal, good_word(Good::Wood), good_word(Good::Coal));
        let units = select(coal, 2u32, 1u32);
        let other_units = select(coal, 1u32, 2u32);
        let other_stock = ledger.stock_with_transit(other, household).record(control);
        let target = times32(need, food::HouseholdRation::shopping_days(config));
        let remaining = positive(
            target,
            times(minimum(other_stock, target), other_units).record(control),
        );
        divide_up(remaining, units, control)
    }

    pub fn serve(&self, ledger: &mut Ledger<'_>, control: &mut [u32]) {
        let household = self.household;
        let config = ledger.config;
        let mut need = self.comfort;
        if comptime!(config.food.income == FoodIncome::PurchasingPower) {
            let freezing = self.freezing;
            let reserve = times32(freezing, food::HouseholdRation::shopping_days(config) - 1);
            let limit = plus(reserve, ticks(need, 0)).record(control);
            let coal = minimum(
                ledger.good_value(GoodAccount::Inventory, good_word(Good::Coal), household),
                limit,
            );
            let wood = minimum(
                ledger.good_value(GoodAccount::Inventory, good_word(Good::Wood), household),
                limit,
            );
            let available = plus(times(coal, 2).record(control), wood).record(control);
            need = minimum(
                ticks(need, 0),
                maximum(ticks(freezing, 0), positive(available, reserve)),
            )
            .extract(LOW_WORD);
        }
        let mut served = 0u32;
        if need > 0 {
            let coal_stock =
                ledger.good_value(GoodAccount::Inventory, good_word(Good::Coal), household);
            let wood_stock =
                ledger.good_value(GoodAccount::Inventory, good_word(Good::Wood), household);
            let coal = minimum(coal_stock, ticks(need / 2, 0));
            let remaining = need - coal.extract(LOW_WORD) * 2;
            let wood = minimum(wood_stock, ticks(remaining, 0));
            let unmet = remaining - wood.extract(LOW_WORD);
            let additional = minimum(minus(coal_stock, coal), ticks(unmet.div_ceil(2), 0));
            let burned_coal = plus(coal, additional).record(control);
            ledger.set_good(
                GoodAccount::Inventory,
                good_word(Good::Coal),
                household,
                minus(coal_stock, burned_coal),
            );
            ledger.set_good(
                GoodAccount::Inventory,
                good_word(Good::Wood),
                household,
                minus(wood_stock, wood),
            );
            ledger.increase_good(
                control,
                GoodAccount::Consumption,
                good_word(Good::Coal),
                household,
                burned_coal,
            );
            ledger.increase_good(
                control,
                GoodAccount::Consumption,
                good_word(Good::Wood),
                household,
                wood,
            );
            served = min(
                need,
                burned_coal.extract(LOW_WORD) * 2 + wood.extract(LOW_WORD),
            );
        }
        ledger.set_number(Field::HeatingServed, household, served);
    }
}
