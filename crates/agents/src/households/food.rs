use crate::*;
use bad_econ_domain::food::{FoodIncome, FoodPolicy};
use bad_econ_world::{purses::Fortune, tables::ActorView};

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
    pub fortune: Fortune,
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

    pub fn served(&self, config: &EconomyConfig, bread: Ticks, fortune: &Fortune) -> Ticks {
        let days = Self::shopping_days(config);
        let alone = maximum(
            ticks(self.nutrition, 0),
            positive(bread, times32(self.nutrition, days - 1)),
        );
        #[comptime]
        match &fortune.spread {
            ComptimeOption::Some(_) => select(
                fortune.is_alone(),
                alone,
                ticks(self.nutrition + self.well_stocked(days, bread, fortune), 0),
            ),
            ComptimeOption::None => alone,
        }
    }

    pub fn stocked_members(
        &self,
        config: &EconomyConfig,
        bread: Ticks,
        fortune: &Fortune,
        people: u32,
    ) -> u32 {
        let hearty = min(self.desired - min(self.desired, self.nutrition), people);
        let restocked = fortune.by_chance(people - hearty, 1, config.coverage + 1);
        let usual = u64::cast_from(self.desired)
            * u64::cast_from(2 * Self::shopping_days(config) - config.coverage);
        u32::cast_from(quotient(
            u64::cast_from(hearty + restocked) * min(2 * native(bread), usual),
            max(usual, 1u64),
        ))
    }

    fn well_stocked(&self, days: u32, bread: Ticks, fortune: &Fortune) -> u32 {
        let wanted = self.desired - min(self.desired, self.nutrition);
        let fullest = 8 * native(bread);
        let emptiest = 4 * native(bread);
        let enough = u64::cast_from(3 * (days + 1)) * u64::cast_from(self.desired);
        let above = min(fullest - min(fullest, enough), fullest - emptiest);
        let odds = quotient(
            above * u64::cast_from(POLICY_SCALE),
            max(fullest - emptiest, 1u64),
        );
        fortune.by_chance(wanted, u32::cast_from(odds), POLICY_SCALE)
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
            FoodIncome::PurchasingPower => max(portion, self.affordable(config)),
            FoodIncome::Nominal => portion * self.portions(config),
        };
        config.food.rationed(desired, self.minimum)
    }

    fn affordable(&self, config: &EconomyConfig) -> u32 {
        let income = native(
            plus(
                divide(self.expected_income, POLICY_SCALE),
                self.daily_savings,
            )
            .value,
        );
        let loaves = self.fortune.daily_units(
            quotient(income, 5) * 4,
            self.price,
            config.household_need,
            config.household_need * comptime!(FoodPolicy::MAXIMUM_PORTIONS),
        );
        max(self.minimum, u32::cast_from(loaves))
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

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_core::{system, world::Version};
    use bad_econ_domain::{
        Detail, Economy, Experiment, Field, GroupTarget, PURSE_WORDS, Scenario, State,
    };
    use bad_econ_world::{
        configuration::Configured,
        purses::Means,
        stock::each_good,
        tables::{Actor, ActorRow},
        world::{Opening, World},
    };

    const PRICE: u64 = 300;

    #[derive(Clone, Copy)]
    struct Diners {
        people: u32,
        broke: u32,
        savings: u32,
        income: u64,
        wanted: u64,
        bread: u64,
    }

    impl Diners {
        const TEN: Self = Self {
            people: 10,
            broke: 0,
            savings: 0,
            income: 0,
            wanted: 0,
            bread: 0,
        };

        fn sit(&self, state: &mut State, row: usize) {
            let savers = self.people - self.broke;
            let cash = savers * self.savings;
            let height = (f64::from(self.savings).sqrt() * 65_536.0) as u32;
            state.purses[row * PURSE_WORDS..][..PURSE_WORDS]
                .iter_mut()
                .zip(
                    [self.broke, savers, cash, 0, height]
                        .into_iter()
                        .chain(std::iter::repeat(0)),
                )
                .for_each(|(word, value)| *word = value);
            [
                (Field::LandPlots, 0),
                (Field::LivingMembers, u64::from(self.people)),
                (Field::Cash, u64::from(cash)),
                (Field::FoodPrice, PRICE),
                (Field::IncomeForecast, self.income * u64::from(POLICY_SCALE)),
                (Field::FoodNeed, self.wanted),
                (Field::NutritionNeed, u64::from(self.people)),
                (Field::Bread, self.bread),
            ]
            .into_iter()
            .for_each(|(field, value)| state.set(field, row, value));
        }
    }

    #[system(over = Actor)]
    fn plan_meals(mut group: ActorRow, config: EconomyConfig, means: Means) {
        let household = group.view();
        let members = household.living_members().extract(LOW_WORD);
        let target = BreadDemand {
            gross_income: zero(),
            daily_savings: divide(household.cash(), 90),
            expected_income: household.income_forecast(),
            minimum: members,
            members,
            price: household.food_price().extract(LOW_WORD),
            fortune: means.look(&household),
        }
        .target(&config);
        group.set_food_need(ticks(target, 0));
    }

    #[system(over = Actor)]
    fn serve_meals(mut group: ActorRow, config: EconomyConfig, means: Means) {
        let household = group.view();
        let bread = household.inventory(each_good(good_word(Good::Bread)));
        let served =
            HouseholdRation::of(&household).served(&config, bread, &means.look(&household));
        group.set_consumed(served);
    }

    fn dining(groups: &[Diners]) -> Result<(World, State)> {
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        groups
            .iter()
            .enumerate()
            .for_each(|(row, group)| group.sit(&mut state, row));
        let device = device(64)?;
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        };
        Ok((World::new(&device, opening)?, state))
    }

    #[test]
    fn only_members_who_can_afford_two_loaves_want_a_second_on_gpu() -> Result<()> {
        let savers = |broke, savings| Diners {
            broke,
            savings,
            ..Diners::TEN
        };
        let alone = |savings| Diners {
            people: 1,
            savings,
            ..Diners::TEN
        };
        let groups = [
            (savers(6, 90_000), 14),
            (savers(0, 45_000), 10),
            (
                Diners {
                    income: 4_000,
                    ..savers(5, 9_000)
                },
                15,
            ),
            (savers(10, 0), 10),
            (alone(67_500), 2),
            (alone(67_000), 1),
        ];
        let (world, mut state) = dining(&groups.map(|(group, _)| group))?;
        world.play().run(plan_meals);
        state.values = world.ledger(Version::Live)?;
        let planned = std::array::from_fn(|row| state.get(Field::FoodNeed, row));
        assert_eq!(planned, groups.map(|(_, wanted)| wanted));
        Ok(())
    }

    #[test]
    fn second_loaves_come_from_the_bread_of_those_who_want_them_on_gpu() -> Result<()> {
        const PEOPLE: u32 = 10_000;
        const WANTED: u64 = 12_000;
        const ROUNDING: u64 = 20;
        let crowd = |bread| Diners {
            people: PEOPLE,
            savings: 100,
            wanted: WANTED,
            bread,
            ..Diners::TEN
        };
        let alone = |bread| Diners {
            people: 1,
            savings: 100,
            wanted: 2,
            bread,
            ..Diners::TEN
        };
        let groups = [
            (crowd(12 * WANTED), 12_000, 0),
            (crowd(9 * WANTED), 11_833, ROUNDING),
            (crowd(6 * WANTED), 10_750, ROUNDING),
            (crowd(4 * WANTED), 10_000, 0),
            (alone(12), 1, 0),
            (alone(13), 2, 0),
        ];
        let (world, mut state) = dining(&groups.map(|(group, _, _)| group))?;
        world.play().run(serve_meals);
        state.values = world.ledger(Version::Live)?;
        groups
            .iter()
            .enumerate()
            .for_each(|(row, &(_, expected, rounding))| {
                let served = state.get(Field::Consumed, row);
                assert!(
                    served.abs_diff(expected) <= rounding,
                    "group {row}: {served} against {expected}"
                );
            });
        Ok(())
    }
}
