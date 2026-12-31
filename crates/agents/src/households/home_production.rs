use crate::public::earner::private_wages;
use crate::*;
use bad_econ_core::fault;
use bad_econ_domain::{
    Economy,
    enterprise::HouseholdProduction,
    food::{FoodIncome, WheatHusbandry},
};
use bad_econ_world::{
    business::PriceQuote,
    stock::{each_good, produce_at_home, stock_with_transit, use_input},
    tables::{ActorRow, ActorView},
};

const QUOTE_STEPS: u32 = 20;
const SEED_RETURN: u32 = WheatHusbandry::GROSS_PARTS;

#[calculation]
fn seed_required(work: Ticks, minutes: u32) -> Ticks {
    fault::divide_up(work, minutes * const { SEED_RETURN })
}

#[calculation]
pub fn seed_reserve(config: &EconomyConfig, household: &ActorView) -> Ticks {
    let plots = household.land_plots.extract(LOW_WORD);
    let minutes = config.home.cultivation_minutes;
    let annual = times32(plots, config.home.annual_yield_per_plot * minutes);
    positive(
        seed_required(annual, minutes),
        seed_required(household.crop_work, minutes),
    )
}

#[calculation]
pub fn wages_earned(household: &ActorView) -> Ticks {
    plus(private_wages(household), household.public_pay).value
}

#[calculation]
fn works_land(household: &ActorView) -> bool {
    household.land_plots.extract(LOW_WORD) > 0
        && !equal(
            household.inventory[each_good(good_word(Good::Tools))],
            zero(),
        )
}

#[value]
pub struct PaidWork {
    pub earnings: Ticks,
    pub minutes: u32,
}

#[calculation]
impl PaidWork {
    pub fn of(household: &ActorView) -> Self {
        PaidWork {
            earnings: fault::checked(plus(wages_earned(household), household.cartage_income)),
            minutes: household.hours.extract(LOW_WORD)
                + household.cartage_minutes.extract(LOW_WORD)
                + household.medical_minutes.extract(LOW_WORD),
        }
    }
}

#[value]
struct GrainReview {
    earnings: Ticks,
    minutes: Ticks,
    sales: Ticks,
}

#[calculation]
impl GrainReview {
    fn observe(household: &ActorView) -> Self {
        let work = PaidWork::of(household);
        GrainReview {
            earnings: fault::checked(plus(household.grain_review_earnings, work.earnings)),
            minutes: fault::checked(plus(household.grain_review_minutes, ticks(work.minutes, 0))),
            sales: fault::checked(plus(household.grain_review_sales, household.grain_sales)),
        }
    }
    fn markdown_floor(&self, config: &EconomyConfig) -> u32 {
        let minutes = native(self.minutes);
        let earnings = native(self.earnings);
        let denominator = max(minutes * const { u64::from(SEED_RETURN - 1) }, 1);
        let cultivation = (config.home.cultivation_minutes * const { SEED_RETURN }) as u64;
        let whole = min(earnings / denominator, const { PRICE_LIMIT } as u64);
        let remainder = (earnings % denominator) * cultivation;
        let cost = whole * cultivation
            + remainder / denominator
            + ((!remainder.is_multiple_of(denominator)) as u64);
        let floor = min(cost, const { PRICE_LIMIT } as u64) as u32;
        select(
            minutes == 0,
            config.minimum_price,
            max(config.minimum_price, floor),
        )
    }
}

#[calculation]
fn daily_meals(household: &ActorView) -> u32 {
    max(
        household.food_need.extract(LOW_WORD),
        household.nutrition_need.extract(LOW_WORD),
    )
}

#[value]
pub struct HomeFarm {
    day: u32,
    date: farming::CropDay,
}

#[calculation]
fn quote_step(config: &EconomyConfig, quote: u32) -> u32 {
    max(
        ceildiv(
            quote * config.price_response,
            const { QUOTE_STEPS } * POLICY_SCALE,
        ),
        1,
    )
}

#[calculation]
impl HomeFarm {
    pub fn on(config: &EconomyConfig, day: u32) -> Self {
        HomeFarm {
            day,
            date: farming::CropCalendar::new(config).on(day),
        }
    }

    pub fn grain_to_fund_meals(
        &self,
        config: &EconomyConfig,
        household: &ActorView,
        target: Ticks,
    ) -> Ticks {
        let kitchen = food::HomeKitchen::of(config, household);
        let bread = fault::checked(stock_with_transit(household, good_word(Good::Bread)));
        let missing = positive(target, bread);
        let flour = minimum(
            missing,
            fault::checked(stock_with_transit(household, good_word(Good::Flour))),
        );
        let loaves = positive(missing, kitchen.bread_from_flour(flour));
        let quote = max(household.grain_quote.extract(LOW_WORD), 1);
        let cost = fault::checked(times(loaves, household.food_price.extract(LOW_WORD)));
        let available = household.cash;
        fault::checked(CheckedTicks::ceiling_ratio(
            positive(cost, available),
            1,
            quote,
        ))
    }

    fn grain_to_fund_orders(&self, config: &EconomyConfig, household: &ActorView) -> Ticks {
        let meals = times32(
            household.nutrition_need.extract(LOW_WORD),
            food::HouseholdRation::shopping_days(config) + 1,
        );
        let meals = fault::checked(times(meals, 2));
        self.grain_to_fund_meals(config, household, meals)
    }

    fn distress_quote(
        &self,
        config: &EconomyConfig,
        household: &ActorView,
        quote: u32,
        floor: u32,
    ) -> u32 {
        let offered = positive(
            household.inventory[each_good(good_word(Good::Grain))],
            household.grain_reserve,
        );
        let stranded = equal(household.grain_sales, zero())
            && !equal(offered, zero())
            && !equal(self.grain_to_fund_orders(config, household), zero());
        let cut = quote_step(config, quote);
        let lowest = min(quote, max(floor, 1));
        select(stranded, max(quote, cut + lowest) - cut, quote)
    }

    pub fn open_grain_quote(&self, config: &EconomyConfig, household: &mut ActorRow) {
        let quote = household.grain_quote.extract(LOW_WORD);
        if quote == 0 {
            household.grain_quote = ticks(config.home.grain_price, 0);
        }
    }

    pub fn reserve_grain(&self, config: &EconomyConfig, household: &mut ActorRow) {
        let seed = seed_reserve(config, &household.view());
        let reserve = if const { config.food.income == FoodIncome::PurchasingPower } {
            let stock = household.inventory[each_good(good_word(Good::Grain))];
            let daily_lot = fault::checked(CheckedTicks::ceiling_ratio(
                positive(stock, seed),
                1,
                self.date.days_to_harvest(),
            ));
            let food_budget = self.grain_to_fund_orders(config, &household.view());
            maximum(seed, positive(stock, maximum(daily_lot, food_budget)))
        } else {
            seed
        };
        household.grain_reserve = reserve;
    }

    pub fn close_grain_sales(&self, config: &EconomyConfig, household: &mut ActorRow) {
        let actor = household.id().row();
        let sales = household.grain_sales;
        let previous = household.expected_grain_sales;
        let forecast = fault::checked(plus(
            fault::checked(ratio(
                previous,
                const { REVIEW_DAYS - 1 },
                const { REVIEW_DAYS },
            )),
            fault::checked(ratio(sales, 365, const { REVIEW_DAYS })),
        ));
        household.expected_grain_sales = forecast;
        let quote = household.grain_quote.extract(LOW_WORD);
        let scheduled = self.day % const { REVIEW_DAYS }
            == const { REVIEW_DAYS - 1 } - actor % const { REVIEW_DAYS };
        let review = GrainReview::observe(&household.view());
        household.grain_review_earnings = select(scheduled, zero(), review.earnings);
        household.grain_review_minutes = select(scheduled, zero(), review.minutes);
        household.grain_review_sales = select(scheduled, zero(), review.sales);
        if scheduled && config.price_response > 0 && quote > 0 {
            let grain = each_good(good_word(Good::Grain));
            let surplus = positive(
                household.inventory[grain],
                seed_reserve(config, &household.view()),
            );
            let days = self.date.days_to_harvest();
            let expected = fault::checked(ratio(forecast, days, 365));
            let for_sale = minimum(
                surplus,
                self.grain_to_fund_meals(
                    config,
                    &household.view(),
                    times32(daily_meals(&household.view()), days),
                ),
            );
            let step = quote_step(config, quote);
            let offered = positive(household.inventory[grain], household.grain_reserve);
            let floor = min(quote, review.markdown_floor(config));
            let cheaper = max(quote, step + floor) - step;
            let dearer = min(quote + step, const { PRICE_LIMIT });
            let sold = !equal(review.sales, zero());
            let next = select(
                lt(expected, for_sale) && !equal(offered, zero()) && !sold,
                cheaper,
                select(lt(surplus, expected) && sold, dearer, quote),
            );
            household.grain_quote = ticks(next, 0);
        }
        if (const { config.food.income == FoodIncome::PurchasingPower }) && !scheduled && quote > 0
        {
            let quote = household.grain_quote.extract(LOW_WORD);
            let floor = review.markdown_floor(config);
            let next = self.distress_quote(config, &household.view(), quote, floor);
            household.grain_quote = ticks(next, 0);
        }
    }

    fn cultivate(
        &self,
        config: &EconomyConfig,
        household: &mut ActorRow,
        plots: u32,
        time: u32,
    ) -> u32 {
        let minutes = config.home.cultivation_minutes;
        let standing = household.crop_work;
        let annual = times32(plots, config.home.annual_yield_per_plot);
        let grain = household.inventory[each_good(good_word(Good::Grain))];
        let paid_minutes = household.hours.extract(LOW_WORD)
            + household.home_minutes.extract(LOW_WORD)
            + household.medical_minutes.extract(LOW_WORD);
        let wage = divide(wages_earned(&household.view()), max(paid_minutes, 1));
        let price = household.grain_quote.extract(LOW_WORD);
        let profitable = paid_minutes == 0
            || !lt(
                times32(price, const { SEED_RETURN - 1 }),
                fault::checked(times(wage, minutes * const { SEED_RETURN })),
            );
        let sales = household.expected_grain_sales;
        let horizon = self.date.days_to_harvest() + 365;
        let demand = maximum(
            self.grain_to_fund_meals(
                config,
                &household.view(),
                times32(daily_meals(&household.view()), horizon),
            ),
            select(
                profitable,
                fault::checked(ratio(maximum(sales, ticks(plots, 0)), horizon, 365)),
                zero(),
            ),
        );
        let seeded = fault::checked(times(annual, minutes));
        let seed = seed_required(seeded, minutes);
        let sown_seed = seed_required(standing, minutes);
        let needed = positive(
            fault::checked(plus(demand, seed)),
            fault::checked(plus(grain, sown_seed)),
        );
        let target = minimum(
            annual,
            fault::checked(ratio(
                needed,
                const { SEED_RETURN },
                const { SEED_RETURN - 1 },
            )),
        );
        let seed_funded_work = fault::checked(times(
            fault::checked(plus(sown_seed, minimum(grain, seed))),
            minutes * const { SEED_RETURN },
        ));
        let remaining = positive(
            minimum(fault::checked(times(target, minutes)), seed_funded_work),
            standing,
        );
        let pace = ceildiv(
            config.home.annual_yield_per_plot * minutes,
            max(self.date.growing_days, 1),
        );
        let work = minimum(minimum(ticks(time, 0), times32(plots, pace)), remaining);
        let planted = fault::checked(plus(standing, work));
        let spent = minus(seed_required(planted, minutes), sown_seed);
        household.crop_work = planted;
        use_input(household, good_word(Good::Grain), spent);
        work.extract(LOW_WORD)
    }

    fn harvest(&self, config: &EconomyConfig, household: &mut ActorRow, plots: u32) {
        let crop = household.crop_work;
        let yield_ticks = minimum(
            divide(crop, max(config.home.cultivation_minutes, 1)),
            times32(plots, config.home.annual_yield_per_plot),
        );
        produce_at_home(household, good_word(Good::Grain), yield_ticks);
        let carried = household.inventory[each_good(good_word(Good::Fodder))];
        use_input(household, good_word(Good::Fodder), carried);
        let fodder = fault::checked(times(
            yield_ticks,
            const { WheatHusbandry::FODDER_PER_WHEAT },
        ));
        produce_at_home(household, good_word(Good::Fodder), fodder);
        household.crop_work = minus(
            crop,
            fault::checked(times(yield_ticks, config.home.cultivation_minutes)),
        );
        household.harvest_year = ticks(self.date.year, 0);
    }

    fn bake_bread(&self, config: &EconomyConfig, household: &mut ActorRow, time: u32) -> u32 {
        let surplus_days = const {
            match config.economy {
                Economy::Agrarian => 2u32,
                Economy::Industrial => 0u32,
            }
        };
        let target = ticks(
            household.food_need.extract(LOW_WORD)
                * (food::HouseholdRation::shopping_days(config) + 1 + surplus_days),
            0,
        );
        let flour_at = each_good(good_word(Good::Flour));
        let bread_needed = positive(
            target,
            household.inventory[each_good(good_word(Good::Bread))],
        );
        let kitchen = food::HomeKitchen::of(config, &household.view());
        let baked = minimum(
            minimum(
                kitchen.flour_for_bread(bread_needed),
                household.inventory[flour_at],
            ),
            ticks(time / max(config.home.baking_minutes, 1), 0),
        );
        let bread_output = kitchen.bake(baked);
        household.baking_remainder = ticks(bread_output.remainder, 0);
        let left = time - baked.extract(LOW_WORD) * config.home.baking_minutes;
        use_input(household, good_word(Good::Flour), baked);
        produce_at_home(household, good_word(Good::Bread), bread_output.quantity);
        left
    }

    fn gather_firewood(&self, config: &EconomyConfig, household: &mut ActorRow, time: u32) -> u32 {
        let wood = fault::checked(stock_with_transit(&household.view(), good_word(Good::Wood)));
        let needed = positive(
            crate::households::HeatingDemand::of(config, &household.view()).reserve(
                config,
                &household.view(),
                good_word(Good::Wood),
            ),
            wood,
        );
        let minutes = const { HouseholdProduction::FIREWOOD_MINUTES };
        let gathered = select(
            works_land(&household.view()),
            minimum(needed, ticks(time / minutes, 0)),
            zero(),
        );
        produce_at_home(household, good_word(Good::Wood), gathered);
        time - gathered.extract(LOW_WORD) * minutes
    }

    pub fn produce(&self, config: &EconomyConfig, household: &mut ActorRow) {
        let spare = SpareTime::of(&household.view());
        let mut time = spare.minutes();
        if works_land(&household.view()) {
            let plots = household.land_plots.extract(LOW_WORD);
            if self.date.cultivating() {
                time -= self.cultivate(config, household, plots, time);
            }
            if self.date.harvesting() && household.harvest_year.extract(LOW_WORD) != self.date.year
            {
                self.harvest(config, household, plots);
            }
        }
        time = self.bake_bread(config, household, time);
        time = self.gather_firewood(config, household, time);
        spare.keep(household, time);
    }
}

#[value]
pub struct SpareTime {
    paid_hours: u32,
    home_hours: u32,
}

#[calculation]
impl SpareTime {
    pub fn of(household: &ActorView) -> SpareTime {
        SpareTime {
            paid_hours: household.time.extract(LOW_WORD),
            home_hours: household.home_time.extract(LOW_WORD),
        }
    }

    pub fn minutes(&self) -> u32 {
        self.paid_hours + self.home_hours
    }

    pub fn keep(&self, household: &mut ActorRow, left: u32) {
        let worked = household.home_minutes.extract(LOW_WORD);
        household.home_minutes = ticks(worked + self.minutes() - left, 0);
        household.time = ticks(min(left, self.paid_hours), 0);
        household.home_time = ticks(max(left, self.paid_hours) - self.paid_hours, 0);
    }
}

#[calculation]
pub fn adjust_bread_quote(config: &EconomyConfig, household: &mut ActorRow) {
    let reserve = ticks(
        household.food_need.extract(LOW_WORD) * (food::HouseholdRation::shopping_days(config) + 1),
        0,
    );
    let excess = positive(
        household.inventory[each_good(good_word(Good::Bread))],
        reserve,
    );
    let sales = household.sales;
    let multiplier = select(
        lt(excess, sales),
        PRICE_SCALE + PRICE_SCALE / 20,
        select(
            lt(sales, excess),
            PRICE_SCALE - PRICE_SCALE / 20,
            PRICE_SCALE,
        ),
    );
    let quote = PriceQuote::of(&household.view());
    quote.adjust(config, household, multiplier);
}
