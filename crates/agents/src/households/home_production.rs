use crate::public::earner::private_wages;
use crate::*;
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

#[cube]
fn seed_required(control: &mut [u32], work: Ticks, minutes: u32) -> Ticks {
    divide_up(work, minutes * comptime!(SEED_RETURN), control)
}

#[cube]
pub fn seed_reserve(config: &EconomyConfig, household: &ActorView, control: &mut [u32]) -> Ticks {
    let plots = household.land_plots().extract(LOW_WORD);
    let minutes = config.home.cultivation_minutes;
    let annual = times32(plots, config.home.annual_yield_per_plot * minutes);
    positive(
        seed_required(control, annual, minutes),
        seed_required(control, household.crop_work(), minutes),
    )
}

#[cube]
pub fn wages_earned(household: &ActorView) -> Ticks {
    plus(private_wages(household), household.public_pay()).value
}

#[cube]
fn works_land(household: &ActorView) -> bool {
    household.land_plots().extract(LOW_WORD) > 0
        && !equal(
            household.inventory(each_good(good_word(Good::Tools))),
            zero(),
        )
}

#[derive(CubeType)]
pub struct PaidWork {
    pub earnings: Ticks,
    pub minutes: u32,
}

#[cube]
impl PaidWork {
    pub fn of(household: &ActorView, control: &mut [u32]) -> Self {
        PaidWork {
            earnings: plus(wages_earned(household), household.cartage_income()).record(control),
            minutes: household.hours().extract(LOW_WORD)
                + household.cartage_minutes().extract(LOW_WORD)
                + household.medical_minutes().extract(LOW_WORD),
        }
    }
}

#[derive(CubeType)]
struct GrainReview {
    earnings: Ticks,
    minutes: Ticks,
    sales: Ticks,
}

#[cube]
impl GrainReview {
    fn observe(household: &ActorView, control: &mut [u32]) -> Self {
        let work = PaidWork::of(household, control);
        GrainReview {
            earnings: plus(household.grain_review_earnings(), work.earnings).record(control),
            minutes: plus(household.grain_review_minutes(), ticks(work.minutes, 0)).record(control),
            sales: plus(household.grain_review_sales(), household.grain_sales()).record(control),
        }
    }
    fn markdown_floor(&self, config: &EconomyConfig) -> u32 {
        let minutes = native(self.minutes);
        let earnings = native(self.earnings);
        let denominator = max(minutes * comptime!(u64::from(SEED_RETURN - 1)), 1);
        let cultivation = u64::cast_from(config.home.cultivation_minutes * comptime!(SEED_RETURN));
        let whole = min(
            earnings / denominator,
            u64::cast_from(comptime!(PRICE_LIMIT)),
        );
        let remainder = (earnings % denominator) * cultivation;
        let cost = whole * cultivation
            + remainder / denominator
            + u64::cast_from(!remainder.is_multiple_of(denominator));
        let floor = u32::cast_from(min(cost, u64::cast_from(comptime!(PRICE_LIMIT))));
        select(
            minutes == 0,
            config.minimum_price,
            max(config.minimum_price, floor),
        )
    }
}

#[cube]
fn daily_meals(household: &ActorView) -> u32 {
    max(
        household.food_need().extract(LOW_WORD),
        household.nutrition_need().extract(LOW_WORD),
    )
}

#[derive(CubeType)]
pub struct HomeFarm {
    day: u32,
    date: farming::CropDay,
}

#[cube]
fn quote_step(config: &EconomyConfig, quote: u32) -> u32 {
    max(
        ceildiv(
            quote * config.price_response,
            comptime!(QUOTE_STEPS) * POLICY_SCALE,
        ),
        1,
    )
}

#[cube]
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
        control: &mut [u32],
    ) -> Ticks {
        let kitchen = food::HomeKitchen::of(config, household);
        let bread = stock_with_transit(household, good_word(Good::Bread)).record(control);
        let missing = positive(target, bread);
        let flour = minimum(
            missing,
            stock_with_transit(household, good_word(Good::Flour)).record(control),
        );
        let loaves = positive(missing, kitchen.bread_from_flour(flour));
        let quote = max(household.grain_quote().extract(LOW_WORD), 1);
        let cost = times(loaves, household.food_price().extract(LOW_WORD)).record(control);
        let available = household.cash();
        CheckedTicks::ceiling_ratio(positive(cost, available), 1, quote).record(control)
    }

    fn grain_to_fund_orders(
        &self,
        config: &EconomyConfig,
        household: &ActorView,
        control: &mut [u32],
    ) -> Ticks {
        let meals = times32(
            household.nutrition_need().extract(LOW_WORD),
            food::HouseholdRation::shopping_days(config) + 1,
        );
        let meals = times(meals, 2).record(control);
        self.grain_to_fund_meals(config, household, meals, control)
    }

    fn distress_quote(
        &self,
        config: &EconomyConfig,
        household: &ActorView,
        quote: u32,
        floor: u32,
        control: &mut [u32],
    ) -> u32 {
        let offered = positive(
            household.inventory(each_good(good_word(Good::Grain))),
            household.grain_reserve(),
        );
        let stranded = equal(household.grain_sales(), zero())
            && !equal(offered, zero())
            && !equal(
                self.grain_to_fund_orders(config, household, control),
                zero(),
            );
        let cut = quote_step(config, quote);
        let lowest = min(quote, max(floor, 1));
        select(stranded, max(quote, cut + lowest) - cut, quote)
    }

    pub fn open_grain_quote(&self, config: &EconomyConfig, household: &mut ActorRow) {
        let quote = household.grain_quote().extract(LOW_WORD);
        if quote == 0 {
            household.set_grain_quote(ticks(config.home.grain_price, 0));
        }
    }

    pub fn reserve_grain(
        &self,
        config: &EconomyConfig,
        household: &mut ActorRow,
        control: &mut [u32],
    ) {
        let seed = seed_reserve(config, &household.view(), control);
        let reserve = if comptime!(config.food.income == FoodIncome::PurchasingPower) {
            let stock = household.inventory(each_good(good_word(Good::Grain)));
            let daily_lot =
                CheckedTicks::ceiling_ratio(positive(stock, seed), 1, self.date.days_to_harvest())
                    .record(control);
            let food_budget = self.grain_to_fund_orders(config, &household.view(), control);
            maximum(seed, positive(stock, maximum(daily_lot, food_budget)))
        } else {
            seed
        };
        household.set_grain_reserve(reserve);
    }

    pub fn close_grain_sales(
        &self,
        config: &EconomyConfig,
        household: &mut ActorRow,
        control: &mut [u32],
    ) {
        let actor = household.id().row();
        let sales = household.grain_sales();
        let previous = household.expected_grain_sales();
        let forecast = plus(
            ratio(previous, comptime!(REVIEW_DAYS - 1), comptime!(REVIEW_DAYS)).record(control),
            ratio(sales, 365, comptime!(REVIEW_DAYS)).record(control),
        )
        .record(control);
        household.set_expected_grain_sales(forecast);
        let quote = household.grain_quote().extract(LOW_WORD);
        let scheduled = self.day % comptime!(REVIEW_DAYS)
            == comptime!(REVIEW_DAYS - 1) - actor % comptime!(REVIEW_DAYS);
        let review = GrainReview::observe(&household.view(), control);
        household.set_grain_review_earnings(select(scheduled, zero(), review.earnings));
        household.set_grain_review_minutes(select(scheduled, zero(), review.minutes));
        household.set_grain_review_sales(select(scheduled, zero(), review.sales));
        if scheduled && config.price_response > 0 && quote > 0 {
            let grain = each_good(good_word(Good::Grain));
            let surplus = positive(
                household.inventory(grain),
                seed_reserve(config, &household.view(), control),
            );
            let days = self.date.days_to_harvest();
            let expected = ratio(forecast, days, 365).record(control);
            let for_sale = minimum(
                surplus,
                self.grain_to_fund_meals(
                    config,
                    &household.view(),
                    times32(daily_meals(&household.view()), days),
                    control,
                ),
            );
            let step = quote_step(config, quote);
            let offered = positive(household.inventory(grain), household.grain_reserve());
            let floor = min(quote, review.markdown_floor(config));
            let cheaper = max(quote, step + floor) - step;
            let dearer = min(quote + step, comptime!(PRICE_LIMIT));
            let sold = !equal(review.sales, zero());
            let next = select(
                lt(expected, for_sale) && !equal(offered, zero()) && !sold,
                cheaper,
                select(lt(surplus, expected) && sold, dearer, quote),
            );
            household.set_grain_quote(ticks(next, 0));
        }
        if comptime!(config.food.income == FoodIncome::PurchasingPower) && !scheduled && quote > 0 {
            let quote = household.grain_quote().extract(LOW_WORD);
            let floor = review.markdown_floor(config);
            let next = self.distress_quote(config, &household.view(), quote, floor, control);
            household.set_grain_quote(ticks(next, 0));
        }
    }

    fn cultivate(
        &self,
        config: &EconomyConfig,
        household: &mut ActorRow,
        plots: u32,
        time: u32,
        control: &mut [u32],
    ) -> u32 {
        let minutes = config.home.cultivation_minutes;
        let standing = household.crop_work();
        let annual = times32(plots, config.home.annual_yield_per_plot);
        let grain = household.inventory(each_good(good_word(Good::Grain)));
        let paid_minutes = household.hours().extract(LOW_WORD)
            + household.home_minutes().extract(LOW_WORD)
            + household.medical_minutes().extract(LOW_WORD);
        let wage = divide(wages_earned(&household.view()), max(paid_minutes, 1));
        let price = household.grain_quote().extract(LOW_WORD);
        let profitable = paid_minutes == 0
            || !lt(
                times32(price, comptime!(SEED_RETURN - 1)),
                times(wage, minutes * comptime!(SEED_RETURN)).record(control),
            );
        let sales = household.expected_grain_sales();
        let horizon = self.date.days_to_harvest() + 365;
        let demand = maximum(
            self.grain_to_fund_meals(
                config,
                &household.view(),
                times32(daily_meals(&household.view()), horizon),
                control,
            ),
            select(
                profitable,
                ratio(maximum(sales, ticks(plots, 0)), horizon, 365).record(control),
                zero(),
            ),
        );
        let seeded = times(annual, minutes).record(control);
        let seed = seed_required(control, seeded, minutes);
        let sown_seed = seed_required(control, standing, minutes);
        let needed = positive(
            plus(demand, seed).record(control),
            plus(grain, sown_seed).record(control),
        );
        let target = minimum(
            annual,
            ratio(needed, comptime!(SEED_RETURN), comptime!(SEED_RETURN - 1)).record(control),
        );
        let seed_funded_work = times(
            plus(sown_seed, minimum(grain, seed)).record(control),
            minutes * comptime!(SEED_RETURN),
        )
        .record(control);
        let remaining = positive(
            minimum(times(target, minutes).record(control), seed_funded_work),
            standing,
        );
        let pace = ceildiv(
            config.home.annual_yield_per_plot * minutes,
            max(self.date.growing_days, 1),
        );
        let work = minimum(minimum(ticks(time, 0), times32(plots, pace)), remaining);
        let planted = plus(standing, work).record(control);
        let spent = minus(seed_required(control, planted, minutes), sown_seed);
        household.set_crop_work(planted);
        use_input(household, good_word(Good::Grain), grain, spent);
        work.extract(LOW_WORD)
    }

    fn harvest(
        &self,
        config: &EconomyConfig,
        household: &mut ActorRow,
        plots: u32,
        control: &mut [u32],
    ) {
        let crop = household.crop_work();
        let yield_ticks = minimum(
            divide(crop, max(config.home.cultivation_minutes, 1)),
            times32(plots, config.home.annual_yield_per_plot),
        );
        produce_at_home(household, good_word(Good::Grain), yield_ticks);
        let carried = household.inventory(each_good(good_word(Good::Fodder)));
        use_input(household, good_word(Good::Fodder), carried, carried);
        let fodder =
            times(yield_ticks, comptime!(WheatHusbandry::FODDER_PER_WHEAT)).record(control);
        produce_at_home(household, good_word(Good::Fodder), fodder);
        household.set_crop_work(minus(
            crop,
            times(yield_ticks, config.home.cultivation_minutes).record(control),
        ));
        household.set_harvest_year(ticks(self.date.year, 0));
    }

    fn bake_bread(
        &self,
        config: &EconomyConfig,
        household: &mut ActorRow,
        time: u32,
        control: &mut [u32],
    ) -> u32 {
        let surplus_days = comptime!(match config.economy {
            Economy::Agrarian => 2u32,
            Economy::Industrial => 0u32,
        });
        let target = ticks(
            household.food_need().extract(LOW_WORD)
                * (food::HouseholdRation::shopping_days(config) + 1 + surplus_days),
            0,
        );
        let flour_at = each_good(good_word(Good::Flour));
        let bread_needed = positive(
            target,
            household.inventory(each_good(good_word(Good::Bread))),
        );
        let kitchen = food::HomeKitchen::of(config, &household.view());
        let baked = minimum(
            minimum(
                kitchen.flour_for_bread(control, bread_needed),
                household.inventory(flour_at),
            ),
            ticks(time / max(config.home.baking_minutes, 1), 0),
        );
        let bread_output = kitchen.bake(control, baked);
        household.set_baking_remainder(ticks(bread_output.remainder, 0));
        let left = time - baked.extract(LOW_WORD) * config.home.baking_minutes;
        let flour = household.inventory(flour_at);
        use_input(household, good_word(Good::Flour), flour, baked);
        produce_at_home(household, good_word(Good::Bread), bread_output.quantity);
        left
    }

    fn gather_firewood(
        &self,
        config: &EconomyConfig,
        household: &mut ActorRow,
        time: u32,
        control: &mut [u32],
    ) -> u32 {
        let wood = stock_with_transit(&household.view(), good_word(Good::Wood)).record(control);
        let needed = positive(
            crate::households::HeatingDemand::of(config, &household.view()).reserve(
                config,
                &household.view(),
                good_word(Good::Wood),
                control,
            ),
            wood,
        );
        let minutes = comptime!(HouseholdProduction::FIREWOOD_MINUTES);
        let gathered = select(
            works_land(&household.view()),
            minimum(needed, ticks(time / minutes, 0)),
            zero(),
        );
        produce_at_home(household, good_word(Good::Wood), gathered);
        time - gathered.extract(LOW_WORD) * minutes
    }

    pub fn produce(&self, config: &EconomyConfig, household: &mut ActorRow, control: &mut [u32]) {
        let spare = SpareTime::of(&household.view());
        let mut time = spare.minutes();
        if works_land(&household.view()) {
            let plots = household.land_plots().extract(LOW_WORD);
            if self.date.cultivating() {
                time -= self.cultivate(config, household, plots, time, control);
            }
            if self.date.harvesting()
                && household.harvest_year().extract(LOW_WORD) != self.date.year
            {
                self.harvest(config, household, plots, control);
            }
        }
        time = self.bake_bread(config, household, time, control);
        time = self.gather_firewood(config, household, time, control);
        spare.keep(household, time);
    }
}

#[derive(CubeType)]
pub struct SpareTime {
    paid_hours: u32,
    home_hours: u32,
}

#[cube]
impl SpareTime {
    pub fn of(household: &ActorView) -> SpareTime {
        SpareTime {
            paid_hours: household.time().extract(LOW_WORD),
            home_hours: household.home_time().extract(LOW_WORD),
        }
    }

    pub fn minutes(&self) -> u32 {
        self.paid_hours + self.home_hours
    }

    pub fn keep(&self, household: &mut ActorRow, left: u32) {
        let worked = household.home_minutes().extract(LOW_WORD);
        household.set_home_minutes(ticks(worked + self.minutes() - left, 0));
        household.set_time(ticks(min(left, self.paid_hours), 0));
        household.set_home_time(ticks(max(left, self.paid_hours) - self.paid_hours, 0));
    }
}

#[cube]
pub fn adjust_bread_quote(config: &EconomyConfig, household: &mut ActorRow, control: &mut [u32]) {
    let reserve = ticks(
        household.food_need().extract(LOW_WORD)
            * (food::HouseholdRation::shopping_days(config) + 1),
        0,
    );
    let excess = positive(
        household.inventory(each_good(good_word(Good::Bread))),
        reserve,
    );
    let sales = household.sales();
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
    quote.adjust(config, household, multiplier, control);
}
