use crate::*;
use bad_econ_domain::{
    Economy, RetailAccount,
    enterprise::HouseholdProduction,
    food::{FoodIncome, WheatHusbandry},
};

const SEED_RETURN: u32 = WheatHusbandry::GROSS_PARTS;

#[cube]
fn seed_required(control: &mut [u32], work: Ticks, minutes: u32) -> Ticks {
    divide_up(work, minutes * comptime!(SEED_RETURN), control)
}

#[cube]
pub fn seed_reserve(ledger: &Ledger<'_>, control: &mut [u32], actor: u32) -> Ticks {
    let plots = ledger.number(Field::LandPlots, actor);
    let minutes = ledger.config.home.cultivation_minutes;
    let annual = times32(plots, ledger.config.home.annual_yield_per_plot * minutes);
    positive(
        seed_required(control, annual, minutes),
        seed_required(control, ledger.value(Field::CropWork, actor), minutes),
    )
}

#[cube]
pub fn wages_earned(ledger: &Ledger<'_>, actor: u32) -> Ticks {
    plus(
        positive(
            ledger.value(Field::GrossIncome, actor),
            ledger.value(Field::OpeningGrossIncome, actor),
        ),
        ledger.value(Field::PublicPay, actor),
    )
    .value
}

#[derive(CubeType)]
pub struct PaidWork {
    pub earnings: Ticks,
    pub minutes: u32,
}

#[cube]
impl PaidWork {
    pub fn load(ledger: &Ledger<'_>, control: &mut [u32], actor: u32) -> Self {
        PaidWork {
            earnings: plus(
                wages_earned(ledger, actor),
                ledger.value(Field::CartageIncome, actor),
            )
            .record(control),
            minutes: ledger.number(Field::Hours, actor)
                + ledger.number(Field::CartageMinutes, actor)
                + ledger.number(Field::MedicalMinutes, actor),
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
    fn observe(ledger: &Ledger<'_>, control: &mut [u32], actor: u32) -> Self {
        let work = PaidWork::load(ledger, control, actor);
        GrainReview {
            earnings: plus(
                ledger.value(Field::GrainReviewEarnings, actor),
                work.earnings,
            )
            .record(control),
            minutes: plus(
                ledger.value(Field::GrainReviewMinutes, actor),
                ticks(work.minutes, 0),
            )
            .record(control),
            sales: plus(
                ledger.value(Field::GrainReviewSales, actor),
                ledger.value(Field::GrainSales, actor),
            )
            .record(control),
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

#[derive(CubeType)]
pub struct HouseholdFarm<'a> {
    ledger: Ledger<'a>,
    actor: u32,
    day: u32,
    date: farming::CropDay,
}

#[cube]
impl<'a> HouseholdFarm<'a> {
    pub fn new(ledger: &'a mut Ledger<'_>, actor: u32, day: u32) -> Self {
        let date = farming::CropCalendar::new(ledger.config).on(day);
        HouseholdFarm::<'a> {
            ledger: Ledger::new(&ledger.words, ledger.config),
            actor,
            day,
            date,
        }
    }

    fn output(&mut self, control: &mut [u32], good: u32, amount: Ticks) {
        self.ledger
            .produce_at_home(control, good, self.actor, amount);
    }

    fn daily_meals(&self) -> u32 {
        max(
            self.ledger.number(Field::FoodNeed, self.actor),
            self.ledger.number(Field::NutritionNeed, self.actor),
        )
    }

    pub fn grain_to_fund_meals(&self, control: &mut [u32], target: Ticks) -> Ticks {
        let actor = self.actor;
        let kitchen = food::HomeKitchen::new(&self.ledger, actor);
        let bread = self
            .ledger
            .stock_with_transit(good_word(Good::Bread), actor)
            .record(control);
        let missing = positive(target, bread);
        let flour = minimum(
            missing,
            self.ledger
                .stock_with_transit(good_word(Good::Flour), actor)
                .record(control),
        );
        let loaves = positive(missing, kitchen.bread_from_flour(flour));
        let quote = max(self.ledger.number(Field::GrainQuote, actor), 1);
        let cost = times(loaves, self.ledger.number(Field::FoodPrice, actor)).record(control);
        let available = self.ledger.value(Field::Cash, actor);
        CheckedTicks::ceiling_ratio(positive(cost, available), 1, quote).record(control)
    }

    pub fn open_grain_quote(&mut self) {
        let actor = self.actor;
        let config = self.ledger.config;
        let quote = self.ledger.number(Field::GrainQuote, actor);
        if quote == 0 {
            self.ledger
                .set_number(Field::GrainQuote, actor, config.home.grain_price);
        }
    }

    pub fn quote_fodder(&mut self) {
        let config = self.ledger.config;
        let quote = self.ledger.number(Field::GrainQuote, self.actor);
        self.ledger.set_number_at(
            LedgerField::retail(
                config,
                good_word(Good::Fodder),
                comptime!(RetailAccount::Quote),
            ),
            self.actor,
            farming::fodder_price(quote),
        );
    }

    pub fn reserve_grain(&mut self, control: &mut [u32]) {
        let actor = self.actor;
        let seed = seed_reserve(&self.ledger, control, actor);
        let config = self.ledger.config;
        let reserve = if comptime!(config.food.income == FoodIncome::PurchasingPower) {
            let stock = self.ledger.value(Field::Grain, actor);
            let daily_lot =
                CheckedTicks::ceiling_ratio(positive(stock, seed), 1, self.date.days_to_harvest())
                    .record(control);
            let meals = times32(
                self.ledger.number(Field::NutritionNeed, actor),
                food::HouseholdRation::shopping_days(config) + 1,
            );
            let meals = times(meals, 2).record(control);
            let food_budget = self.grain_to_fund_meals(control, meals);
            maximum(seed, positive(stock, maximum(daily_lot, food_budget)))
        } else {
            seed
        };
        self.ledger.set(Field::GrainReserve, actor, reserve);
    }

    pub fn close_grain_sales(&mut self, control: &mut [u32]) {
        let actor = self.actor;
        let config = self.ledger.config;
        let sales = self.ledger.value(Field::GrainSales, actor);
        let previous = self.ledger.value(Field::ExpectedGrainSales, actor);
        let forecast = plus(
            ratio(previous, comptime!(REVIEW_DAYS - 1), comptime!(REVIEW_DAYS)).record(control),
            ratio(sales, 365, comptime!(REVIEW_DAYS)).record(control),
        )
        .record(control);
        self.ledger.set(Field::ExpectedGrainSales, actor, forecast);
        let quote = self.ledger.number(Field::GrainQuote, actor);
        let scheduled = self.day % comptime!(REVIEW_DAYS)
            == comptime!(REVIEW_DAYS - 1) - actor % comptime!(REVIEW_DAYS);
        let review = GrainReview::observe(&self.ledger, control, actor);
        self.ledger.set(
            Field::GrainReviewEarnings,
            actor,
            select(scheduled, zero(), review.earnings),
        );
        self.ledger.set(
            Field::GrainReviewMinutes,
            actor,
            select(scheduled, zero(), review.minutes),
        );
        self.ledger.set(
            Field::GrainReviewSales,
            actor,
            select(scheduled, zero(), review.sales),
        );
        if scheduled && config.price_response > 0 && quote > 0 {
            let surplus = positive(
                self.ledger.value(Field::Grain, actor),
                seed_reserve(&self.ledger, control, actor),
            );
            let days = self.date.days_to_harvest();
            let expected = ratio(forecast, days, 365).record(control);
            let for_sale = minimum(
                surplus,
                self.grain_to_fund_meals(control, times32(self.daily_meals(), days)),
            );
            let step = max(ceildiv(quote * config.price_response, 20 * POLICY_SCALE), 1);
            let offered = positive(
                self.ledger.value(Field::Grain, actor),
                self.ledger.value(Field::GrainReserve, actor),
            );
            let floor = min(quote, review.markdown_floor(config));
            let cheaper = max(quote, step + floor) - step;
            let dearer = min(quote + step, comptime!(PRICE_LIMIT));
            let sold = !equal(review.sales, zero());
            let next = select(
                lt(expected, for_sale) && !equal(offered, zero()) && !sold,
                cheaper,
                select(lt(surplus, expected) && sold, dearer, quote),
            );
            self.ledger.set_number(Field::GrainQuote, actor, next);
        }
    }

    fn cultivate(&mut self, control: &mut [u32], plots: u32, time: u32) -> u32 {
        let actor = self.actor;
        let config = self.ledger.config;
        let minutes = config.home.cultivation_minutes;
        let standing = self.ledger.value(Field::CropWork, actor);
        let annual = times32(plots, config.home.annual_yield_per_plot);
        let grain = self.ledger.value(Field::Grain, actor);
        let paid_minutes = self.ledger.number(Field::Hours, actor)
            + self.ledger.number(Field::HomeMinutes, actor)
            + self.ledger.number(Field::MedicalMinutes, actor);
        let wage = divide(wages_earned(&self.ledger, actor), max(paid_minutes, 1));
        let price = self.ledger.number(Field::GrainQuote, actor);
        let profitable = paid_minutes == 0
            || !lt(
                times32(price, comptime!(SEED_RETURN - 1)),
                times(wage, minutes * comptime!(SEED_RETURN)).record(control),
            );
        let sales = self.ledger.value(Field::ExpectedGrainSales, actor);
        let horizon = self.date.days_to_harvest() + 365;
        let demand = maximum(
            self.grain_to_fund_meals(control, times32(self.daily_meals(), horizon)),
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
        self.ledger.set(Field::CropWork, actor, planted);
        self.ledger
            .use_input(control, good_word(Good::Grain), actor, grain, spent);
        work.extract(LOW_WORD)
    }

    fn harvest(&mut self, control: &mut [u32], plots: u32) {
        let actor = self.actor;
        let config = self.ledger.config;
        let crop = self.ledger.value(Field::CropWork, actor);
        let yield_ticks = minimum(
            divide(crop, max(config.home.cultivation_minutes, 1)),
            times32(plots, config.home.annual_yield_per_plot),
        );
        self.output(control, good_word(Good::Grain), yield_ticks);
        let carried = self.ledger.value(Field::Fodder, actor);
        self.ledger
            .use_input(control, good_word(Good::Fodder), actor, carried, carried);
        let fodder =
            times(yield_ticks, comptime!(WheatHusbandry::FODDER_PER_WHEAT)).record(control);
        self.output(control, good_word(Good::Fodder), fodder);
        self.ledger.set(
            Field::CropWork,
            actor,
            minus(
                crop,
                times(yield_ticks, config.home.cultivation_minutes).record(control),
            ),
        );
        self.ledger
            .set_number(Field::HarvestYear, actor, self.date.year);
    }

    fn bake_bread(&mut self, control: &mut [u32], mut time: u32) -> u32 {
        let actor = self.actor;
        let config = self.ledger.config;
        let surplus_days = comptime!(match config.economy {
            Economy::Agrarian => 2u32,
            Economy::Industrial => 0u32,
        });
        let target = ticks(
            self.ledger.number(Field::FoodNeed, actor)
                * (food::HouseholdRation::shopping_days(config) + 1 + surplus_days),
            0,
        );
        let bread_needed = positive(target, self.ledger.value(Field::Bread, actor));
        let kitchen = food::HomeKitchen::new(&self.ledger, actor);
        let baked = minimum(
            minimum(
                kitchen.flour_for_bread(control, bread_needed),
                self.ledger.value(Field::Flour, actor),
            ),
            ticks(time / max(config.home.baking_minutes, 1), 0),
        );
        let bread_output = kitchen.bake(control, baked);
        self.ledger
            .set_number(Field::BakingRemainder, actor, bread_output.remainder);
        time -= baked.extract(LOW_WORD) * config.home.baking_minutes;
        let flour = self.ledger.value(Field::Flour, actor);
        self.ledger
            .use_input(control, good_word(Good::Flour), actor, flour, baked);
        self.output(control, good_word(Good::Bread), bread_output.quantity);
        time
    }

    fn gather_firewood(&mut self, control: &mut [u32], plots: u32, mut time: u32) -> u32 {
        let actor = self.actor;
        let wood = self
            .ledger
            .stock_with_transit(good_word(Good::Wood), actor)
            .record(control);
        let needed = positive(
            crate::households::HeatingDemand::new(&self.ledger, actor).reserve(
                &self.ledger,
                control,
                good_word(Good::Wood),
            ),
            wood,
        );
        let minutes = comptime!(HouseholdProduction::FIREWOOD_MINUTES);
        let gathered = select(
            plots > 0 && !equal(self.ledger.value(Field::Tools, actor), zero()),
            minimum(needed, ticks(time / minutes, 0)),
            zero(),
        );
        time -= gathered.extract(LOW_WORD) * minutes;
        self.output(control, good_word(Good::Wood), gathered);
        time
    }

    pub fn produce(&mut self, control: &mut [u32]) {
        let actor = self.actor;
        let selected_time = self.ledger.number(Field::Time, actor);
        let available = selected_time + self.ledger.number(Field::HomeTime, actor);
        let mut time = available;
        let plots = self.ledger.number(Field::LandPlots, actor);
        let land_with_tools = plots > 0 && !equal(self.ledger.value(Field::Tools, actor), zero());
        if land_with_tools {
            if self.date.cultivating() {
                time -= self.cultivate(control, plots, time);
            }
            if self.date.harvesting()
                && self.ledger.number(Field::HarvestYear, actor) != self.date.year
            {
                self.harvest(control, plots);
            }
        }
        time = self.bake_bread(control, time);
        time = self.gather_firewood(control, plots, time);
        let construction = self.ledger.number(Field::HomeMinutes, actor);
        self.ledger
            .set_number(Field::HomeMinutes, actor, construction + available - time);
        self.ledger
            .set_number(Field::Time, actor, min(time, selected_time));
        self.ledger.set_number(
            Field::HomeTime,
            actor,
            max(time, selected_time) - selected_time,
        );
    }
}

#[cube]
pub fn adjust_bread_quote(ledger: &mut Ledger<'_>, control: &mut [u32], household: u32) {
    let config = ledger.config;
    let reserve = ticks(
        ledger.number(Field::FoodNeed, household)
            * (food::HouseholdRation::shopping_days(config) + 1),
        0,
    );
    let excess = positive(ledger.value(Field::Bread, household), reserve);
    let sales = ledger.value(Field::Sales, household);
    let multiplier = select(
        lt(excess, sales),
        PRICE_SCALE + PRICE_SCALE / 20,
        select(
            lt(sales, excess),
            PRICE_SCALE - PRICE_SCALE / 20,
            PRICE_SCALE,
        ),
    );
    let quote = crate::firms::PriceQuote::load(&*ledger, household);
    quote.adjust(ledger, control, multiplier);
}
