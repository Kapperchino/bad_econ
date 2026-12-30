use crate::households;
pub use crate::households::HeatingDemand;
use crate::{
    market::{
        eligibility::{Marketplace, Trader},
        purses::PurseRule,
        search::quotes::{QuoteSamples, QuoteSource, Shops},
    },
    *,
};
use bad_econ_core::system::Group;
use bad_econ_core::table::Reading;
use bad_econ_domain::food::FoodIncome;
use bad_econ_world::{
    business::household_seller,
    purses::{Means, SavingsPlan},
    stock::stock_with_transit,
    tables::{ActorView, Actors},
};

#[cube]
pub fn scaled_luxury(config: &EconomyConfig, good: u32) -> bool {
    comptime!(config.food.income == FoodIncome::PurchasingPower)
        && (good == good_word(Good::LuxuryClothes) || good == good_word(Good::LuxuryFurniture))
}

#[cube]
pub fn durable_use(
    config: &EconomyConfig,
    members: u32,
    stock: Ticks,
    good: u32,
    day: u32,
) -> Ticks {
    if scaled_luxury(config, good) {
        let interval = max(config.market.at(Ref::new(good - 1)).value(), 1);
        let whole = divide(stock, interval);
        let remainder = minus(stock, times(whole, interval).value).extract(LOW_WORD);
        plus(whole, ticks(u32::cast_from(day % interval < remainder), 0)).value
    } else {
        minimum(stock, ticks(members, 0))
    }
}

#[cube]
pub fn durable_outlay(config: &EconomyConfig, good: u32, spare: Ticks) -> CheckedTicks {
    let interval = config.market.at(Ref::new(good - 1)).value();
    let days = interval + food::HouseholdRation::shopping_days(config) + 1;
    times(
        divide_fixed(spare, 180u32),
        select(scaled_luxury(config, good), days, 0),
    )
}

#[cube]
pub(crate) fn input_coverage(config: &EconomyConfig, output: u32) -> u32 {
    select(
        output == good_word(Good::Flour) || output == good_word(Good::Bread),
        config.coverage + config.ring - 1,
        config.coverage,
    )
}

#[derive(CubeType)]
pub(crate) struct Tip {
    pub good: u32,
    pub price: u32,
}

#[cube]
impl Tip {
    pub fn none() -> Tip {
        Tip {
            good: 0u32,
            price: 0u32,
        }
    }

    pub fn from(
        purchase: &HouseholdPurchase<'_, '_>,
        #[comptime] purse: PurseRule,
        #[comptime] quotes: QuoteSource,
        group: &Group,
        control: &mut [u32],
    ) -> Tip {
        let good = purchase.parameters.traded_good();
        match comptime!(purchase.parameters.market) {
            MarketFlag::Consumer(ConsumerMarket::Fuel) => {
                purchase.preferred_fuel(good, comptime!(quotes))
            }
            MarketFlag::Consumer(ConsumerMarket::Luxury) => Tip {
                good,
                price: purchase.luxury_price(good, comptime!(quotes), group, control),
            },
            MarketFlag::Household | MarketFlag::Consumer(ConsumerMarket::Other) => {
                match comptime!(purse) {
                    PurseRule::SetAside => Tip {
                        good,
                        price: purchase.quoted_price(good, comptime!(quotes), group, control),
                    },
                    PurseRule::Shared | PurseRule::Earmarked => Tip::none(),
                }
            }
            _ => Tip::none(),
        }
    }
}

#[derive(CubeType)]
pub(crate) struct Allowance {
    pub stocked_bands: u32,
    pub savers: u32,
    pub spare: Ticks,
    pub goal: Ticks,
}

#[cube]
impl Allowance {
    pub fn of(
        config: &EconomyConfig,
        actors: &Actors,
        parameters: &EconomyParameters,
        household: &ActorView,
        means: &Means,
        control: &mut [u32],
    ) -> Allowance {
        let fortune = means.look(household);
        let landlord = rent::landlord_of(actors, household);
        let mut cash = household.cash();
        if !parameters.early_round() {
            cash = positive(cash, rent::household_due(config, household, &landlord));
        }
        let reserve = ConsumerFoodReserve::calculate(config, household, parameters.day, control);
        let mut spare = zero();
        let mut goal = zero();
        let mut savers = households::consumers(config, household);
        let mut stocked_bands = 0u32;
        if !lt(reserve.stock, reserve.target) && lt(reserve.cash, cash) {
            spare = minimum(
                positive(cash, reserve.required),
                positive(
                    household.cash(),
                    savings_goal(config, actors, household).record(control),
                ),
            );
        }
        #[comptime]
        match &fortune.spread {
            ComptimeOption::Some(_) => {
                let due = positive(household.cash(), cash);
                goal = maximum(
                    plus(maximum(reserve.required, reserve.cash), due).record(control),
                    savings_goal(config, actors, household).record(control),
                );
                let plan = SavingsPlan {
                    stock: reserve.stock,
                    target: reserve.target,
                    goal,
                };
                let able = means.stocked_savers(&fortune, &plan, 1);
                stocked_bands = able.stocked_bands;
                savers = able.members;
                spare = able.spare;
            }
            ComptimeOption::None => (),
        }
        Allowance {
            stocked_bands,
            savers,
            spare,
            goal,
        }
    }
}

#[cube]
fn food_target(config: &EconomyConfig, household: &ActorView) -> Ticks {
    let daily = food::HouseholdRation::of(household).reserve(config);
    times32(daily, food::HouseholdRation::shopping_days(config))
}

#[cube]
pub fn savings_plan(config: &EconomyConfig, household: &ActorView, goal: Ticks) -> SavingsPlan {
    SavingsPlan {
        stock: stock_with_transit(household, good_word(Good::Bread)).value,
        target: food_target(config, household),
        goal,
    }
}

#[cube]
pub fn savings_goal(
    config: &EconomyConfig,
    actors: &Actors,
    household: &ActorView,
) -> CheckedTicks {
    let daily = plus(
        times32(
            food::HouseholdRation::of(household).reserve(config),
            household.food_price().extract(LOW_WORD),
        ),
        times32(
            rent::current_quote(config, actors, household),
            households::consumers(config, household),
        ),
    );
    let goal = times(
        daily.value,
        max(
            comptime!(Good::LUXURY_RESERVE_DAYS),
            food::HouseholdRation::shopping_days(config) + 1,
        ),
    );
    CheckedTicks {
        value: goal.value,
        faults: daily.faults.union(goal.faults),
    }
}

#[derive(CubeType)]
pub(crate) struct HouseholdPurchase<'a, 'b> {
    market: &'a Marketplace<'b>,
    shops: &'a Shops<'b>,
    parameters: &'a EconomyParameters,
    buyer: &'a Trader,
}

#[cube]
impl<'a, 'b> HouseholdPurchase<'a, 'b> {
    pub fn new(
        market: &'a Marketplace<'b>,
        shops: &'a Shops<'b>,
        parameters: &'a EconomyParameters,
        buyer: &'a Trader,
    ) -> Self {
        HouseholdPurchase::<'a, 'b> {
            market,
            shops,
            parameters,
            buyer,
        }
    }

    pub fn prepare(
        &self,
        order: &mut PurchaseRequest,
        good: u32,
        tip: &Tip,
        allowance: &Allowance,
        control: &mut [u32],
    ) {
        let profiles = self.market.profiles;
        let parameters = self.parameters;
        let config = self.market.config;
        let household = &self.buyer.actor;
        let market = comptime!(parameters.market);
        if comptime!(matches!(market, MarketFlag::Consumer(ConsumerMarket::Fuel))) {
            if !parameters.early_round() {
                order.purchasing_power = positive(
                    order.purchasing_power,
                    rent::household_due(
                        config,
                        household,
                        &rent::landlord_of(self.shops.actors, household),
                    ),
                );
            }
            let heating = HeatingDemand::of(config, household);
            let need = heating.purchase_need(config, parameters);
            order.restock.target = times32(need, food::HouseholdRation::shopping_days(config));
            order.search = living_household(profiles, household) && tip.good == good;
            order.price = tip.price;
        } else {
            let luxury = comptime!(matches!(
                market,
                MarketFlag::Consumer(ConsumerMarket::Luxury)
            ));
            let interval = config.market.at(Ref::new(good - 1)).value();
            let until_due = (interval
                - (parameters.day + profiles.at(Ref::beside(household.id())).sequence())
                    % max(interval, 1))
                % max(interval, 1);
            let wants = ticks(households::consumers(config, household), 0);
            let held = stock_with_transit(household, good).record(control);
            order.search = (luxury
                && (until_due <= food::HouseholdRation::shopping_days(config) + 1
                    || comptime!(config.food.income == FoodIncome::PurchasingPower)))
                || (!luxury && lt(held, wants));
            order.search = order.search
                && living_household(profiles, household)
                && !equal(allowance.spare, zero());
            order.purchasing_power = allowance.spare;
            order.wanted = wants;
            if luxury && order.search {
                order.wanted = self.durable_target(good, allowance, tip, control);
            }
        }
    }

    fn quoted_price(
        &self,
        good: u32,
        #[comptime] quotes: QuoteSource,
        group: &Group,
        control: &mut [u32],
    ) -> u32 {
        let roads = routing::Timetables::new_None();
        let market = pricing::ReplacementMarket::new(
            self.market,
            self.shops,
            &roads,
            self.parameters.day,
            group.clone(),
        );
        market.quote(self.buyer, good, comptime!(quotes), control)
    }

    fn luxury_price(
        &self,
        good: u32,
        #[comptime] quotes: QuoteSource,
        group: &Group,
        control: &mut [u32],
    ) -> u32 {
        let mut price = 0u32;
        if scaled_luxury(self.market.config, good) {
            price = self.quoted_price(good, comptime!(quotes), group, control);
        }
        price
    }

    fn durable_target(
        &self,
        good: u32,
        allowance: &Allowance,
        tip: &Tip,
        control: &mut [u32],
    ) -> Ticks {
        let price = select(tip.price > 0, tip.price, comptime!(PRICE_LIMIT));
        let outlay = durable_outlay(self.market.config, good, allowance.spare).record(control);
        maximum(divide(outlay, max(price, 1)), ticks(allowance.savers, 0))
    }

    fn preferred_fuel(&self, good: u32, #[comptime] quotes: QuoteSource) -> Tip {
        let market = self.market;
        let shops = self.shops;
        let config = market.config;
        let household = &self.buyer.actor;
        let samples = QuoteSamples::new(
            shops.firms.total(),
            self.parameters.day + market.profiles.at(Ref::beside(household.id())).sequence(),
        );
        let cash = household.cash();
        let mut selected = Tip { good, price: 0u32 };
        let mut best = u32::new(comptime!(i64::from(u32::MAX)));
        let mut sample = samples.next(shops.quotes, 0, comptime!(quotes));
        while sample < samples.count() {
            let place = samples.member(sample);
            let seller = shops.keeper(place);
            #[unroll]
            for output in [Good::Coal as u32, Good::Wood as u32] {
                let price = match comptime!(quotes) {
                    QuoteSource::Indexed | QuoteSource::Masked => {
                        let quote = shops.quote(place);
                        select(
                            output == Good::Wood as u32,
                            quote.secondary(),
                            quote.primary(),
                        )
                    }
                    QuoteSource::Posted => pricing::offered_price(market, &seller, output),
                };
                if price > 0
                    && household_seller(config, &seller.actor)
                    && !lt(cash, ticks(price, 0))
                {
                    let household_at = market.profiles.at(Ref::beside(household.id())).location();
                    let seller_at = market
                        .profiles
                        .at(Ref::beside(seller.actor.id()))
                        .location();
                    let trip = household_at.distance(&seller_at);
                    let units = select(output == good_word(Good::Coal), 2u32, 1u32);
                    let score = price * (2 / units);
                    if trip <= config.search_radius && score < best {
                        selected.good = output;
                        selected.price = price;
                        best = score;
                    }
                }
            }
            sample = samples.next(shops.quotes, sample + 1, comptime!(quotes));
        }
        selected
    }
}

#[cube]
fn living_household(profiles: &Profiles<Reading>, actor: &ActorView) -> bool {
    profiles.at(Ref::beside(actor.id())).kind().is_household()
        && actor.living_members().extract(LOW_WORD) > 0
}

#[derive(CubeType)]
pub(crate) struct ConsumerFoodReserve {
    stock: Ticks,
    target: Ticks,
    cash: Ticks,
    required: Ticks,
}

#[cube]
impl ConsumerFoodReserve {
    fn calculate(
        config: &EconomyConfig,
        household: &ActorView,
        day: u32,
        control: &mut [u32],
    ) -> Self {
        let ration = food::HouseholdRation::of(household);
        let target = food_target(config, household);
        let stock = stock_with_transit(household, good_word(Good::Bread)).record(control);
        let price = household.food_price().extract(LOW_WORD);
        let cash = times(target, price).record(control);
        let mut required = zero();
        if comptime!(config.food.income == FoodIncome::PurchasingPower) {
            let days = food::HomeKitchen::budget_days(config, household, day);
            let wage = divide_fixed(household.income_forecast(), comptime!(POLICY_SCALE));
            let meals = times32(ration.minimum(), price);
            let seasonal = select(
                food::HomeKitchen::available(config, household),
                times(positive(meals, wage), days).record(control),
                zero(),
            );
            required = maximum(cash, seasonal);
        }
        ConsumerFoodReserve {
            stock,
            target,
            cash,
            required,
        }
    }
}
