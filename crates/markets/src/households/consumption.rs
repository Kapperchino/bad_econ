use crate::households;
pub use crate::households::HeatingDemand;
use crate::{
    market::{
        demand::ConsumerQuotes,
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
    stock::{each_good, stock_with_transit},
    tables::ActorView,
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
pub(crate) fn input_coverage(config: &EconomyConfig, output: u32) -> u32 {
    select(
        output == good_word(Good::Flour) || output == good_word(Good::Bread),
        config.coverage + config.ring - 1,
        config.coverage,
    )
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
        #[comptime] quotes: ConsumerQuotes,
        control: &mut [u32],
    ) {
        let profiles = self.market.profiles;
        let parameters = self.parameters;
        let config = self.market.config;
        let household = &self.buyer.actor;
        let market = comptime!(parameters.market);
        if comptime!(quotes.purse == PurseRule::Shared) && !parameters.early_round() {
            order.purchasing_power = positive(
                order.purchasing_power,
                rent::household_due(
                    config,
                    household,
                    &rent::landlord_of(self.shops.actors, household),
                ),
            );
        }
        if comptime!(matches!(market, MarketFlag::Consumer(ConsumerMarket::Fuel))) {
            order.wanted = HeatingDemand::of(config, household)
                .purchase_target(config, parameters, household, good, control);
            let held = stock_with_transit(household, good).record(control);
            order.search = living_household(profiles, household)
                && (comptime!(quotes.purse == PurseRule::Shared)
                    || !lt(
                        household.inventory(each_good(good_word(Good::Bread))),
                        ticks(food::HouseholdRation::of(household).minimum(), 0),
                    ))
                && lt(held, order.wanted)
                && !equal(order.purchasing_power, zero());
            if order.search {
                let fuel = self.preferred_fuel(good, comptime!(quotes.source));
                order.search = fuel.good == good;
                order.price = fuel.price;
            }
        } else {
            let luxury = comptime!(matches!(
                market,
                MarketFlag::Consumer(ConsumerMarket::Luxury)
            ));
            let interval = config.market.at(Ref::new(good - 1)).value();
            let until_due = (interval - (parameters.day + self.buyer.row()) % max(interval, 1))
                % max(interval, 1);
            let wants = ticks(households::consumers(config, household), 0);
            let held = stock_with_transit(household, good).record(control);
            order.search = (luxury
                && (until_due <= food::HouseholdRation::shopping_days(config) + 1
                    || comptime!(config.food.income == FoodIncome::PurchasingPower)))
                || (!luxury && lt(held, wants));
            let reserve =
                ConsumerFoodReserve::calculate(config, household, parameters.day, control);
            order.search = order.search
                && living_household(profiles, household)
                && reserve.food_available
                && lt(reserve.cash, order.purchasing_power);
            order.purchasing_power = minimum(
                positive(order.purchasing_power, reserve.required),
                self.budget(control),
            );
            order.search = order.search && !equal(order.purchasing_power, zero());
            order.wanted = positive(wants, held);
            if luxury && order.search {
                order.wanted = self.durable_target(
                    good,
                    order.purchasing_power,
                    comptime!(quotes.source),
                    control,
                );
            }
        }
    }

    fn durable_target(
        &self,
        good: u32,
        budget: Ticks,
        #[comptime] quotes: QuoteSource,
        control: &mut [u32],
    ) -> Ticks {
        let config = self.market.config;
        let members = ticks(households::consumers(config, &self.buyer.actor), 0);
        let mut wanted = members;
        if scaled_luxury(config, good) {
            let roads = routing::Timetables::new_None();
            let market = pricing::ReplacementMarket::new(
                self.market,
                self.shops,
                &roads,
                self.parameters.day,
                Group::alone(),
            );
            let quote = market.quote(self.buyer, good, comptime!(quotes), control);
            let price = select(quote > 0, quote, comptime!(PRICE_LIMIT));
            let interval = config.market.at(Ref::new(good - 1)).value();
            let allowance = times(
                divide_fixed(budget, 180u32),
                interval + food::HouseholdRation::shopping_days(config) + 1,
            )
            .record(control);
            wanted = maximum(divide(allowance, max(price, 1)), members);
        }
        wanted
    }

    fn preferred_fuel(&self, good: u32, #[comptime] quotes: QuoteSource) -> PreferredFuel {
        let market = self.market;
        let shops = self.shops;
        let config = market.config;
        let household = &self.buyer.actor;
        let samples =
            QuoteSamples::new(shops.firms.total(), self.parameters.day + self.buyer.row());
        let cash = household.cash();
        let mut selected = PreferredFuel { good, price: 0u32 };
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

    fn budget(&self, control: &mut [u32]) -> Ticks {
        let config = self.market.config;
        let household = &self.buyer.actor;
        let daily = plus(
            times32(
                food::HouseholdRation::of(household).reserve(config),
                household.food_price().extract(LOW_WORD),
            ),
            times32(
                rent::current_quote(config, self.shops.actors, household),
                households::consumers(config, household),
            ),
        )
        .record(control);
        let reserve = times(
            daily,
            max(
                comptime!(Good::LUXURY_RESERVE_DAYS),
                food::HouseholdRation::shopping_days(config) + 1,
            ),
        )
        .record(control);
        positive(household.cash(), reserve)
    }
}

#[derive(CubeType)]
struct PreferredFuel {
    good: u32,
    price: u32,
}

#[cube]
fn living_household(profiles: &Profiles<Reading>, actor: &ActorView) -> bool {
    profiles.at(Ref::beside(actor.id())).kind().is_household()
        && actor.living_members().extract(LOW_WORD) > 0
}

#[derive(CubeType)]
pub(crate) struct ConsumerFoodReserve {
    food_available: bool,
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
        let reserve = ticks(
            ration.reserve(config) * food::HouseholdRation::shopping_days(config),
            0,
        );
        let food = stock_with_transit(household, good_word(Good::Bread)).record(control);
        let price = household.food_price().extract(LOW_WORD);
        let cash = times(reserve, price).record(control);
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
            food_available: !lt(food, reserve),
            cash,
            required,
        }
    }
}
