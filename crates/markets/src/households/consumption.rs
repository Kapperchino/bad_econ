pub use crate::households::{HeatingDemand, consumers};
use crate::market::search::quotes::{QuoteSamples, QuoteSource, Shops};
use crate::{
    market::{demand::ConsumerQuotes, purses::PurseRule},
    *,
};
use bad_econ_core::system::Group;
use bad_econ_core::table::Reading;
use bad_econ_domain::food::FoodIncome;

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
pub(crate) struct HouseholdPurchase<'a, 'b, 'c> {
    economy: &'a EconomyView<'b>,
    shops: &'a Shops<'c>,
    parameters: &'a EconomyParameters,
    household: u32,
}

#[cube]
impl<'a, 'b, 'c> HouseholdPurchase<'a, 'b, 'c> {
    pub fn new(
        economy: &'a EconomyView<'b>,
        shops: &'a Shops<'c>,
        parameters: &'a EconomyParameters,
        household: u32,
    ) -> Self {
        HouseholdPurchase::<'a, 'b, 'c> {
            economy,
            shops,
            parameters,
            household,
        }
    }

    pub fn prepare(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        order: &mut PurchaseRequest,
        good: u32,
        #[comptime] quotes: ConsumerQuotes,
    ) {
        let economy = self.economy;
        let parameters = self.parameters;
        let config = economy.ledger.config;
        let id = self.household;
        let market = comptime!(parameters.market);
        if comptime!(quotes.purse == PurseRule::Shared) && !parameters.early_round() {
            order.purchasing_power = positive(
                order.purchasing_power,
                rent::household_due(&economy.ledger, id),
            );
        }
        if comptime!(matches!(market, MarketFlag::Consumer(ConsumerMarket::Fuel))) {
            order.wanted = self.fuel_target(control, good);
            let held = economy.ledger.stock_with_transit(good, id).record(control);
            order.search = living_household(&economy.ledger, economy.profiles, id)
                && (comptime!(quotes.purse == PurseRule::Shared)
                    || !lt(
                        economy.ledger.value(Field::Bread, id),
                        ticks(food::HouseholdRation::new(&economy.ledger, id).minimum(), 0),
                    ))
                && lt(held, order.wanted)
                && !equal(order.purchasing_power, zero());
            if order.search {
                let fuel = self.preferred_fuel(tables, good, comptime!(quotes.source));
                order.search = fuel.good == good;
                order.price = fuel.price;
            }
        } else {
            let luxury = comptime!(matches!(
                market,
                MarketFlag::Consumer(ConsumerMarket::Luxury)
            ));
            let interval = config.market.at(Ref::new(good - 1)).value();
            let until_due =
                (interval - (parameters.day + id) % max(interval, 1)) % max(interval, 1);
            let wants = ticks(consumers(&economy.ledger, id), 0);
            let held = economy.ledger.stock_with_transit(good, id).record(control);
            order.search = (luxury
                && (until_due <= food::HouseholdRation::shopping_days(config) + 1
                    || comptime!(config.food.income == FoodIncome::PurchasingPower)))
                || (!luxury && lt(held, wants));
            let reserve =
                ConsumerFoodReserve::calculate(&economy.ledger, control, id, parameters.day);
            order.search = order.search
                && living_household(&economy.ledger, economy.profiles, id)
                && reserve.food_available
                && lt(reserve.cash, order.purchasing_power);
            order.purchasing_power = minimum(
                positive(order.purchasing_power, reserve.required),
                self.budget(control),
            );
            order.search = order.search && !equal(order.purchasing_power, zero());
            order.wanted = positive(wants, held);
            if luxury && order.search {
                let target = self.durable_target(
                    tables,
                    control,
                    good,
                    order.purchasing_power,
                    comptime!(quotes.source),
                );
                order.wanted = target.wanted;
            }
        }
    }

    fn fuel_target(&self, control: &mut [u32], good: u32) -> Ticks {
        let ledger = &self.economy.ledger;
        let demand = HeatingDemand::new(ledger, self.household);
        demand.purchase_target(ledger, control, self.parameters, good)
    }

    fn durable_target(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        good: u32,
        budget: Ticks,
        #[comptime] quotes: QuoteSource,
    ) -> DurableTarget {
        let household = self.household;
        let parameters = self.parameters;
        let economy = self.economy;
        let config = economy.ledger.config;
        let members = consumers(&economy.ledger, household);
        let mut target = DurableTarget {
            wanted: ticks(members, 0),
            price: 0u32,
        };
        if scaled_luxury(config, good) {
            let roads = routing::Timetables::new_None();
            let market =
                pricing::ReplacementMarket::new(self.shops, &roads, parameters.day, Group::alone());
            let quote = market.quote(tables, control, economy, household, good, comptime!(quotes));
            let price = select(quote > 0, quote, comptime!(PRICE_LIMIT));
            let interval = config.market.at(Ref::new(good - 1)).value();
            let allowance = times(
                divide_fixed(budget, 180u32),
                interval + food::HouseholdRation::shopping_days(config) + 1,
            )
            .record(control);
            target.wanted = maximum(divide(allowance, max(price, 1)), target.wanted);
            target.price = quote;
        }
        target
    }

    fn preferred_fuel(
        &self,
        tables: &MarketTables,
        good: u32,
        #[comptime] quotes: QuoteSource,
    ) -> PreferredFuel {
        let household = self.household;
        let parameters = self.parameters;
        let shops = self.shops;
        let economy = self.economy;
        let config = economy.ledger.config;
        let length = shops.firms.total();
        let samples = QuoteSamples::new(length, parameters.day + household);
        let cash = economy.ledger.value(Field::Cash, household);
        let mut selected = PreferredFuel { good, price: 0u32 };
        let mut best = u32::new(comptime!(i64::from(u32::MAX)));
        let mut sample = samples.next(shops.quotes, 0, comptime!(quotes));
        while sample < samples.count() {
            let place = samples.member(sample);
            let seller = shops.firms.listed(place).row();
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
                    QuoteSource::FromLedger => {
                        pricing::offer_price(tables, economy, seller, output)
                    }
                };
                if price > 0
                    && pricing::household_seller(&economy.ledger, seller)
                    && !lt(cash, ticks(price, 0))
                {
                    let household_at = economy.profiles.at(Ref::new(household)).location();
                    let trip =
                        household_at.distance(&economy.profiles.at(Ref::new(seller)).location());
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
        let ledger = &self.economy.ledger;
        let household = self.household;
        let config = ledger.config;
        let daily = plus(
            times32(
                food::HouseholdRation::new(ledger, household).reserve(config),
                ledger.number(Field::FoodPrice, household),
            ),
            times32(
                rent::household_quote(ledger, household),
                consumers(ledger, household),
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
        positive(ledger.value(Field::Cash, household), reserve)
    }
}

#[derive(CubeType)]
struct PreferredFuel {
    good: u32,
    price: u32,
}

#[derive(CubeType)]
struct DurableTarget {
    wanted: Ticks,
    price: u32,
}

#[cube]
fn living_household(ledger: &Ledger<'_>, profiles: &Profiles<Reading>, actor: u32) -> bool {
    profiles.at(Ref::new(actor)).kind().is_household()
        && ledger.number(Field::LivingMembers, actor) > 0
}

#[derive(CubeType)]
pub(crate) struct ConsumerFoodReserve {
    food_available: bool,
    cash: Ticks,
    required: Ticks,
}

#[cube]
impl ConsumerFoodReserve {
    fn calculate(ledger: &Ledger<'_>, control: &mut [u32], actor: u32, day: u32) -> Self {
        let config = ledger.config;
        let ration = food::HouseholdRation::new(ledger, actor);
        let reserve = ticks(
            ration.reserve(config) * food::HouseholdRation::shopping_days(config),
            0,
        );
        let food = ledger
            .stock_with_transit(good_word(Good::Bread), actor)
            .record(control);
        let price = ledger.number(Field::FoodPrice, actor);
        let cash = times(reserve, price).record(control);
        let mut required = zero();
        if comptime!(config.food.income == FoodIncome::PurchasingPower) {
            let days = food::HomeKitchen::budget_days(ledger, actor, day);
            let wage = divide_fixed(
                ledger.value(Field::IncomeForecast, actor),
                comptime!(POLICY_SCALE),
            );
            let meals = times32(ration.minimum(), price);
            let seasonal = select(
                food::HomeKitchen::available(ledger, actor),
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
