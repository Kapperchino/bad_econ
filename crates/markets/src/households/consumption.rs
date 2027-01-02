use crate::households;
pub use crate::households::HeatingDemand;
use crate::{
    market::{
        eligibility::{Marketplace, Trader},
        purses::PurseRule,
        search::quotes::{AvailableQuotes, QuoteSamples, QuoteSource, Shops},
    },
    *,
};
use bad_econ_core::fault;
use bad_econ_core::table::Reading;
use bad_econ_domain::food::FoodIncome;
use bad_econ_world::{
    business::household_seller,
    purses::{Means, SavingsPlan},
    stock::stock_with_transit,
    tables::{ActorView, Actors},
};

#[calculation]
pub fn scaled_luxury(config: &EconomyConfig, good: u32) -> bool {
    (const { config.food.income == FoodIncome::PurchasingPower })
        && (good == good_word(Good::LuxuryClothes) || good == good_word(Good::LuxuryFurniture))
}

#[calculation]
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
        plus(whole, ticks((day % interval < remainder) as u32, 0)).value
    } else {
        minimum(stock, ticks(members, 0))
    }
}

#[calculation]
pub fn durable_outlay(config: &EconomyConfig, good: u32, spare: Ticks) -> CheckedTicks {
    let interval = config.market.at(Ref::new(good - 1)).value();
    let days = interval + food::HouseholdRation::shopping_days(config) + 1;
    times(
        divide_fixed(spare, 180u32),
        select(scaled_luxury(config, good), days, 0),
    )
}

#[calculation]
pub(crate) fn input_coverage(config: &EconomyConfig, output: u32) -> u32 {
    select(
        output == good_word(Good::Flour) || output == good_word(Good::Bread),
        config.coverage + config.ring - 1,
        config.coverage,
    )
}

#[value]
pub(crate) struct Tip {
    pub good: u32,
    pub price: u32,
}

#[calculation]
impl Tip {
    fn fuel_score(&self) -> u32 {
        let units = select(self.good == good_word(Good::Coal), 2u32, 1u32);
        select(self.price > 0, self.price * (2 / units), u32::MAX)
    }

    pub fn none() -> Tip {
        Tip {
            good: 0u32,
            price: 0u32,
        }
    }
}

#[value]
pub(crate) struct Allowance {
    pub stocked_bands: u32,
    pub savers: u32,
    pub spare: Ticks,
    pub goal: Ticks,
}

#[calculation]
impl Allowance {
    pub fn of(
        config: &EconomyConfig,
        actors: &Actors,
        parameters: &EconomyParameters,
        household: &ActorView,
        means: &Means,
    ) -> Allowance {
        let fortune = means.look(household);
        let landlord = rent::landlord_of(actors, household);
        let mut cash = household.cash;
        if !parameters.early_round() {
            cash = positive(cash, rent::household_due(config, household, &landlord));
        }
        let reserve = ConsumerFoodReserve::calculate(config, household, parameters.day);
        let mut spare = zero();
        let mut goal = zero();
        let mut savers = households::consumers(config, household);
        let mut stocked_bands = 0u32;
        if !lt(reserve.stock, reserve.target) && lt(reserve.cash, cash) {
            spare = minimum(
                positive(cash, reserve.required),
                positive(
                    household.cash,
                    fault::checked(savings_goal(config, actors, household)),
                ),
            );
        }
        match &fortune.spread {
            Some(_) => {
                let due = positive(household.cash, cash);
                goal = maximum(
                    fault::checked(plus(maximum(reserve.required, reserve.cash), due)),
                    fault::checked(savings_goal(config, actors, household)),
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
            None => (),
        }
        Allowance {
            stocked_bands,
            savers,
            spare,
            goal,
        }
    }
}

#[calculation]
fn food_target(config: &EconomyConfig, household: &ActorView) -> Ticks {
    let daily = food::HouseholdRation::of(household).reserve(config);
    times32(daily, food::HouseholdRation::shopping_days(config))
}

#[calculation]
pub fn savings_plan(config: &EconomyConfig, household: &ActorView, goal: Ticks) -> SavingsPlan {
    SavingsPlan {
        stock: stock_with_transit(household, good_word(Good::Bread)).value,
        target: food_target(config, household),
        goal,
    }
}

#[calculation]
pub fn savings_goal(
    config: &EconomyConfig,
    actors: &Actors,
    household: &ActorView,
) -> CheckedTicks {
    let daily = plus(
        times32(
            food::HouseholdRation::of(household).reserve(config),
            household.food_price.extract(LOW_WORD),
        ),
        times32(
            rent::current_quote(config, actors, household),
            households::consumers(config, household),
        ),
    );
    let goal = times(
        daily.value,
        max(
            const { Good::LUXURY_RESERVE_DAYS },
            food::HouseholdRation::shopping_days(config) + 1,
        ),
    );
    goal.including(daily)
}

#[value]
pub(crate) struct HouseholdPurchase<'a, 'b: 'a> {
    market: &'a Marketplace<'b>,
    shops: &'a Shops<'b>,
    parameters: &'a EconomyParameters,
    buyer: &'a Trader,
}

#[calculation]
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
    ) {
        let profiles = self.market.profiles;
        let parameters = self.parameters;
        let config = self.market.config;
        let household = &self.buyer.actor;
        let market = const { parameters.market };
        if const { matches!(market, MarketFlag::Consumer(ConsumerMarket::Fuel)) } {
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
            let luxury = const { matches!(market, MarketFlag::Consumer(ConsumerMarket::Luxury)) };
            let interval = config.market.at(Ref::new(good - 1)).value();
            let until_due = (interval
                - (parameters.day + profiles.at(Ref::beside(household.id())).sequence())
                    % max(interval, 1))
                % max(interval, 1);
            let wants = ticks(households::consumers(config, household), 0);
            let held = fault::checked(stock_with_transit(household, good));
            order.search = (luxury
                && (until_due <= food::HouseholdRation::shopping_days(config) + 1
                    || const { config.food.income == FoodIncome::PurchasingPower }))
                || (!luxury && lt(held, wants));
            order.search = order.search
                && living_household(profiles, household)
                && !equal(allowance.spare, zero());
            order.purchasing_power = allowance.spare;
            order.wanted = wants;
            if luxury && order.search {
                order.wanted = self.durable_target(good, allowance, tip);
            }
        }
    }

    pub fn tip(&self, #[fixed] purse: PurseRule, #[fixed] quotes: QuoteSource) -> Tip {
        let good = self.parameters.traded_good();
        match const { self.parameters.market } {
            MarketFlag::Consumer(ConsumerMarket::Fuel) => {
                self.preferred_fuel(good, const { quotes })
            }
            MarketFlag::Consumer(ConsumerMarket::Luxury) => Tip {
                good,
                price: self.luxury_price(good, const { quotes }),
            },
            MarketFlag::Household | MarketFlag::Consumer(ConsumerMarket::Other) => {
                match const { purse } {
                    PurseRule::SetAside => Tip {
                        good,
                        price: self.quoted_price(good, const { quotes }),
                    },
                    PurseRule::Shared | PurseRule::Earmarked => Tip::none(),
                }
            }
            _ => Tip::none(),
        }
    }
    fn quoted_price(&self, good: u32, #[fixed] quotes: QuoteSource) -> u32 {
        let roads = routing::Timetables::new_None();
        let market: pricing::ReplacementMarket<'_, '_> =
            pricing::ReplacementMarket::new(self.market, self.shops, &roads, self.parameters.day);
        market.quote(self.buyer, good, const { quotes })
    }

    fn luxury_price(&self, good: u32, #[fixed] quotes: QuoteSource) -> u32 {
        let mut price = 0u32;
        if scaled_luxury(self.market.config, good) {
            price = self.quoted_price(good, const { quotes });
        }
        price
    }

    fn durable_target(&self, good: u32, allowance: &Allowance, tip: &Tip) -> Ticks {
        let price = select(tip.price > 0, tip.price, const { PRICE_LIMIT });
        let outlay = fault::checked(durable_outlay(self.market.config, good, allowance.spare));
        maximum(divide(outlay, max(price, 1)), ticks(allowance.savers, 0))
    }

    fn preferred_fuel(&self, good: u32, #[fixed] quotes: QuoteSource) -> Tip {
        let market = self.market;
        let shops = self.shops;
        let household = &self.buyer.actor;
        let samples = QuoteSamples::new(
            shops.firms.total(),
            self.parameters.day + market.profiles.at(Ref::beside(household.id())).sequence(),
        );
        let choices = AvailableQuotes::new(&samples, shops.quotes, const { quotes });
        let best = (0u32..samples.count())
            .candidates::<AvailableQuotes<'_>>(&choices)
            .min_by(|sample| {
                self.fuel_at(samples.member(sample), const { quotes })
                    .fuel_score()
            });
        let mut selected = Tip { good, price: 0u32 };
        if best.found() && best.key < u32::MAX {
            let winner = self.fuel_at(samples.member(best.index), const { quotes });
            selected.good = winner.good;
            selected.price = winner.price;
        }
        selected
    }

    fn fuel_at(&self, place: u32, #[fixed] quotes: QuoteSource) -> Tip {
        let market = self.market;
        let shops = self.shops;
        let config = market.config;
        let household = &self.buyer.actor;
        let cash = household.cash();
        let mut selected = Tip::none();
        let seller = shops.keeper(place);
        for output in const { [Good::Coal as u32, Good::Wood as u32] } {
            let price = match const { quotes } {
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
            let offer = Tip {
                good: output,
                price,
            };
            if price > 0 && household_seller(config, &seller.actor) && !lt(cash, ticks(price, 0)) {
                let household_at = market.profiles.at(Ref::beside(household.id())).location();
                let seller_at = market
                    .profiles
                    .at(Ref::beside(seller.actor.id()))
                    .location();
                let trip = household_at.distance(&seller_at);
                if trip <= config.search_radius && offer.fuel_score() < selected.fuel_score() {
                    selected.good = output;
                    selected.price = price;
                }
            }
        }
        selected
    }
}

#[calculation]
fn living_household(profiles: &Profiles<Reading>, actor: &ActorView) -> bool {
    profiles.at(Ref::beside(actor.id())).kind().is_household()
        && actor.living_members.extract(LOW_WORD) > 0
}

#[value]
pub(crate) struct ConsumerFoodReserve {
    stock: Ticks,
    target: Ticks,
    cash: Ticks,
    required: Ticks,
}

#[calculation]
impl ConsumerFoodReserve {
    fn calculate(config: &EconomyConfig, household: &ActorView, day: u32) -> Self {
        let ration = food::HouseholdRation::of(household);
        let target = food_target(config, household);
        let stock = fault::checked(stock_with_transit(household, good_word(Good::Bread)));
        let price = household.food_price.extract(LOW_WORD);
        let cash = fault::checked(times(target, price));
        let mut required = zero();
        if const { config.food.income == FoodIncome::PurchasingPower } {
            let days = food::HomeKitchen::budget_days(config, household, day);
            let wage = divide_fixed(household.income_forecast, const { POLICY_SCALE });
            let meals = times32(ration.minimum(), price);
            let seasonal = select(
                food::HomeKitchen::available(config, household),
                fault::checked(times(positive(meals, wage), days)),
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
