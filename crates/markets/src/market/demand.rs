use crate::market::{
    eligibility::{Marketplace, Trader},
    purses::PurseRule,
    search::quotes::{QuoteSource, Shops},
};

use crate::*;
use bad_econ_core::table::Ref;
use bad_econ_domain::{
    Economy,
    enterprise::{EnterpriseModel, EnterpriseState},
    food::{FlourMill, FoodIncome},
};
use bad_econ_world::{
    business,
    service::unfunded_freight,
    sidelines::{TOOLS_KEPT, WOOD_KEPT},
    stock::{each_good, stock_with_transit},
    tables::{ActorView, BidTray},
};

const EXPANSION_CASH_FLOOR: u32 = 10_000;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct ConsumerQuotes {
    pub(crate) source: QuoteSource,
    pub(crate) purse: PurseRule,
}

#[derive(CubeType)]
pub struct Sources<'a, 'b> {
    market: &'a Marketplace<'b>,
    shops: &'a Shops<'b>,
    networks: &'a routing::Networks,
}

#[cube]
impl<'a, 'b> Sources<'a, 'b> {
    pub fn new(
        market: &'a Marketplace<'b>,
        shops: &'a Shops<'b>,
        networks: &'a routing::Networks,
    ) -> Self {
        Sources::<'a, 'b> {
            market,
            shops,
            networks,
        }
    }
}

#[derive(CubeType)]
pub struct PurchaseRequest {
    pub search: bool,
    pub wanted: Ticks,
    pub purchasing_power: Ticks,
    pub price: u32,
    pub needed: Ticks,
}

#[cube]
impl PurchaseRequest {
    pub fn new(
        sources: &Sources<'_, '_>,
        parameters: &EconomyParameters,
        buyer: &Trader,
        #[comptime] purse: PurseRule,
        control: &mut [u32],
    ) -> Self {
        Self::with_quotes(
            sources,
            parameters,
            buyer,
            comptime!(ConsumerQuotes {
                source: QuoteSource::Posted,
                purse,
            }),
            control,
        )
    }

    pub(super) fn with_quotes(
        sources: &Sources<'_, '_>,
        parameters: &EconomyParameters,
        buyer: &Trader,
        #[comptime] quotes: ConsumerQuotes,
        control: &mut [u32],
    ) -> Self {
        let market = sources.market;
        let config = market.config;
        let profiles = market.profiles;
        let actor = &buyer.actor;
        let kind = profiles.at(Ref::beside(actor.id())).kind();
        let good = parameters.traded_good();
        let mut order = PurchaseRequest {
            search: false,
            wanted: zero(),
            purchasing_power: actor.cash(),
            price: 0,
            needed: zero(),
        };
        match comptime!(parameters.market) {
            MarketFlag::Input(InputMarket::Construction) => {
                let maintenance = select(
                    kind.bits() == good_word(Good::Housing),
                    landlords::maintenance_due(config, actor),
                    property::premises::maintenance_due(profiles, actor),
                );
                order.wanted = plus(property::construction_due(actor), maintenance).record(control);
                order.search = !equal(order.wanted, zero());
            }
            MarketFlag::Input(_) => {
                order.prepare_input(sources, buyer, good, parameters.day, control);
            }
            MarketFlag::Consumer(_) => {
                let purchase =
                    consumption::HouseholdPurchase::new(market, sources.shops, parameters, buyer);
                purchase.prepare(&mut order, good, comptime!(quotes), control);
            }
            MarketFlag::Household => {
                order.search = kind.is_household();
                order.price = actor.food_price().extract(LOW_WORD);
                let ration = food::HouseholdRation::of(actor);
                order.needed = positive(
                    ticks(ration.minimum(), 0),
                    actor.inventory(each_good(good_word(Good::Bread))),
                );
                let days = food::HouseholdRation::shopping_days(config);
                order.wanted = times32(ration.purchase(config, parameters), days);
                if food::HomeKitchen::available(config, actor) {
                    let flour = stock_with_transit(actor, good_word(Good::Flour)).record(control);
                    let expected = select(parameters.early_round(), order.wanted, flour);
                    let usable = minimum(
                        minimum(order.wanted, expected),
                        food::HomeKitchen::flour_capacity(config, actor, days),
                    );
                    let bakeable = food::HomeKitchen::of(config, actor).bread_from_flour(usable);
                    order.wanted =
                        maximum(ticks(ration.minimum(), 0), positive(order.wanted, bakeable));
                }
            }
            _ => (),
        }
        if good > 0 {
            let held = stock_with_transit(actor, good).record(control);
            let gap = positive(order.wanted, held);
            if comptime!(
                config.food.income == FoodIncome::PurchasingPower
                    && matches!(
                        parameters.market,
                        MarketFlag::Input(_) | MarketFlag::Household
                    )
            ) && kind.is_household()
                && (good == good_word(Good::Flour) || good == good_word(Good::Bread))
            {
                let daily = food::HouseholdRation::of(actor).purchase(config, parameters);
                let cycle = times32(daily, config.coverage);
                let reorder_gap = if good == good_word(Good::Flour) {
                    food::HomeKitchen::of(config, actor).flour_for_bread(control, cycle)
                } else {
                    cycle
                };
                order.search = order.search && (lt(reorder_gap, gap) || equal(held, zero()));
            }
            order.wanted = gap;
            if comptime!(parameters.market == MarketFlag::Input(InputMarket::Grain)) {
                let dealer = business::distributor(actor);
                let mill = comptime!(config.economy == Economy::Industrial)
                    && kind.bits() == good_word(Good::Flour)
                    && !dealer
                    && actor.first_input().extract(LOW_WORD) == good;
                let units = select(
                    dealer,
                    actor.output_ticks().extract(LOW_WORD),
                    actor.first_input_ticks().extract(LOW_WORD),
                );
                let replenishment_days = select(mill, 2u32, 1u32);
                let handled = select(
                    dealer,
                    business::batches_staffed(config, profiles, actor),
                    business::staffing(profiles, actor),
                );
                let capacity = times32(handled, units);
                let replenishment = times(capacity, replenishment_days).record(control);
                let bought = select(mill, actor.purchased(), zero());
                let lot = positive(replenishment, bought);
                let collected = dealer
                    && sources
                        .shops
                        .trays
                        .at(Ref::<BidTray>::beside(actor.id()))
                        .collected()
                        > 0;
                order.wanted = select(
                    collected,
                    zero(),
                    select(dealer || mill, minimum(order.wanted, lot), order.wanted),
                );
            }
            if business::merchant(actor) && good != good_word(Good::Construction) {
                let room = select(
                    property::premises::neglected(profiles, actor),
                    zero(),
                    positive(
                        business::storage_capacity(profiles, actor),
                        business::storage_used(config, actor, control),
                    ),
                );
                let bulk = max(business::storage_decilitres(config, good), 1);
                order.wanted = minimum(order.wanted, divide(room, bulk));
            }
            order.search = order.search && !equal(order.wanted, zero());
            if comptime!(matches!(parameters.market, MarketFlag::Input(_))) && order.search {
                order.purchasing_power = match comptime!(parameters.market) {
                    MarketFlag::Input(InputMarket::Construction) => {
                        enterprises::construction_budget(config, profiles, actor, control)
                    }
                    _ => enterprises::purchasing_power(
                        market.tables,
                        config,
                        profiles,
                        actor,
                        control,
                    ),
                };
            }
            if !kind.is_household() {
                order.purchasing_power =
                    positive(order.purchasing_power, unfunded_freight(config, actor));
            }
            if comptime!(quotes.purse == PurseRule::Earmarked)
                && business::merchant(actor)
                && good != good_word(Good::Construction)
            {
                order.purchasing_power = market::earmarks::spendable(
                    &buyer.retail,
                    good,
                    order.purchasing_power,
                    market::earmarks::restocking_visits(parameters),
                    control,
                );
            }
            order.search = order.search && !equal(order.purchasing_power, zero());
        }
        order
    }

    fn prepare_input(
        &mut self,
        sources: &Sources<'_, '_>,
        buyer: &Trader,
        good: u32,
        day: u32,
        control: &mut [u32],
    ) {
        let config = sources.market.config;
        let profiles = sources.market.profiles;
        let actor = &buyer.actor;
        let k = profiles.at(Ref::beside(actor.id())).kind();
        let mut search = !k.is_household()
            && (actor.first_input().extract(LOW_WORD) == good
                || actor.second_input().extract(LOW_WORD) == good);
        let mut wanted = ticks(
            business::batches_staffed(config, profiles, actor)
                * business::input_ticks_of(actor, good)
                * consumption::input_coverage(config, k.bits()),
            0u32,
        );
        if business::merchant(actor) {
            let position = market::positions::Position::of(&buyer.retail, good);
            search = good == k.bits() || position.stocks();
            wanted = market::earmarks::stock_target(config, profiles, buyer, good, day, control);
        }
        if !k.is_household()
            && actor.enterprise_model().extract(LOW_WORD) == 0
            && comptime!(config.home_production == HomeProduction::Available)
        {
            wanted = ProducerReplenishment::new(config, profiles, actor, k.bits(), good, control)
                .units(control);
        }
        if k.is_household()
            && (good == good_word(Good::Grain) || good == good_word(Good::Flour))
            && food::HomeKitchen::available(config, actor)
            && actor.living_members().extract(LOW_WORD) > 0
        {
            search = true;
            wanted = if good == good_word(Good::Grain) {
                home_production::seed_reserve(config, actor, control)
            } else {
                let days = food::HouseholdRation::shopping_days(config);
                let bread = stock_with_transit(actor, good_word(Good::Bread)).record(control);
                let needed = positive(times32(actor.food_need().extract(LOW_WORD), days), bread);
                let flour = food::HomeKitchen::of(config, actor).flour_for_bread(control, needed);
                minimum(
                    flour,
                    food::HomeKitchen::flour_capacity(config, actor, days),
                )
            };
        }
        if !k.is_household()
            && comptime!(
                config.home_production == HomeProduction::Available
                    && config.property == PropertyModel::Implicit
            )
            && good == good_word(Good::Wood)
            && actor.slots().extract(LOW_WORD) == 0
            && actor.plan().extract(LOW_WORD) > 0
            && !lt(actor.cash(), ticks(EXPANSION_CASH_FLOOR, 0))
        {
            let wood = ticks(WOOD_KEPT, 0);
            wanted = select(search, maximum(wanted, wood), wood);
            search = true;
        }
        if !k.is_household()
            && k.bits() != good_word(Good::Railway)
            && good == good_word(Good::Tools)
            && comptime!(config.home_production == HomeProduction::Available)
        {
            let tools = ticks(TOOLS_KEPT, 0);
            let kept = select(search, maximum(wanted, tools), tools);
            let machines = ticks(business::machine_shortfall(config, profiles, actor), 0);
            wanted = plus(kept, machines).record(control);
            search = true;
        }
        if (good == good_word(Good::Grain) || good == good_word(Good::Coal))
            && milling::historical(config, profiles, actor)
        {
            if good == good_word(Good::Coal) && milling::steam_eligible(actor) {
                search = true;
                wanted = maximum(
                    wanted,
                    ticks(comptime!(FlourMill::SteamMill.grain_per_batch()), 0),
                );
            }
            let days = if comptime!(config.home_production == HomeProduction::Available) {
                config.coverage + config.ring
            } else {
                consumption::input_coverage(config, k.bits())
            };
            wanted = minimum(
                wanted,
                milling::input_limit(profiles, actor, good, day, days),
            );
        }
        let operated = routing::operator_demand(
            config,
            profiles,
            sources.shops.actors,
            sources.networks,
            actor,
            good,
        );
        let held = stock_with_transit(actor, good).record(control);
        self.search = search || !equal(operated.wanted, zero());
        self.wanted = maximum(wanted, operated.wanted);
        self.needed = positive(operated.needed, held);
    }
}

#[derive(CubeType)]
pub(super) struct ProducerReplenishment {
    forecast: Ticks,
    trial: Ticks,
    capacity: Ticks,
    input: u32,
    profitable: bool,
}

#[cube]
impl ProducerReplenishment {
    pub(super) fn new(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        producer: &ActorView,
        output_good: u32,
        input_good: u32,
        control: &mut [u32],
    ) -> Self {
        let horizon = config.coverage + config.ring;
        let output = producer.output_ticks().extract(LOW_WORD);
        let demand_days = select(output_good == good_word(Good::Construction), 1u32, horizon);
        let forecast = divide(
            plus(
                times(producer.demand(), demand_days).record(control),
                ticks(output - 1, 0),
            )
            .record(control),
            max(output, 1),
        );
        ProducerReplenishment {
            forecast,
            trial: trial_packet(config, producer, output_good),
            capacity: times32(
                business::batches_staffed(config, profiles, producer),
                horizon,
            ),
            input: business::input_ticks_of(producer, input_good),
            profitable: comptime!(config.economy != Economy::Industrial)
                || config.price_response == 0
                || pricing::covers_batch(config, producer, output_good, control),
        }
    }

    pub(super) fn units(&self, control: &mut [u32]) -> Ticks {
        let forecast = select(self.profitable, self.forecast, zero());
        times(
            minimum(maximum(forecast, self.trial), self.capacity),
            self.input,
        )
        .record(control)
    }
}

#[cube]
pub fn trial_packet(config: &EconomyConfig, firm: &ActorView, good: u32) -> Ticks {
    let empty = comptime!(
        config.economy == Economy::Industrial
            && config.home_production == HomeProduction::Available
    ) && firm.code::<EnterpriseModel>().is(EnterpriseModel::Producer)
        && firm
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating)
        && !farming::is_farm(firm, good)
        && equal(firm.inventory(each_good(good)), zero())
        && equal(firm.pipeline(), zero());
    ticks(u32::cast_from(empty), 0)
}
