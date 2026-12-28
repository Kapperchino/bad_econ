use crate::households::consumption::{Allowance, Tip};
use crate::market::{
    assignment::LIMITLESS,
    eligibility::{Marketplace, Trader},
    purses::PurseRule,
    search::quotes::Shops,
};

use crate::*;
use bad_econ_core::table::Ref;
use bad_econ_domain::{
    Economy,
    enterprise::EnterpriseModel,
    food::{FlourMill, FoodIncome},
};
use bad_econ_world::{
    business,
    purses::{Budget, Fortune, Means, Restock},
    service::unfunded_freight,
    sidelines::kept_back,
    stock::{each_good, stock_with_transit},
    tables::{ActorView, BidTray},
};

const EXPANSION_CASH_FLOOR: u32 = 10_000;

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

#[cube]
fn change_of_each(cash: Ticks, members: u32, price: u32) -> u64 {
    let mean = min(
        quotient(native(cash), u64::cast_from(members)),
        u64::new(comptime!(i64::from(u32::MAX))),
    );
    let price = u64::cast_from(price);
    quotient(mean * price, 2 * mean + price)
}

#[derive(CubeType)]
pub struct PurchaseRequest {
    pub search: bool,
    pub wanted: Ticks,
    pub purchasing_power: Ticks,
    pub price: u32,
    pub limit: u32,
    pub needed: Ticks,
    pub restock: Restock,
    held: Ticks,
    cycle: Ticks,
}

#[cube]
impl PurchaseRequest {
    fn keep_to(&mut self, budget: &Budget, members: u32, price: u32) {
        let none = equal(budget.units, zero());
        let hopeful = ticks(u32::cast_from(members == 1), 0);
        self.wanted = minimum(self.wanted, maximum(budget.units, hopeful));
        self.purchasing_power = select(
            none,
            minimum(self.purchasing_power, ticks(price - 1, 0)),
            minimum(self.purchasing_power, budget.power),
        );
        self.search = self.search && !equal(self.wanted, zero());
    }

    pub(super) fn wait_to_restock(&mut self, fortune: &Fortune) {
        let due = lt(self.cycle, self.wanted) || equal(self.held, zero());
        #[comptime]
        match &fortune.spread {
            ComptimeOption::Some(_) => {
                let waiting = select(fortune.is_alone(), zero(), divide(self.cycle, 2));
                self.wanted = positive(self.wanted, waiting);
                self.search =
                    self.search && (!fortune.is_alone() || due) && !equal(self.wanted, zero());
            }
            ComptimeOption::None => self.search = self.search && due,
        }
    }

    pub(super) fn keep_change(
        &mut self,
        market: &Marketplace<'_>,
        parameters: &EconomyParameters,
        means: &Means,
        household: &ActorView,
        allowance: &Allowance,
        members: u32,
        control: &mut [u32],
    ) {
        let fortune = means.look(household);
        let good = parameters.traded_good();
        let opening = market.tables.opening_price(good - 1);
        let price = max(select(self.price > 0, self.price, opening), 1u32);
        #[comptime]
        match &fortune.spread {
            ComptimeOption::Some(_) => match comptime!(parameters.market) {
                MarketFlag::Household | MarketFlag::Consumer(ConsumerMarket::Fuel) => (),
                MarketFlag::Consumer(ConsumerMarket::Luxury) => {
                    let price = select(self.limit < comptime!(LIMITLESS), self.limit, price);
                    let plan = consumption::savings_plan(market.config, household, allowance.goal);
                    let savers = means.stocked_savers(&fortune, &plan, u64::cast_from(price));
                    let outlay = consumption::durable_outlay(market.config, good, savers.spare)
                        .record(control);
                    let sought = maximum(divide(outlay, price), ticks(savers.members, 0));
                    self.keep_to(
                        &Budget {
                            units: minimum(sought, savers.units),
                            power: savers.spare,
                        },
                        members,
                        price,
                    );
                }
                MarketFlag::Consumer(ConsumerMarket::Other) => {
                    let wanted = self.wanted.extract(LOW_WORD);
                    let price = select(self.limit < comptime!(LIMITLESS), self.limit, price);
                    let plan = consumption::savings_plan(market.config, household, allowance.goal);
                    let savers = means.stocked_savers(&fortune, &plan, u64::cast_from(price));
                    self.keep_to(
                        &fortune.replacement_budget(wanted, &savers, price),
                        members,
                        price,
                    );
                }
                _ => {
                    let cost = native(times(self.wanted, price).value);
                    self.purchasing_power =
                        fortune.buying_power(self.purchasing_power, cost, price);
                }
            },
            ComptimeOption::None => {
                let change = change_of_each(self.purchasing_power, members, price);
                let kept = narrowed(change * u64::cast_from(members - 1));
                let units = divide(positive(self.purchasing_power, kept), price);
                self.purchasing_power = times(units, price).value;
                self.search = self.search && !equal(units, zero());
            }
        }
    }

    fn unasked(buyer: &Trader) -> Self {
        PurchaseRequest {
            search: false,
            wanted: zero(),
            purchasing_power: buyer.actor.cash(),
            price: 0,
            limit: comptime!(LIMITLESS),
            needed: zero(),
            restock: Restock {
                target: zero(),
                cycle: zero(),
            },
            held: zero(),
            cycle: zero(),
        }
    }

    pub(super) fn of_household(
        sources: &Sources<'_, '_>,
        parameters: &EconomyParameters,
        buyer: &Trader,
        means: &Means,
        tip: &Tip,
        allowance: &Allowance,
        control: &mut [u32],
    ) -> Self {
        let market = sources.market;
        let config = market.config;
        let household = &buyer.actor;
        let good = parameters.traded_good();
        let mut order = Self::unasked(buyer);
        match comptime!(parameters.market) {
            MarketFlag::Consumer(_) => {
                consumption::HouseholdPurchase::new(market, sources.shops, parameters, buyer)
                    .prepare(&mut order, good, tip, allowance, control);
            }
            MarketFlag::Household => {
                order.prepare_bread(config, parameters, household, means, control);
                order.price = select(tip.price > 0, tip.price, order.price);
            }
            MarketFlag::Input(InputMarket::Construction) => {
                order.search = true;
                order.wanted = property::construction_due(household);
            }
            _ => order.prepare_kitchen(config, household, good, control),
        }
        let held = stock_with_transit(household, good).record(control);
        if comptime!(
            config.food.income == FoodIncome::PurchasingPower
                && matches!(
                    parameters.market,
                    MarketFlag::Input(InputMarket::Flour) | MarketFlag::Household
                )
        ) {
            let daily = food::HouseholdRation::of(household).purchase(config, parameters);
            let cycle = times32(daily, config.coverage);
            order.held = held;
            order.cycle = match comptime!(parameters.market) {
                MarketFlag::Household => cycle,
                _ => food::HomeKitchen::of(config, household).flour_for_bread(control, cycle),
            };
        }
        order.wanted = match comptime!(parameters.market) {
            MarketFlag::Household => {
                order.restock.target = order.wanted;
                order.restock.cycle = order.cycle;
                let budget = means.order(
                    household.id().row(),
                    good,
                    &order.restock,
                    held,
                    order.price,
                );
                order.cycle = select(means.shared(), zero(), order.cycle);
                order.purchasing_power = minimum(order.purchasing_power, budget.power);
                budget.units
            }
            MarketFlag::Consumer(ConsumerMarket::Fuel) => {
                let coal = stock_with_transit(household, good_word(Good::Coal)).record(control);
                let wood = stock_with_transit(household, good_word(Good::Wood)).record(control);
                let target = order.restock.target;
                let heat = plus(
                    times(minimum(coal, target), 2).record(control),
                    minimum(wood, target),
                )
                .record(control);
                let budget = means.order(
                    household.id().row(),
                    good,
                    &order.restock,
                    heat,
                    order.price,
                );
                order.purchasing_power = minimum(order.purchasing_power, budget.power);
                budget.units
            }
            _ => positive(order.wanted, held),
        };
        order.search =
            order.search && !equal(order.wanted, zero()) && !equal(order.purchasing_power, zero());
        order
    }

    fn prepare_bread(
        &mut self,
        config: &EconomyConfig,
        parameters: &EconomyParameters,
        household: &ActorView,
        means: &Means,
        control: &mut [u32],
    ) {
        self.search = true;
        self.price = household.food_price().extract(LOW_WORD);
        let ration = food::HouseholdRation::of(household);
        self.needed = means.bread_needed(
            household.id().row(),
            ticks(ration.minimum(), 0),
            household.inventory(each_good(good_word(Good::Bread))),
        );
        let days = food::HouseholdRation::shopping_days(config);
        self.wanted = times32(ration.purchase(config, parameters), days);
        if food::HomeKitchen::available(config, household) {
            let flour = stock_with_transit(household, good_word(Good::Flour)).record(control);
            let expected = select(parameters.early_round(), self.wanted, flour);
            let usable = minimum(
                minimum(self.wanted, expected),
                food::HomeKitchen::flour_capacity(config, household, days),
            );
            let bakeable = food::HomeKitchen::of(config, household).bread_from_flour(usable);
            self.wanted = maximum(ticks(ration.minimum(), 0), positive(self.wanted, bakeable));
        }
    }

    fn prepare_kitchen(
        &mut self,
        config: &EconomyConfig,
        household: &ActorView,
        good: u32,
        control: &mut [u32],
    ) {
        self.purchasing_power = positive(
            self.purchasing_power,
            business::cost(config, business::construction_commitment(household)),
        );
        if food::HomeKitchen::available(config, household)
            && household.living_members().extract(LOW_WORD) > 0
        {
            self.search = true;
            self.wanted = if good == good_word(Good::Grain) {
                home_production::seed_reserve(config, household, control)
            } else {
                let days = food::HouseholdRation::shopping_days(config);
                let bread = stock_with_transit(household, good_word(Good::Bread)).record(control);
                let needed = positive(
                    times32(household.food_need().extract(LOW_WORD), days),
                    bread,
                );
                let flour =
                    food::HomeKitchen::of(config, household).flour_for_bread(control, needed);
                minimum(
                    flour,
                    food::HomeKitchen::flour_capacity(config, household, days),
                )
            };
        }
    }

    pub(super) fn of_firm(
        sources: &Sources<'_, '_>,
        parameters: &EconomyParameters,
        buyer: &Trader,
        #[comptime] purse: PurseRule,
        control: &mut [u32],
    ) -> Self {
        let market = sources.market;
        let config = market.config;
        let profiles = market.profiles;
        let actor = &buyer.actor;
        let kind = profiles.at(Ref::beside(actor.id())).kind();
        let good = parameters.traded_good();
        let mut order = Self::unasked(buyer);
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
            _ => order.prepare_input(sources, buyer, good, parameters.day, control),
        }
        let held = stock_with_transit(actor, good).record(control);
        order.wanted = positive(order.wanted, held);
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
        if order.search {
            order.purchasing_power = match comptime!(parameters.market) {
                MarketFlag::Input(InputMarket::Construction) => {
                    enterprises::construction_budget(config, profiles, actor, control)
                }
                _ => enterprises::purchasing_power(market.tables, config, profiles, actor, control),
            };
        }
        order.purchasing_power = positive(order.purchasing_power, unfunded_freight(config, actor));
        if comptime!(purse == PurseRule::Earmarked)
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
        let mut search = actor.first_input().extract(LOW_WORD) == good
            || actor.second_input().extract(LOW_WORD) == good;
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
        if actor.enterprise_model().extract(LOW_WORD) == 0
            && comptime!(config.home_production == HomeProduction::Available)
        {
            wanted = replenishment(config, profiles, actor, k.bits(), good, control);
        }
        if comptime!(
            config.home_production == HomeProduction::Available
                && config.property == PropertyModel::Implicit
        ) && good == good_word(Good::Wood)
            && actor.slots().extract(LOW_WORD) == 0
            && actor.plan().extract(LOW_WORD) > 0
            && !lt(
                actor.cash(),
                times32(
                    profiles.at(Ref::beside(actor.id())).firms(),
                    EXPANSION_CASH_FLOOR,
                ),
            )
        {
            let wood = kept_back(profiles, actor, good);
            wanted = select(search, maximum(wanted, wood), wood);
            search = true;
        }
        if k.bits() != good_word(Good::Railway)
            && good == good_word(Good::Tools)
            && comptime!(config.home_production == HomeProduction::Available)
        {
            let tools = kept_back(profiles, actor, good);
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

#[cube]
fn replenishment(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    producer: &ActorView,
    output_good: u32,
    input_good: u32,
    control: &mut [u32],
) -> Ticks {
    let horizon = config.coverage + config.ring;
    let output = producer.output_ticks().extract(LOW_WORD);
    let demand_days = select(output_good == good_word(Good::Construction), 1u32, horizon);
    let batches = divide(
        plus(
            times(producer.demand(), demand_days).record(control),
            ticks(output - 1, 0),
        )
        .record(control),
        max(output, 1),
    );
    let profitable = comptime!(config.economy != Economy::Industrial)
        || config.price_response == 0
        || pricing::covers_batch(config, producer, output_good, control);
    let forecast = select(profitable, batches, zero());
    let capacity = times32(
        business::batches_staffed(config, profiles, producer),
        horizon,
    );
    times(
        minimum(
            maximum(
                forecast,
                trial_packet(
                    config,
                    producer,
                    output_good,
                    profiles.at(Ref::beside(producer.id())).firms(),
                ),
            ),
            capacity,
        ),
        business::input_ticks_of(producer, input_good),
    )
    .record(control)
}

#[cube]
pub fn trial_packet(config: &EconomyConfig, firm: &ActorView, good: u32, firms: u32) -> Ticks {
    let trying = comptime!(
        config.economy == Economy::Industrial
            && config.home_production == HomeProduction::Available
    ) && firm.code::<EnterpriseModel>().is(EnterpriseModel::Producer)
        && eligibility::operating(firm)
        && !farming::is_farm(firm, good);
    let held = plus(firm.inventory(each_good(good)), firm.pipeline()).value;
    let batch = max(firm.output_ticks().extract(LOW_WORD), 1);
    let stocked = CheckedTicks::ceiling_ratio(held, 1, batch).value;
    select(trying, positive(ticks(firms, 0), stocked), zero())
}
