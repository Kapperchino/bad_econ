use crate::market::{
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
use bad_econ_world::{columns::input_ticks_of, tables::BidTray};

const EXPANSION_CASH_FLOOR: u32 = 10_000;
const EXPANSION_WOOD_UNITS: u32 = 5;
const HOME_FIRM_TOOL_UNITS: u32 = 2;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct ConsumerQuotes {
    pub(crate) source: QuoteSource,
    pub(crate) purse: PurseRule,
}

#[derive(CubeType)]
pub struct Sources<'a, 'b> {
    tables: &'a MarketTables,
    shops: &'a Shops<'b>,
    networks: &'a routing::Networks,
}

#[cube]
impl<'a, 'b> Sources<'a, 'b> {
    pub fn new(
        tables: &'a MarketTables,
        shops: &'a Shops<'b>,
        networks: &'a routing::Networks,
    ) -> Self {
        Sources::<'a, 'b> {
            tables,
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
    pub fn none() -> Self {
        PurchaseRequest {
            search: false,
            wanted: zero(),
            purchasing_power: zero(),
            price: 0u32,
            needed: zero(),
        }
    }

    pub fn new(
        sources: &Sources<'_, '_>,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        id: u32,
        #[comptime] purse: PurseRule,
    ) -> Self {
        Self::with_quotes(
            sources,
            economy,
            control,
            parameters,
            id,
            comptime!(ConsumerQuotes {
                source: QuoteSource::FromLedger,
                purse,
            }),
        )
    }

    pub(super) fn with_quotes(
        sources: &Sources<'_, '_>,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        id: u32,
        #[comptime] quotes: ConsumerQuotes,
    ) -> Self {
        let config = economy.ledger.config;
        let kind = economy.profiles.at(Ref::new(id)).kind();
        let good = parameters.traded_good();
        let cash = economy.ledger.value(Field::Cash, id);
        let mut order = PurchaseRequest {
            search: false,
            wanted: zero(),
            purchasing_power: cash,
            price: 0,
            needed: zero(),
        };
        match comptime!(parameters.market) {
            MarketFlag::Input(InputMarket::Construction) => {
                let upkeep = property::premises::maintenance_due(&*economy, id);
                let ledger = &economy.ledger;
                let project = property::PropertySite::new(id).construction_due(ledger);
                let maintenance = select(
                    kind.bits() == good_word(Good::Housing),
                    landlords::maintenance_due(ledger, id),
                    upkeep,
                );
                order.wanted = plus(project, maintenance).record(control);
                order.search = !equal(order.wanted, zero());
            }
            MarketFlag::Input(_) => {
                order.prepare_input(economy, sources.networks, control, id, good, parameters.day);
            }
            MarketFlag::Consumer(_) => {
                let purchase =
                    consumption::HouseholdPurchase::new(&*economy, sources.shops, parameters, id);
                purchase.prepare(sources.tables, control, &mut order, good, comptime!(quotes));
            }
            MarketFlag::Household => {
                order.search = kind.is_household();
                let ledger = &economy.ledger;
                order.price = ledger.number(Field::FoodPrice, id);
                order.needed = positive(
                    ticks(food::HouseholdRation::new(ledger, id).minimum(), 0),
                    ledger.value(Field::Bread, id),
                );
                let ration = food::HouseholdRation::new(ledger, id);
                let days = food::HouseholdRation::shopping_days(config);
                order.wanted = times32(ration.purchase(config, parameters), days);
                if food::HomeKitchen::available(ledger, id) {
                    let flour = ledger
                        .stock_with_transit(good_word(Good::Flour), id)
                        .record(control);
                    let expected = select(parameters.early_round(), order.wanted, flour);
                    let usable = minimum(
                        minimum(order.wanted, expected),
                        food::HomeKitchen::flour_capacity(ledger, id, days),
                    );
                    let bakeable = food::HomeKitchen::new(ledger, id).bread_from_flour(usable);
                    order.wanted =
                        maximum(ticks(ration.minimum(), 0), positive(order.wanted, bakeable));
                }
            }
            _ => (),
        }
        if good > 0 {
            let held = economy.ledger.stock_with_transit(good, id).record(control);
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
                let daily =
                    food::HouseholdRation::new(&economy.ledger, id).purchase(config, parameters);
                let cycle = times32(daily, config.coverage);
                let reorder_gap = if good == good_word(Good::Flour) {
                    food::HomeKitchen::new(&economy.ledger, id).flour_for_bread(control, cycle)
                } else {
                    cycle
                };
                order.search = order.search && (lt(reorder_gap, gap) || equal(held, zero()));
            }
            order.wanted = gap;
            if comptime!(parameters.market == MarketFlag::Input(InputMarket::Grain)) {
                let dealer = pricing::distributor(&economy.ledger, id);
                let mill = comptime!(config.economy == Economy::Industrial)
                    && kind.bits() == good_word(Good::Flour)
                    && !dealer
                    && economy.ledger.number(Field::FirstInput, id) == good;
                let units = select(
                    dealer,
                    economy.ledger.number(Field::OutputTicks, id),
                    economy.ledger.number(Field::FirstInputTicks, id),
                );
                let replenishment_days = select(mill, 2u32, 1u32);
                let handled = select(
                    dealer,
                    firms::batches_staffed(&*economy, id),
                    firms::staffing(&*economy, id),
                );
                let capacity = times32(handled, units);
                let replenishment = times(capacity, replenishment_days).record(control);
                let bought = select(mill, economy.ledger.value(Field::Purchased, id), zero());
                let lot = positive(replenishment, bought);
                let collected =
                    dealer && sources.shops.trays.at(Ref::<BidTray>::new(id)).collected() > 0;
                order.wanted = select(
                    collected,
                    zero(),
                    select(dealer || mill, minimum(order.wanted, lot), order.wanted),
                );
            }
            if pricing::merchant(&economy.ledger, id) && good != good_word(Good::Construction) {
                let room = select(
                    property::premises::neglected(&*economy, id),
                    zero(),
                    positive(
                        firms::storage_capacity(&*economy, id),
                        firms::storage_used(&*economy, control, id),
                    ),
                );
                let bulk = max(firms::storage_decilitres(config, good), 1);
                order.wanted = minimum(order.wanted, divide(room, bulk));
            }
            order.search = order.search && !equal(order.wanted, zero());
            if comptime!(matches!(parameters.market, MarketFlag::Input(_))) && order.search {
                let policy = enterprises::FirmPolicy::new(id);
                order.purchasing_power = match comptime!(parameters.market) {
                    MarketFlag::Input(InputMarket::Construction) => {
                        policy.construction_budget(control, &*economy)
                    }
                    _ => policy.purchasing_power(sources.tables, control, &*economy),
                };
            }
            if !kind.is_household() {
                order.purchasing_power = positive(
                    order.purchasing_power,
                    economy.ledger.value(Field::CartagePayable, id),
                );
            }
            if comptime!(quotes.purse == PurseRule::Earmarked)
                && pricing::merchant(&economy.ledger, id)
                && good != good_word(Good::Construction)
            {
                order.purchasing_power = market::earmarks::spendable(
                    &economy.ledger,
                    control,
                    id,
                    good,
                    order.purchasing_power,
                    market::earmarks::restocking_visits(parameters),
                );
            }
            order.search = order.search && !equal(order.purchasing_power, zero());
        }
        order
    }

    fn prepare_input(
        &mut self,
        economy: &mut EconomyView<'_>,
        networks: &routing::Networks,
        control: &mut [u32],
        id: u32,
        good: u32,
        day: u32,
    ) {
        let config = economy.ledger.config;
        let k = economy.profiles.at(Ref::new(id)).kind();
        let mut search = !k.is_household()
            && (economy.ledger.number(Field::FirstInput, id) == good
                || economy.ledger.number(Field::SecondInput, id) == good);
        let mut wanted = ticks(
            firms::batches_staffed(&*economy, id)
                * input_ticks_of(&economy.ledger, id, good)
                * consumption::input_coverage(config, k.bits()),
            0u32,
        );
        if pricing::merchant(&economy.ledger, id) {
            let position = market::positions::Position::load(&economy.ledger, id, good);
            search = good == k.bits() || position.stocks();
            wanted = market::earmarks::stock_target(&*economy, control, id, good, day);
        }
        if !k.is_household()
            && economy.ledger.number(Field::EnterpriseModel, id) == 0
            && comptime!(config.home_production == HomeProduction::Available)
        {
            wanted =
                ProducerReplenishment::new(control, &*economy, id, k.bits(), good).units(control);
        }
        if k.is_household()
            && (good == good_word(Good::Grain) || good == good_word(Good::Flour))
            && food::HomeKitchen::available(&economy.ledger, id)
            && economy.ledger.number(Field::LivingMembers, id) > 0
        {
            search = true;
            wanted = if good == good_word(Good::Grain) {
                home_production::seed_reserve(&economy.ledger, control, id)
            } else {
                let days = food::HouseholdRation::shopping_days(config);
                let bread = economy
                    .ledger
                    .stock_with_transit(good_word(Good::Bread), id)
                    .record(control);
                let needed = positive(
                    times32(economy.ledger.number(Field::FoodNeed, id), days),
                    bread,
                );
                let flour =
                    food::HomeKitchen::new(&economy.ledger, id).flour_for_bread(control, needed);
                minimum(
                    flour,
                    food::HomeKitchen::flour_capacity(&economy.ledger, id, days),
                )
            };
        }
        if !k.is_household()
            && comptime!(
                config.home_production == HomeProduction::Available
                    && config.property == PropertyModel::Implicit
            )
            && good == good_word(Good::Wood)
            && economy.ledger.number(Field::Slots, id) == 0
            && economy.ledger.number(Field::Plan, id) > 0
            && !lt(
                economy.ledger.value(Field::Cash, id),
                ticks(EXPANSION_CASH_FLOOR, 0),
            )
        {
            let wood = ticks(EXPANSION_WOOD_UNITS, 0);
            wanted = select(search, maximum(wanted, wood), wood);
            search = true;
        }
        if !k.is_household()
            && k.bits() != good_word(Good::Railway)
            && good == good_word(Good::Tools)
            && comptime!(config.home_production == HomeProduction::Available)
        {
            let tools = ticks(HOME_FIRM_TOOL_UNITS, 0);
            let kept = select(search, maximum(wanted, tools), tools);
            let machines = ticks(firms::machine_shortfall(&*economy, id), 0);
            wanted = plus(kept, machines).record(control);
            search = true;
        }
        if (good == good_word(Good::Grain) || good == good_word(Good::Coal))
            && milling::historical(&*economy, id)
        {
            if good == good_word(Good::Coal) && milling::steam_eligible(&*economy, id) {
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
            wanted = minimum(wanted, milling::input_limit(&*economy, id, good, day, days));
        }
        let operated = routing::operator_demand(&*economy, networks, id, good);
        let held = economy.ledger.stock_with_transit(good, id).record(control);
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
        control: &mut [u32],
        economy: &EconomyView<'_>,

        id: u32,
        output_good: u32,
        input_good: u32,
    ) -> Self {
        let ledger = &economy.ledger;
        let config = ledger.config;
        let horizon = config.coverage + config.ring;
        let output = ledger.number(Field::OutputTicks, id);
        let demand_days = select(output_good == good_word(Good::Construction), 1u32, horizon);
        let forecast = divide(
            plus(
                times(ledger.value(Field::Demand, id), demand_days).record(control),
                ticks(output - 1, 0),
            )
            .record(control),
            max(output, 1),
        );
        ProducerReplenishment {
            forecast,
            trial: trial_packet(ledger, id, output_good),
            capacity: times32(firms::batches_staffed(economy, id), horizon),
            input: input_ticks_of(ledger, id, input_good),
            profitable: comptime!(config.economy != Economy::Industrial)
                || config.price_response == 0
                || pricing::FirmPricing::new(id, output_good).covers_batch(control, ledger),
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
pub fn trial_packet(ledger: &Ledger<'_>, firm: u32, good: u32) -> Ticks {
    let config = ledger.config;
    let empty = comptime!(
        config.economy == Economy::Industrial
            && config.home_production == HomeProduction::Available
    ) && ledger
        .code::<EnterpriseModel>(firm)
        .is(EnterpriseModel::Producer)
        && ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating)
        && !farming::FarmSite::new(firm, good).is_farm(ledger)
        && equal(
            ledger.good_value(GoodAccount::Inventory, good, firm),
            zero(),
        )
        && equal(ledger.value(Field::Pipeline, firm), zero());
    ticks(u32::cast_from(empty), 0)
}
