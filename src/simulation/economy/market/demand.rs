use crate::domain::{
    Economy, RetailAccount,
    enterprise::{EnterpriseModel, EnterpriseState, FoodAccess},
    food::{FlourMill, FoodIncome},
};
use crate::simulation::economy::*;
use crate::simulation::storage::codes::code_word;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum ConsumerReserves {
    Ledger,
    Capture,
    Cached,
}

#[derive(CubeType)]
pub(super) struct FoodSearchResult {
    pub seller: u32,
    pub seen_supply: bool,
    pub used_fallback: bool,
}

#[cube]
impl FoodSearchResult {
    pub(super) fn record(&self, ledger: &mut Ledger<'_>, buyer: u32, wanted: Ticks, budget: Ticks) {
        let access = if self.seller == NO_ACTOR && !equal(wanted, zero()) {
            select(
                self.seen_supply || equal(budget, zero()),
                code_word::<FoodAccess>(FoodAccess::Unaffordable),
                code_word::<FoodAccess>(FoodAccess::MissingSupply),
            )
        } else {
            select(
                self.used_fallback,
                code_word::<FoodAccess>(FoodAccess::MissingSupply),
                code_word::<FoodAccess>(FoodAccess::Satisfied),
            )
        };
        ledger.set_number(Field::FoodAccess, buyer, access);
        let regular = select(
            self.seller != NO_ACTOR && !self.used_fallback,
            self.seller + 1,
            ledger.number(Field::BreadShop, buyer),
        );
        ledger.set_number(Field::BreadShop, buyer, regular);
    }
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct PurchaseRequest {
    pub search: bool,
    pub wanted: Ticks,
    pub purchasing_power: Ticks,
}

#[cube]
impl PurchaseRequest {
    pub fn new(
        tables: &MarketTables,
        economy: &mut EconomyView<'_>,
        spatial: &Words,
        control: &mut [u32],
        parameters: &EconomyParameters,
        id: u32,
        #[comptime] quotes: pricing::QuoteSource,
    ) -> Self {
        Self::with_reserves(
            tables,
            economy,
            spatial,
            control,
            parameters,
            id,
            comptime!(quotes),
            comptime!(ConsumerReserves::Ledger),
        )
    }

    pub(super) fn with_reserves(
        tables: &MarketTables,
        economy: &mut EconomyView<'_>,
        spatial: &Words,
        control: &mut [u32],
        parameters: &EconomyParameters,
        id: u32,
        #[comptime] quotes: pricing::QuoteSource,
        #[comptime] reserves: ConsumerReserves,
    ) -> Self {
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        let good = parameters.traded_good();
        let cash = economy.ledger.value(Field::Cash, id);
        let mut order = PurchaseRequest {
            search: false,
            wanted: zero(),
            purchasing_power: cash,
        };
        match comptime!(parameters.market) {
            MarketFlag::Input(InputMarket::Construction) => {
                let ledger = &economy.ledger;
                let project = property::PropertySite::new(id).construction_due(ledger);
                let maintenance = select(
                    kind.output() == good_word(Good::Housing),
                    landlords::maintenance_due(ledger, id),
                    zero(),
                );
                order.wanted = plus(project, maintenance).record(control);
                order.search = !equal(order.wanted, zero());
            }
            MarketFlag::Input(_) => {
                order.prepare_input(economy, control, id, &kind, good, parameters.day);
            }
            MarketFlag::Consumer(_) => {
                let purchase =
                    consumption::HouseholdPurchase::new(&*economy, spatial, parameters, id);
                purchase.prepare(
                    tables,
                    control,
                    &mut order,
                    good,
                    comptime!(quotes),
                    comptime!(reserves),
                );
            }
            MarketFlag::Household => {
                order.search = kind.is_household();
                let ledger = &economy.ledger;
                let ration = food::HouseholdRation::new(ledger, id);
                let days = food::HouseholdRation::shopping_days(config);
                order.wanted = times32(ration.purchase(config, parameters), days);
                if food::HomeKitchen::available(ledger, id) {
                    let flour = ledger
                        .stock_with_transit(good_word(Good::Flour), id)
                        .record(control);
                    let usable = minimum(
                        minimum(order.wanted, flour),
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
                config.food_income == FoodIncome::PurchasingPower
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
                    && kind.output() == good_word(Good::Flour)
                    && !dealer
                    && economy.ledger.number(Field::FirstInput, id) == good;
                let units = select(
                    dealer,
                    economy.ledger.number(Field::OutputTicks, id),
                    economy.ledger.number(Field::InputTicks, id),
                );
                let replenishment_days = select(mill, 2u32, 1u32);
                let capacity = times32(economy.actors.capacity(id), units);
                let replenishment = times(capacity, replenishment_days).record(control);
                let rounds = config.grain_rounds;
                let lot = divide(
                    plus(
                        replenishment,
                        ticks(rounds - 1 - parameters.matching_round, 0),
                    )
                    .record(control),
                    rounds,
                );
                order.wanted = select(dealer || mill, minimum(order.wanted, lot), order.wanted);
            }
            order.search = order.search && !equal(order.wanted, zero());
            if comptime!(matches!(parameters.market, MarketFlag::Input(_))) && order.search {
                let policy = enterprises::FirmPolicy::new(id);
                order.purchasing_power = match comptime!(parameters.market) {
                    MarketFlag::Input(InputMarket::Construction) => {
                        policy.construction_budget(control, &*economy)
                    }
                    _ => policy.purchasing_power(tables, control, &*economy),
                };
            }
            if !kind.is_household() {
                order.purchasing_power = positive(
                    order.purchasing_power,
                    economy.ledger.value(Field::CartagePayable, id),
                );
            }
            order.search = order.search && !equal(order.purchasing_power, zero());
        }
        order
    }

    fn prepare_input(
        &mut self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        id: u32,
        k: &KernelActorKind,
        good: u32,
        day: u32,
    ) {
        let config = economy.ledger.config;
        let pricing = pricing::FirmPricing::new(id, k.output());
        let mut search = !k.is_household()
            && (economy.ledger.number(Field::FirstInput, id) == good
                || economy.ledger.number(Field::SecondInput, id) == good);
        let mut wanted = ticks(
            economy.actors.capacity(id)
                * economy.ledger.number(Field::InputTicks, id)
                * consumption::input_coverage(config, k.bits()),
            0u32,
        );
        if pricing::merchant(&economy.ledger, id) {
            let secondary = economy.ledger.value_at(
                pricing::retail_field(config, good, comptime!(RetailAccount::Demand)),
                id,
            );
            search = good == k.output() || !equal(secondary, zero());
            let forecast = maximum(economy.ledger.value(Field::Demand, id), ticks(1, 0));
            wanted = if good == k.output() {
                pricing.distributor_target(control, &*economy, forecast, day)
            } else {
                let coverage = pricing::MerchantCoverage::new(&economy.ledger, id, day);
                times(secondary, coverage.secondary_days(good)).record(control)
            };
        }
        if !k.is_household()
            && economy.ledger.number(Field::EnterpriseModel, id) == 0
            && comptime!(config.home_mode == Feature::Enabled)
        {
            wanted = ProducerReplenishment::new(control, &*economy, id, k.output())
                .units(control, comptime!(ReplenishmentMargin::Apply));
        }
        if k.is_household()
            && (good == good_word(Good::Grain) || good == good_word(Good::Flour))
            && food::HomeKitchen::available(&economy.ledger, id)
            && economy.ledger.number(Field::LivingMembers, id) > 0
        {
            search = true;
            wanted = if good == good_word(Good::Grain) {
                household_production::seed_reserve(&economy.ledger, control, id)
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
                config.home_mode == Feature::Enabled && config.property_mode == Feature::Disabled
            )
            && good == good_word(Good::Wood)
            && economy.ledger.number(Field::Slots, id) == 0
            && economy.ledger.number(Field::Plan, id) > 0
            && !lt(economy.ledger.value(Field::Cash, id), ticks(10_000, 0))
        {
            wanted = select(search, maximum(wanted, ticks(5, 0)), ticks(5, 0));
            search = true;
        }
        if !k.is_household()
            && k.bits() != good_word(Good::Railway)
            && good == good_word(Good::Tools)
            && comptime!(config.home_mode == Feature::Enabled)
        {
            wanted = select(search, maximum(wanted, ticks(2, 0)), ticks(2, 0));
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
            let days = if comptime!(config.home_mode == Feature::Enabled) {
                config.coverage + config.ring
            } else {
                consumption::input_coverage(config, k.bits())
            };
            wanted = minimum(wanted, milling::input_limit(&*economy, id, good, day, days));
        }
        let rail = railway::demand(economy, id, good);
        self.search = search || !equal(rail, zero());
        self.wanted = maximum(wanted, rail);
    }
}

#[derive(Clone, Copy)]
pub(super) enum ReplenishmentMargin {
    Apply,
    Ignore,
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
            capacity: times32(economy.actors.capacity(id), horizon),
            input: ledger.number(Field::InputTicks, id),
            profitable: comptime!(config.economy != Economy::Industrial)
                || config.price_response == 0
                || pricing::FirmPricing::new(id, output_good).covers_batch(control, ledger),
        }
    }

    pub(super) fn units(
        &self,
        control: &mut [u32],
        #[comptime] margin: ReplenishmentMargin,
    ) -> Ticks {
        let forecast = select(
            comptime!(matches!(margin, ReplenishmentMargin::Ignore)) || self.profitable,
            self.forecast,
            zero(),
        );
        times(
            minimum(maximum(forecast, self.trial), self.capacity),
            self.input,
        )
        .record(control)
    }
}

#[cube]
pub(in crate::simulation::economy) fn trial_packet(
    ledger: &Ledger<'_>,
    firm: u32,
    good: u32,
) -> Ticks {
    let config = ledger.config;
    let empty =
        comptime!(config.economy == Economy::Industrial && config.home_mode == Feature::Enabled)
            && ledger
                .code::<EnterpriseModel>(firm)
                .is(EnterpriseModel::Producer)
            && ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
            && !farming::FarmSite::new(firm, good).is_farm(ledger)
            && equal(ledger.value_at(good, firm), zero())
            && equal(ledger.value(Field::Pipeline, firm), zero());
    ticks(u32::cast_from(empty), 0)
}
