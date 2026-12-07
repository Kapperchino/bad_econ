use super::ENTRY_CAPITAL;
use crate::domain::{
    Field, Good, Scenario, State, Technique,
    enterprise::{EnterpriseModel, EnterpriseState},
    food::FlourMill,
    industry::Recipe,
};
use crate::simulation::economy::configuration::{EconomyConfig, Feature, MarketTables};
use crate::simulation::registry::request::{KernelRequest, RequestKind, RequestWord};
use crate::simulation::storage::codes::{field_word, good_word};
use crate::simulation::storage::spatial::SpatialView;
use crate::simulation::storage::state::*;
use crate::simulation::storage::tiles::Words;
use crate::simulation::storage::words::*;
use crate::simulation::system::Members;
use anyhow::{Context, anyhow};
use cubecl::prelude::*;

const NO_QUOTE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum EntryQuoteMode {
    Cached,
    #[cfg_attr(not(test), allow(dead_code))]
    Sampled,
}

pub(in crate::simulation) struct EntryPlan {
    pub owner: usize,
    pub good: Good,
    pub position: crate::domain::Position,
    pub model: EnterpriseModel,
    pub recipe: Recipe,
    pub price: u64,
    pub first_cost: u64,
    pub second_cost: u64,
    pub mill_steam_access: u64,
}

impl EntryPlan {
    pub fn new(
        state: &State,
        scenario: &Scenario,
        owner: usize,
        request: RequestWord,
    ) -> anyhow::Result<Self> {
        let plan = match request.kind() {
            Some(RequestKind::Produce) => Self::producing(state, scenario, owner, request)?,
            Some(
                kind @ (RequestKind::ProducerEntry
                | RequestKind::DistributorEntry
                | RequestKind::StoreEntry),
            ) => Self::sourced(state, scenario, owner, request, sourced_model(kind))?,
            _ => Err(anyhow!("unsupported enterprise entry request"))?,
        };
        plan.admitted(state, scenario)
    }

    fn producing(
        state: &State,
        scenario: &Scenario,
        owner: usize,
        request: RequestWord,
    ) -> anyhow::Result<Self> {
        let config = scenario.config();
        let good = Good::try_from(request.bits())?;
        Ok(Self {
            owner,
            good,
            position: state.actors.at(owner).position,
            model: EnterpriseModel::Producer,
            recipe: match good {
                Good::Flour if config.historical_mills() => {
                    FlourMill::TraditionalWindmill.recipe(config)
                }
                _ => Recipe {
                    technique: Technique::new(240, 20, 20)?,
                    inputs: good.inputs(),
                },
            },
            mill_steam_access: 0,
            price: state
                .get(Field::Price, owner)
                .max(u64::from(config.prices[2])),
            first_cost: state.get(Field::ReplacementCost, owner),
            second_cost: 0,
        })
    }

    fn sourced(
        state: &State,
        scenario: &Scenario,
        owner: usize,
        request: RequestWord,
        model: EnterpriseModel,
    ) -> anyhow::Result<Self> {
        let config = scenario.config();
        let first_cost = state.get(Field::ReplacementCost, owner);
        let source = request
            .checked_target()
            .context("missing enterprise reference")?;
        let actor = state
            .actors
            .get(source)
            .context("unknown enterprise reference")?;
        let output = actor.kind.good().context("unknown enterprise output")?;
        let good = match (model, output) {
            (EnterpriseModel::Store, Good::Grain) => Good::Bread,
            _ => output,
        };
        let recipe = match model {
            EnterpriseModel::Distributor | EnterpriseModel::Store => Recipe {
                technique: Technique::new(60, 0, 24)?,
                inputs: [None, None],
            },
            EnterpriseModel::Producer if good == Good::Flour && config.historical_mills() => {
                FlourMill::TraditionalWindmill.recipe(config)
            }
            EnterpriseModel::Producer => {
                let input = |field| match state.get(field, source) {
                    0 => Ok(None),
                    index => Good::try_from(index as u32).map(Some),
                };
                Recipe {
                    technique: Technique::new(
                        state.get(Field::BasicLaborMinutes, source) as u32,
                        state.get(Field::BasicInputTicks, source) as u32,
                        state.get(Field::BasicOutputTicks, source) as u32,
                    )?,
                    inputs: [
                        input(Field::BasicFirstInput)?,
                        input(Field::BasicSecondInput)?,
                    ],
                }
            }
        };
        Ok(Self {
            owner,
            good,
            position: match model {
                EnterpriseModel::Producer => actor.position,
                EnterpriseModel::Distributor | EnterpriseModel::Store => {
                    state.actors.at(owner).position
                }
            },
            model,
            recipe,
            price: match model {
                EnterpriseModel::Producer => state.get(Field::Price, source),
                EnterpriseModel::Distributor | EnterpriseModel::Store => {
                    first_cost * 1250 / 1000
                        + u64::from(
                            60 * config.wage + config.rent.map_or(0, |rent| rent.firm_daily),
                        )
                        .div_ceil(24)
                }
            },
            first_cost,
            second_cost: state.get(Field::SecondInputCost, owner),
            mill_steam_access: match (model, good) {
                (EnterpriseModel::Producer, Good::Flour) => {
                    state.get(Field::MillSteamAccess, source)
                }
                _ => 0,
            },
        })
    }

    fn landowner_site(&self, state: &State, scenario: &Scenario) -> bool {
        scenario.config().property.as_ref().is_none_or(|property| {
            property.region(self.position).is_ok_and(|region| {
                property.regions[region].landowner == state.actors.at(self.owner).identity
            })
        })
    }

    fn admitted(self, state: &State, scenario: &Scenario) -> anyhow::Result<Self> {
        let config = scenario.config();
        let owner = self.owner;
        match state.actors.kind(owner).is_household()
            && state.get(Field::Cash, owner) >= u64::from(ENTRY_CAPITAL)
            && state.get(Field::RentArrears, owner) == 0
            && self.landowner_site(state, scenario)
            && (u64::from(config.minimum_price)..=u64::from(config.maximum_price))
                .contains(&self.price)
        {
            true => Ok(self),
            false => Err(anyhow!(
                "enterprise entry lacks invested funds or a valid quote: owner {owner}, cash {}, arrears {}, quote {}",
                state.get(Field::Cash, owner),
                state.get(Field::RentArrears, owner),
                self.price,
            )),
        }
    }
}

fn sourced_model(kind: RequestKind) -> EnterpriseModel {
    match kind {
        RequestKind::ProducerEntry => EnterpriseModel::Producer,
        RequestKind::DistributorEntry => EnterpriseModel::Distributor,
        _ => EnterpriseModel::Store,
    }
}

#[cube]
fn firm_at(firms: &SpatialView, offset: u32) -> u32 {
    firms.firm(offset % max(firms.firm_count(), 1))
}

#[cube]
pub(super) fn purchase(
    economy: &EconomyView<'_>,
    spatial: &Words,
    buyer: u32,
    day: u32,
    available: Ticks,
) -> u32 {
    let config = economy.ledger.config;
    let owner = economy.actors.owner(buyer);
    let draw = economy.actors.expansion_draw(buyer);
    let product = economy.actors.kind(buyer).bits();
    let model = economy.ledger.number(Field::EnterpriseModel, buyer);
    let mut related = 0u32;
    let mut fallback = 0u32;
    let start = buyer + draw + (day / 30) * 17;
    let firms = SpatialView::new(spatial, config);
    for sample in 0..min(32u32, firms.firm_count()) {
        let site = firm_at(&firms, start + sample);
        let status = economy.ledger.code::<EnterpriseState>(site);
        let cash = economy.ledger.value(Field::Cash, site);
        if related == 0
            && site < RequestWord::PAYLOAD_MASK
            && economy.actors.owner(site) != owner
            && (status.is(EnterpriseState::Operating) || status.is(EnterpriseState::Dormant))
            && !lt(available, maximum(ticks(1, 0), divide(cash, 2)))
        {
            let request = KernelRequest::targeting(RequestKind::Purchase, site).bits();
            let similar = economy.actors.kind(site).bits() == product
                && economy.ledger.number(Field::EnterpriseModel, site) == model;
            related = select(similar, request, related);
            fallback = select(fallback == 0, request, fallback);
        }
    }
    select(related > 0, related, fallback)
}

#[cube]
fn input_price(
    economy: &EconomyView<'_>,
    spatial: &Words,
    site: u32,
    good: u32,
    quantity: u32,
    day: u32,
) -> u32 {
    let config = economy.ledger.config;
    let mut price = u32::new(comptime!(i64::from(NO_QUOTE)));
    if good == 0 {
        price = 0;
    }
    if good > 0 {
        let firms = SpatialView::new(spatial, config);
        for sample in 0..min(32u32, firms.firm_count()) {
            let supplier = firm_at(&firms, site + day * 17 + sample);
            let kind = economy.actors.kind(supplier).bits();
            let stock = economy.ledger.value_at(good, supplier);
            if kind == good
                && economy
                    .ledger
                    .code::<EnterpriseModel>(supplier)
                    .is(EnterpriseModel::Producer)
                && economy
                    .ledger
                    .code::<EnterpriseState>(supplier)
                    .is(EnterpriseState::Operating)
                && !lt(stock, ticks(quantity, 0))
                && economy.actors.distance(site, supplier) <= config.search_radius
            {
                price = min(price, economy.ledger.number(Field::Price, supplier));
            }
        }
    }
    price
}

#[cube]
fn cached_quote(config: &EconomyConfig, source: u32, slot: u32) -> u32 {
    2 * config.actors + 2 * source + slot
}

#[cube]
pub(super) fn prepare_quotes(
    economy: &EconomyView<'_>,
    spatial: &Words,
    quotes: &mut Words,
    day: u32,
    members: &Members,
) {
    let config = economy.ledger.config;
    let member = members.item;
    let firms = SpatialView::new(spatial, config);
    if member < firms.firm_count() {
        let source = firm_at(&firms, member);
        let inputs = economy.ledger.number(Field::BasicInputTicks, source);
        #[unroll]
        for slot in 0..2u32 {
            let good = economy
                .ledger
                .number_at(field_word(Field::BasicFirstInput) + slot, source);
            quotes.set(
                cached_quote(config, source, slot),
                input_price(economy, spatial, source, good, inputs, day),
            );
        }
    }
}

#[cube]
pub(in crate::simulation) fn discover(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    quotes: &Words,
    owner: u32,
    day: u32,
    #[comptime] quote_mode: EntryQuoteMode,
) -> u32 {
    let config = economy.ledger.config;
    let cash = economy.ledger.value(Field::Cash, owner);
    let members = crate::simulation::enterprise::founder_shares(&*economy, owner);
    let investment = divide(divide(cash, members), 2);
    let wage = config.starting_wage;
    let construction = crate::simulation::economy::market::construction::cost(
        tables,
        comptime!(crate::domain::property::CONSTRUCTION_WORK_PER_PLOT),
    );
    let mut selected = 0;
    let mut best = zero();
    let mut first_cost = 0;
    let mut second_cost = 0;
    let firms = SpatialView::new(spatial, config);
    for sample in 0..min(32u32, firms.firm_count()) {
        let source = firm_at(&firms, owner + day * 17 + sample);
        let kind = economy.actors.kind(source).bits();
        let active = economy
            .ledger
            .code::<EnterpriseState>(source)
            .is(EnterpriseState::Operating);
        let producer = economy
            .ledger
            .code::<EnterpriseModel>(source)
            .is(EnterpriseModel::Producer);
        if kind > 0
            && active
            && (producer
                || (comptime!(config.separate_stores == Feature::Enabled)
                    && economy
                        .ledger
                        .code::<EnterpriseModel>(source)
                        .is(EnterpriseModel::Distributor)))
            && economy.actors.distance(owner, source) <= config.search_radius
        {
            let price = economy.ledger.number(Field::Price, source);
            if producer && economy.actors.geographic_capacity(source) > 0 {
                let inputs = economy.ledger.number(Field::BasicInputTicks, source);
                let first = entry_quote(
                    &*economy, spatial, quotes, source, inputs, day, 0, quote_mode,
                );
                let second = entry_quote(
                    &*economy, spatial, quotes, source, inputs, day, 1, quote_mode,
                );
                if first < NO_QUOTE && second < NO_QUOTE {
                    let labor = economy.ledger.number(Field::BasicLaborMinutes, source);
                    let output = economy.ledger.number(Field::BasicOutputTicks, source);
                    let seasonal = config.home.harvest_days < 365
                        && (kind == good_word(Good::Grain)
                            || kind == good_word(Good::Flax)
                            || kind == good_word(Good::Cotton)
                            || kind == good_word(Good::Dye));
                    let work_days = select(
                        seasonal,
                        crate::simulation::economy::production::farming::CropCalendar::new(config)
                            .paid_days(kind),
                        365u32,
                    );
                    let payroll = divide(times32(labor * wage, work_days), 365);
                    let cost = plus(
                        plus(payroll, times32(inputs, first + second)).value,
                        ticks(config.firm_rent, 0),
                    )
                    .value;
                    let supply = times32(
                        economy.actors.capacity(source),
                        economy.ledger.number(Field::OutputTicks, source),
                    );
                    let unserved = positive(economy.ledger.value(Field::Demand, source), supply);
                    let revenue = times(minimum(unserved, ticks(output, 0)), price).value;
                    let margin = minus(revenue, minimum(revenue, cost));
                    let needed = plus(
                        times(cost, config.coverage + config.ring).value,
                        construction,
                    )
                    .value;
                    if lt(best, margin) && !lt(investment, needed) {
                        selected =
                            KernelRequest::targeting(RequestKind::ProducerEntry, source).bits();
                        best = margin;
                        first_cost = first;
                        second_cost = second;
                    }
                }
            }
            let staple_store = !producer && kind == good_word(Good::Grain);
            let merchandise = select(staple_store, good_word(Good::Bread), kind);
            let bread_quote = config.fields
                - comptime!(crate::domain::RetailAccount::FIELDS as u32)
                + comptime!(Good::Bread.index() as u32);
            let price = select(
                staple_store,
                economy.ledger.number_at(bread_quote, source),
                price,
            );
            let stock = economy.ledger.value_at(merchandise, source);
            let traded = kind == good_word(Good::Grain)
                || kind == good_word(Good::Bread)
                || kind == good_word(Good::Wood)
                || kind == good_word(Good::Coal)
                || (comptime!(config.economy == crate::domain::Economy::Industrial)
                    && config.market_table.get(kind - 1) > 1);
            if traded && !lt(stock, ticks(24, 0)) {
                let quote = price * 1250 / 1000 + ceildiv(60 * wage + config.firm_rent, 24);
                let revenue = times32(24, quote);
                let cost = plus(
                    plus(times32(24, price), times32(60, wage)).value,
                    ticks(config.firm_rent, 0),
                )
                .value;
                let margin = minus(revenue, minimum(revenue, cost));
                let required = plus(
                    plus(
                        times32(24 * price, 3 + config.ring),
                        plus(times32(60, wage), construction).value,
                    )
                    .value,
                    times32(config.firm_rent, 3 + config.ring),
                )
                .value;
                if lt(best, margin) && !lt(investment, required) && quote <= config.maximum_price {
                    selected = select(
                        producer,
                        KernelRequest::bare(RequestKind::DistributorEntry).bits(),
                        KernelRequest::bare(RequestKind::StoreEntry).bits(),
                    ) + source
                        + 1;
                    best = margin;
                    first_cost = price;
                    second_cost = 0;
                }
            }
        }
    }
    if selected > 0 {
        economy
            .ledger
            .set(Field::ReplacementCost, owner, ticks(first_cost, 0));
        economy
            .ledger
            .set(Field::SecondInputCost, owner, ticks(second_cost, 0));
    }
    selected
}

#[cube]
fn entry_quote(
    economy: &EconomyView<'_>,
    spatial: &Words,
    quotes: &Words,
    source: u32,
    quantity: u32,
    day: u32,
    slot: u32,
    #[comptime] mode: EntryQuoteMode,
) -> u32 {
    let config = economy.ledger.config;
    match comptime!(mode) {
        EntryQuoteMode::Cached => quotes.get(cached_quote(config, source, slot)),
        EntryQuoteMode::Sampled => {
            let good = economy
                .ledger
                .number_at(field_word(Field::BasicFirstInput) + slot, source);
            input_price(economy, spatial, source, good, quantity, day)
        }
    }
}
