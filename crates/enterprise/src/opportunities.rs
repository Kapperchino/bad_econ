use super::ENTRY_CAPITAL;
use crate::companies::{Companies, CompanyHoldings};
use crate::placement::{MerchantMarket, MerchantMarkets};
use anyhow::{Context, anyhow};
use bad_econ_agents::production::{
    farming::{CropCalendar, harvested_crop},
    outlets,
};
use bad_econ_compute::storage::{layout::LOW_WORD, words::*};
use bad_econ_core::{
    list::{List, Listed, Listing},
    record, system,
    system::Clock,
    table::{At, Reading, Ref},
};
use bad_econ_domain::{
    Field, Good, MillModel, Scenario, State, StoreNetwork, Technique, UnitSizing,
    arithmetic::PRICE_LIMIT,
    enterprise::{EnterpriseModel, EnterpriseState, MerchantSite},
    food::FlourMill,
    industry::{Plant, Recipe},
    inputs::InputTicks,
};
use bad_econ_markets::households::mobility::Traders;
use bad_econ_world::business::{batch_crew, cost, distributor, tools_cost, unit_crew};
use bad_econ_world::configuration::{EconomyConfig, HomeProduction, MarketTables};
use bad_econ_world::kinds::{Kind, KindExpand, good_word};
use bad_econ_world::policy::REVIEW_DAYS;
use bad_econ_world::registry::request::{KernelRequest, RequestKind, RequestWord};
use bad_econ_world::spatial::FirmsByCell;
use bad_econ_world::stock::each_good;
use bad_econ_world::tables::{
    Actor, ActorRow, ActorView, Actors, BasicInputTicks, BasicInputs, LaterActor, Profiles,
};
use cubecl::prelude::*;

const NO_QUOTE: u32 = u32::MAX;

pub(crate) struct EntryPlan {
    pub owner: usize,
    pub good: Good,
    pub position: bad_econ_domain::Position,
    pub model: EnterpriseModel,
    pub recipe: Recipe,
    pub price: u64,
    pub first_cost: u64,
    pub second_cost: u64,
    pub mill_steam_access: u64,
    pub margin: u64,
    pub crew: u32,
}

impl EntryPlan {
    fn crew(scenario: &Scenario, model: EnterpriseModel, good: Good) -> u32 {
        let config = scenario.config();
        match (config.unit_sizing(), model, good, config.mill_model()) {
            (UnitSizing::Crews, EnterpriseModel::Producer, Good::Flour, MillModel::Historical) => {
                FlourMill::TraditionalWindmill.crew()
            }
            (UnitSizing::Crews, model, good, _) => model.unit_crew(good).max(1),
            (UnitSizing::Establishments, ..) => 1,
        }
    }

    pub fn new(
        state: &State,
        scenario: &Scenario,
        markets: &MerchantMarkets,
        owner: usize,
        request: RequestWord,
    ) -> anyhow::Result<Self> {
        let sourced = |model| Self::sourced(state, scenario, markets, owner, request, model);
        match request.kind() {
            Some(RequestKind::Produce) => Self::producing(state, scenario, owner, request),
            Some(RequestKind::ProducerEntry) => sourced(EnterpriseModel::Producer),
            Some(RequestKind::DistributorEntry) => sourced(EnterpriseModel::Distributor),
            Some(RequestKind::StoreEntry) => sourced(EnterpriseModel::Store),
            _ => Err(anyhow!("unsupported enterprise entry request")),
        }?
        .admitted(state, scenario)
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
                Good::Flour if config.mill_model() == MillModel::Historical => {
                    FlourMill::TraditionalWindmill.recipe(config)
                }
                _ => Recipe {
                    technique: scenario.entry_technique(good)?,
                    inputs: good.inputs(),
                },
            },
            mill_steam_access: 0,
            price: state
                .get(Field::Price, owner)
                .max(u64::from(config.prices[2])),
            first_cost: state.get(Field::ReplacementCost, owner),
            second_cost: 0,
            margin: 0,
            crew: Self::crew(scenario, EnterpriseModel::Producer, good),
        })
    }

    fn sourced(
        state: &State,
        scenario: &Scenario,
        markets: &MerchantMarkets,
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
                technique: config.shifts.merchant(model, Technique::new(60, 0, 24)?),
                inputs: [None, None],
            },
            EnterpriseModel::Producer
                if good == Good::Flour && config.mill_model() == MillModel::Historical =>
            {
                FlourMill::TraditionalWindmill.recipe(config)
            }
            EnterpriseModel::Producer => {
                let input = |field| match state.get(field, source) {
                    0 => Ok(None),
                    index => Good::try_from(index as u32).map(Some),
                };
                Recipe {
                    technique: Technique::with_inputs(
                        state.get(Field::BasicLaborMinutes, source) as u32,
                        InputTicks::slots(
                            state.get(Field::BasicFirstInputTicks, source) as u32,
                            state.get(Field::BasicSecondInputTicks, source) as u32,
                        ),
                        state.get(Field::BasicOutputTicks, source) as u32,
                    )?,
                    inputs: [
                        input(Field::BasicFirstInput)?,
                        input(Field::BasicSecondInput)?,
                    ],
                }
            }
        };
        let market = MerchantMarket::new(markets, scenario, good, model);
        let position = match model {
            EnterpriseModel::Producer => actor.position,
            EnterpriseModel::Distributor => market.site(actor.position),
            EnterpriseModel::Store => state.actors.at(owner).position,
        };
        let margin = market.going_margin(
            position,
            u64::from(MerchantSite::starting_margin(model, good)),
        );
        Ok(Self {
            owner,
            good,
            position,
            model,
            recipe,
            margin,
            price: match model {
                EnterpriseModel::Producer => state.get(Field::Price, source),
                EnterpriseModel::Distributor | EnterpriseModel::Store => {
                    first_cost * (1000 + margin) / 1000
                        + u64::from(
                            60 * config.wage + config.rent.map_or(0, |rent| rent.firm_daily),
                        )
                        .div_ceil(24)
                }
            },
            first_cost,
            crew: Self::crew(scenario, model, good),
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
                property.at(region).landowner == state.actors.at(self.owner).identity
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
            && (u64::from(config.minimum_price.get())..=u64::from(PRICE_LIMIT))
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

#[cube]
fn firm_at(firms: &FirmsByCell, offset: u32) -> u32 {
    firms.listed(offset % max(firms.total(), 1)).row()
}

#[cube]
pub(super) fn purchase(
    traders: &Traders<'_>,
    companies: &Companies<'_>,
    buyer: &ActorView,
    day: u32,
    available: Ticks,
) -> u32 {
    let profiles = traders.profiles;
    let actors = traders.actors;
    let firms = traders.listed;
    let profile = profiles.at(Ref::beside(buyer.id()));
    let owner = profile.owner().row();
    let holdings = CompanyHoldings::of(companies, profiles, actors, buyer.id());
    let draw = profile.expansion_draw();
    let product = profile.kind().bits();
    let model = buyer.enterprise_model().extract(LOW_WORD);
    let mut related = 0u32;
    let mut fallback = 0u32;
    let start = buyer.id().row() + draw + (day / REVIEW_DAYS) * 17;
    for sample in 0..min(32u32, firms.total()) {
        let row = firm_at(firms, start + sample);
        let site = traders.at(row);
        let status = site.code::<EnterpriseState>();
        let seen = profiles.at(Ref::new(row));
        if related == 0
            && row < RequestWord::PAYLOAD_MASK
            && seen.owner().row() != owner
            && (status.is(EnterpriseState::Operating) || status.is(EnterpriseState::Dormant))
            && !lt(available, maximum(ticks(1, 0), divide(site.cash(), 2)))
            && holdings.permits(&CompanyHoldings::of(companies, profiles, actors, site.id()))
        {
            let request = KernelRequest::targeting(RequestKind::Purchase, row).bits();
            let similar =
                seen.kind().bits() == product && site.enterprise_model().extract(LOW_WORD) == model;
            related = select(similar, request, related);
            fallback = select(fallback == 0, request, fallback);
        }
    }
    select(related > 0, related, fallback)
}

#[cube]
fn input_price(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    firms: &FirmsByCell,
    site: &ActorView,
    day: u32,
    #[comptime] slot: u32,
) -> u32 {
    let good = site
        .basic_inputs(At::<BasicInputs>::new(slot))
        .extract(LOW_WORD);
    let quantity = site
        .basic_input_ticks(At::<BasicInputTicks>::new(slot))
        .extract(LOW_WORD);
    let mut price = u32::new(comptime!(i64::from(NO_QUOTE)));
    if good == 0 {
        price = 0;
    }
    if good > 0 {
        let site_at = profiles.at(Ref::beside(site.id())).location();
        for sample in 0..min(32u32, firms.total()) {
            let supplier = firm_at(firms, site.id().row() + day * 17 + sample);
            let seller = actors.at(Ref::<Actor>::new(supplier));
            let kind = profiles.at(Ref::new(supplier)).kind().bits();
            let stock = seller.inventory(each_good(good));
            if kind == good
                && seller
                    .code::<EnterpriseModel>()
                    .is(EnterpriseModel::Producer)
                && seller
                    .code::<EnterpriseState>()
                    .is(EnterpriseState::Operating)
                && !lt(stock, ticks(quantity, 0))
                && site_at.distance(&profiles.at(Ref::new(supplier)).location())
                    <= config.search_radius
            {
                price = min(price, seller.price().extract(LOW_WORD));
            }
        }
    }
    price
}

#[record]
pub struct InputQuote {
    first: u32,
    second: u32,
}

pub struct InputQuotes;

impl List for InputQuotes {
    type Row = InputQuote;
}

#[system(over = LaterActor)]
pub(super) fn quote_inputs(
    site: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: FirmsByCell,
    clock: Clock,
    mut quotes: Listing<InputQuotes>,
) {
    if !profiles.at(Ref::beside(site.id())).kind().is_household() {
        let view = site.view();
        quotes.list(InputQuote {
            first: input_price(
                &config,
                &profiles,
                &actors,
                &firms,
                &view,
                clock.day(),
                0u32,
            ),
            second: input_price(
                &config,
                &profiles,
                &actors,
                &firms,
                &view,
                clock.day(),
                1u32,
            ),
        });
    }
}

#[cube]
fn founding_cost(tables: &MarketTables, config: &EconomyConfig, crew: u32) -> Ticks {
    let staffed = match comptime!(config.units) {
        UnitSizing::Crews => crew,
        UnitSizing::Establishments => u32::new(1),
    };
    let tools = select(
        comptime!(config.home_production == HomeProduction::Available),
        staffed * comptime!(Plant::HANDICRAFT.tools),
        0,
    );
    plus(
        cost(config, staffed * comptime!(Plant::HANDICRAFT.building_work)),
        tools_cost(tables, tools),
    )
    .value
}

#[cube]
pub(crate) fn discover(
    traders: &Traders<'_>,
    quotes: &Listed<InputQuotes>,
    owner: &mut ActorRow,
    day: u32,
) -> u32 {
    let tables = traders.tables;
    let config = traders.config;
    let profiles = traders.profiles;
    let firms = traders.listed;
    let members = crate::founder_shares(config, profiles, &owner.view());
    let investment = divide(divide(owner.cash(), members), 2);
    let wage = config.starting_wage;
    let mut selected = 0;
    let mut best = zero();
    let mut first_cost = 0;
    let mut second_cost = 0;
    let owner_at = profiles.at(Ref::beside(owner.id())).location();
    for sample in 0..min(32u32, firms.total()) {
        let row = firm_at(firms, owner.id().row() + day * 17 + sample);
        let source = traders.at(row);
        let profile = profiles.at(Ref::new(row));
        let kind = profile.kind().bits();
        let active = source
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating);
        let producer = source
            .code::<EnterpriseModel>()
            .is(EnterpriseModel::Producer);
        if kind > 0
            && active
            && (producer
                || (comptime!(config.store_network == StoreNetwork::Separate)
                    && distributor(&source)))
            && owner_at.distance(&profile.location()) <= config.search_radius
        {
            let price = source.price().extract(LOW_WORD);
            if producer && profile.geographic_capacity() > 0 {
                let first_inputs = source.basic_first_input_ticks().extract(LOW_WORD);
                let second_inputs = source.basic_second_input_ticks().extract(LOW_WORD);
                let InputQuote { first, second } = quotes.at(row - config.first_firm);
                if first < NO_QUOTE && second < NO_QUOTE {
                    let labor = source.basic_labor_minutes().extract(LOW_WORD)
                        * max(source.basic_batch_crew().extract(LOW_WORD), 1);
                    let output = source.basic_output_ticks().extract(LOW_WORD);
                    let work_days = select(
                        config.home.seasonal() && harvested_crop(kind),
                        CropCalendar::new(config).paid_days(kind),
                        365u32,
                    );
                    let payroll = divide(times32(labor * wage, work_days), 365);
                    let cost = plus(
                        plus(
                            payroll,
                            plus(times32(first_inputs, first), times32(second_inputs, second))
                                .value,
                        )
                        .value,
                        ticks(config.firm_rent, 0),
                    )
                    .value;
                    let supply = times32(
                        profile.capacity() / batch_crew(&source),
                        source.output_ticks().extract(LOW_WORD),
                    );
                    let unserved = positive(source.demand(), supply);
                    let revenue = times(minimum(unserved, ticks(output, 0)), price).value;
                    let margin = minus(revenue, minimum(revenue, cost));
                    let crew = select(
                        kind == good_word(Good::Flour)
                            && comptime!(config.mills == MillModel::Historical),
                        comptime!(FlourMill::TraditionalWindmill.crew()),
                        unit_crew(&source),
                    );
                    let needed = plus(
                        times(cost, config.coverage + config.ring).value,
                        founding_cost(tables, config, crew),
                    )
                    .value;
                    if lt(best, margin) && !lt(investment, needed) {
                        selected = KernelRequest::targeting(RequestKind::ProducerEntry, row).bits();
                        best = margin;
                        first_cost = first;
                        second_cost = second;
                    }
                }
            }
            let staple_store = !producer && kind == good_word(Good::Grain);
            let merchandise = select(staple_store, good_word(Good::Bread), kind);
            let bread_quote = traders
                .retail
                .of(source.id())
                .retail_quote(each_good(good_word(Good::Bread)))
                .extract(LOW_WORD);
            let price = select(staple_store, bread_quote, price);
            let stock = source.inventory(each_good(merchandise));
            let traded = kind == good_word(Good::Grain)
                || kind == good_word(Good::Bread)
                || kind == good_word(Good::Wood)
                || kind == good_word(Good::Coal)
                || (comptime!(config.economy == bad_econ_domain::Economy::Industrial)
                    && config.market.at(Ref::new(kind - 1)).value() > 1);
            let small = producer && !outlets::sells_direct(profiles, &source);
            let outlet_needed = !producer || small;
            if traded && outlet_needed && !lt(stock, ticks(24, 0)) {
                let consumer = (comptime!(Good::CONSUMER_MASK) >> kind) & 1 == 1;
                let entry_margin = select(
                    consumer,
                    comptime!(MerchantSite::RETAIL_MARGIN),
                    comptime!(MerchantSite::BULK_MARGIN),
                );
                let quote = price * (1000 + entry_margin) / 1000
                    + ceildiv(60 * wage + config.firm_rent, 24);
                let revenue = times32(24, quote);
                let cost = plus(
                    plus(times32(24, price), times32(60, wage)).value,
                    ticks(config.firm_rent, 0),
                )
                .value;
                let margin = minus(revenue, minimum(revenue, cost));
                let crew = select(
                    producer,
                    comptime!(EnterpriseModel::DISTRIBUTOR_CREW),
                    comptime!(EnterpriseModel::STORE_CREW),
                );
                let required = plus(
                    plus(
                        times32(24 * price, 3 + config.ring),
                        plus(times32(60, wage), founding_cost(tables, config, crew)).value,
                    )
                    .value,
                    times32(config.firm_rent, 3 + config.ring),
                )
                .value;
                if lt(best, margin) && !lt(investment, required) && quote <= comptime!(PRICE_LIMIT)
                {
                    selected = select(
                        producer,
                        KernelRequest::bare(RequestKind::DistributorEntry).bits(),
                        KernelRequest::bare(RequestKind::StoreEntry).bits(),
                    ) + row
                        + 1;
                    best = margin;
                    first_cost = price;
                    second_cost = 0;
                }
            }
        }
    }
    if selected > 0 {
        owner.set_replacement_cost(ticks(first_cost, 0));
        owner.set_second_input_cost(ticks(second_cost, 0));
    }
    selected
}
