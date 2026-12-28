use super::ENTRY_CAPITAL;
use crate::companies::{Companies, CompanyHoldings};
use crate::placement::{MerchantMarket, MerchantMarkets};
use crate::vacancies::{Ventures, fill_gaps};
use anyhow::{Context, anyhow};
use bad_econ_agents::production::{
    farming::{CropCalendar, harvested_crop},
    outlets,
};
use bad_econ_compute::storage::{
    codes::code_word,
    layout::{LOW_WORD, NO_ACTOR},
    words::*,
};
use bad_econ_core::table::Ref;
use bad_econ_domain::{
    Field, Good, MillModel, Scenario, State, StoreNetwork, Technique, UnitSizing,
    arithmetic::PRICE_LIMIT,
    enterprise::{EnterpriseModel, EnterpriseState, MerchantSite},
    food::FlourMill,
    industry::{Plant, Recipe},
    inputs::InputTicks,
};
use bad_econ_markets::households::mobility::Traders;
use bad_econ_markets::market::news::Hearsay;
use bad_econ_world::business::{distributor, unit_crew};
use bad_econ_world::configuration::{EconomyConfig, HomeProduction};
use bad_econ_world::kinds::good_word;
use bad_econ_world::location::Location;
use bad_econ_world::policy::REVIEW_DAYS;
use bad_econ_world::registry::request::{KernelRequest, RequestKind, RequestWord};
use bad_econ_world::spatial::{FirmsByCell, FirmsByPatch};
use bad_econ_world::stock::each_good;
use bad_econ_world::tables::{ActorRow, ActorView};
use bad_econ_world::towns::Stop;
use cubecl::prelude::*;

pub(crate) const NO_QUOTE: u32 = u32::MAX;
pub(crate) const VISITED_FIRMS: u32 = 32;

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
    pub fn crew(scenario: &Scenario, model: EnterpriseModel, good: Good) -> u32 {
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
        let good = Good::try_from(request.bits())?;
        let home = state.actors.at(owner).position;
        Ok(Self {
            owner,
            good,
            position: scenario
                .site_areas(good)
                .into_iter()
                .map(|area| area.nearest(home))
                .min_by_key(|site| site.distance(home))
                .with_context(|| format!("no site for {good:?}"))?,
            model: EnterpriseModel::Producer,
            recipe: Self::first_recipe(scenario, good)?,
            mill_steam_access: 0,
            price: scenario.initial_price(good).into(),
            first_cost: state.get(Field::ReplacementCost, owner),
            second_cost: state.get(Field::SecondInputCost, owner),
            margin: 0,
            crew: Self::crew(scenario, EnterpriseModel::Producer, good),
        })
    }

    pub fn first_recipe(scenario: &Scenario, good: Good) -> anyhow::Result<Recipe> {
        let config = scenario.config();
        match (good, config.mill_model()) {
            (Good::Flour, MillModel::Historical) => {
                Ok(FlourMill::TraditionalWindmill.recipe(config))
            }
            _ => Ok(Recipe {
                technique: scenario.entry_technique(good)?,
                inputs: good.inputs(),
            }),
        }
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
                    technique: Technique::batch(
                        state.get(Field::BasicLaborMinutes, source) as u32,
                        Technique::SINGLE,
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
    let start = profile.sequence() + draw + (day / REVIEW_DAYS) * 17;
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
pub(super) fn lowest_ask(traders: &Traders<'_>, target: u32) -> Ticks {
    let site = traders.at(target);
    let profile = traders.profiles.at(Ref::new(target));
    let stock = times(
        site.inventory(each_good(profile.kind().bits())),
        site.price().extract(LOW_WORD),
    )
    .value;
    let plant = plus(
        times(site.installed_capital(), 100).value,
        times32(profile.capacity(), 100),
    )
    .value;
    let assets = plus(plus(site.cash(), stock).value, plant).value;
    maximum(ticks(1, 0), divide(assets, 2))
}

#[derive(CubeType)]
pub(crate) struct Prospect {
    pub request: u32,
    pub margin: Ticks,
    pub first_cost: u32,
    pub second_cost: u32,
}

#[cube]
impl Prospect {
    fn none() -> Prospect {
        Prospect {
            request: 0u32,
            margin: zero(),
            first_cost: 0u32,
            second_cost: 0u32,
        }
    }
}

#[derive(CubeType)]
struct Line {
    product: u32,
    model: u32,
}

#[derive(CubeType)]
pub(crate) struct Founder<'a, 'b> {
    pub traders: &'a Traders<'b>,
    hearsay: Hearsay<'a>,
    pub home: Location,
    tools: Ticks,
    investment: Ticks,
}

#[cube]
impl<'a, 'b> Founder<'a, 'b> {
    pub fn new(
        traders: &'a Traders<'b>,
        hearsay: Hearsay<'a>,
        household: &ActorView,
    ) -> Founder<'a, 'b> {
        let members = crate::founder_shares(traders.config, household);
        Founder::<'a, 'b> {
            traders,
            hearsay,
            home: traders.location(household.id().row()),
            tools: household.inventory(each_good(good_word(Good::Tools))),
            investment: divide(divide(household.cash(), members), 2),
        }
    }

    pub fn shortage(&self, good: u32) -> Ticks {
        self.hearsay.shortage(good)
    }

    pub fn input_price(&self, good: u32) -> u32 {
        let mut price = 0u32;
        if good > 0 {
            let heard = self.hearsay.supplier(good).price;
            price = select(heard > 0, heard, comptime!(NO_QUOTE));
        }
        price
    }

    fn expected_price(&self, #[comptime] good: Good) -> u32 {
        let heard = self.hearsay.supplier(good_word(good)).price;
        let opening = self
            .traders
            .tables
            .opening_price(comptime!(good.index() as u32));
        select(heard > 0, heard, opening)
    }

    pub fn founding_cost(&self, crew: u32) -> Ticks {
        let config = self.traders.config;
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
            times32(
                staffed * comptime!(Plant::HANDICRAFT.building_work),
                self.expected_price(Good::Construction),
            ),
            times32(tools, self.expected_price(Good::Tools)),
        )
        .value
    }

    pub fn finds_tools(&self, crew: u32) -> bool {
        self.hearsay.supplier(good_word(Good::Tools)).known
            || !lt(
                self.tools,
                ticks(crew * comptime!(Plant::HANDICRAFT.tools), 0),
            )
    }

    pub fn affords(&self, needed: Ticks) -> bool {
        !lt(self.investment, needed)
    }

    fn copy(&self, source: &ActorView, best: &mut Prospect) {
        let config = self.traders.config;
        let profile = self.traders.profiles.at(Ref::beside(source.id()));
        let kind = profile.kind().bits();
        let first = self.input_price(source.basic_first_input().extract(LOW_WORD));
        let second = self.input_price(source.basic_second_input().extract(LOW_WORD));
        if first < comptime!(NO_QUOTE) && second < comptime!(NO_QUOTE) {
            let labor = source.basic_labor_minutes().extract(LOW_WORD)
                * max(source.basic_batch_crew().extract(LOW_WORD), 1);
            let work_days = select(
                config.home.seasonal() && harvested_crop(kind),
                CropCalendar::new(config).paid_days(kind),
                365u32,
            );
            let cost = batch_cost(
                config,
                divide(times32(labor * config.starting_wage, work_days), 365),
                times32(source.basic_first_input_ticks().extract(LOW_WORD), first),
                times32(source.basic_second_input_ticks().extract(LOW_WORD), second),
            );
            let output = ticks(source.basic_output_ticks().extract(LOW_WORD), 0);
            let revenue = times(
                minimum(source.unfilled(), output),
                source.price().extract(LOW_WORD),
            )
            .value;
            let margin = minus(revenue, minimum(revenue, cost));
            let crew = select(
                kind == good_word(Good::Flour) && comptime!(config.mills == MillModel::Historical),
                comptime!(FlourMill::TraditionalWindmill.crew()),
                unit_crew(source),
            );
            let needed = plus(
                times(cost, config.coverage + config.ring).value,
                self.founding_cost(crew),
            )
            .value;
            if lt(best.margin, margin) && self.affords(needed) && self.finds_tools(crew) {
                best.request =
                    KernelRequest::targeting(RequestKind::ProducerEntry, source.id().row()).bits();
                best.margin = margin;
                best.first_cost = first;
                best.second_cost = second;
            }
        }
    }

    fn resell(&self, source: &ActorView, producer: bool, best: &mut Prospect) {
        let config = self.traders.config;
        let profiles = self.traders.profiles;
        let kind = profiles.at(Ref::beside(source.id())).kind().bits();
        let staple_store = !producer && kind == good_word(Good::Grain);
        let merchandise = select(staple_store, good_word(Good::Bread), kind);
        let bread_quote = self
            .traders
            .retail
            .of(source.id())
            .retail_quote(each_good(good_word(Good::Bread)))
            .extract(LOW_WORD);
        let price = select(staple_store, bread_quote, source.price().extract(LOW_WORD));
        let stock = source.inventory(each_good(merchandise));
        let traded = kind == good_word(Good::Grain)
            || kind == good_word(Good::Bread)
            || kind == good_word(Good::Wood)
            || kind == good_word(Good::Coal)
            || (comptime!(config.economy == bad_econ_domain::Economy::Industrial)
                && config.market.at(Ref::new(kind - 1)).value() > 1);
        let outlet_needed = !producer || !outlets::sells_direct(profiles, source);
        if traded && outlet_needed && !lt(stock, ticks(24, 0)) {
            let consumer = (comptime!(Good::CONSUMER_MASK) >> kind) & 1 == 1;
            let entry_margin = select(
                consumer,
                comptime!(MerchantSite::RETAIL_MARGIN),
                comptime!(MerchantSite::BULK_MARGIN),
            );
            let wage = config.starting_wage;
            let quote =
                price * (1000 + entry_margin) / 1000 + ceildiv(60 * wage + config.firm_rent, 24);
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
            let needed = plus(
                plus(
                    times32(24 * price, 3 + config.ring),
                    plus(times32(60, wage), self.founding_cost(crew)).value,
                )
                .value,
                times32(config.firm_rent, 3 + config.ring),
            )
            .value;
            if lt(best.margin, margin) && self.affords(needed) && quote <= comptime!(PRICE_LIMIT) {
                best.request = select(
                    producer,
                    KernelRequest::bare(RequestKind::DistributorEntry).bits(),
                    KernelRequest::bare(RequestKind::StoreEntry).bits(),
                ) + source.id().row()
                    + 1;
                best.margin = margin;
                best.first_cost = price;
                best.second_cost = 0u32;
            }
        }
    }

    fn consider(&self, row: u32, best: &mut Prospect) {
        let config = self.traders.config;
        let source = self.traders.at(row);
        let profile = self.traders.profiles.at(Ref::new(row));
        let producer = source
            .code::<EnterpriseModel>()
            .is(EnterpriseModel::Producer);
        let imitable = producer
            || (comptime!(config.store_network == StoreNetwork::Separate) && distributor(&source));
        if imitable
            && source
                .code::<EnterpriseState>()
                .is(EnterpriseState::Operating)
            && self.home.distance(&profile.location()) <= config.search_radius
        {
            if producer && profile.geographic_capacity() > 0 {
                self.copy(&source, best);
            }
            self.resell(&source, producer, best);
        }
    }

    fn look_around(&self, nearby: &FirmsByPatch, best: &mut Prospect) {
        let patch = self.hearsay.outing();
        let mut seen = 0u32;
        for step in 0..comptime!(Stop::ALL) {
            let stop = self.hearsay.stop(patch, step);
            let firms = select(stop.on_map, nearby.count(stop.patch), 0u32);
            let visited = min(firms, comptime!(VISITED_FIRMS) - seen);
            for index in 0..visited {
                self.consider(nearby.nth(stop.patch, index).row(), best);
            }
            seen += visited;
        }
    }
}

#[cube]
impl<'a, 'b> Founder<'a, 'b> {
    pub fn joining(&self, nearby: &FirmsByPatch, founding: &KernelRequest) -> KernelRequest {
        let source = founding.target();
        let mut host = select(founding.is(RequestKind::ProducerEntry), source, NO_ACTOR);
        if founding.enters_enterprise() && host == NO_ACTOR {
            let line = self.line(founding);
            host = self.colleague(nearby, &line);
            if host == NO_ACTOR {
                host = self.nearest_of(&line);
            }
        }
        KernelRequest::load(select(
            host == NO_ACTOR,
            founding.bits(),
            KernelRequest::targeting(RequestKind::Join, host).bits(),
        ))
    }

    fn line(&self, founding: &KernelRequest) -> Line {
        let mut line = Line {
            product: founding.bits(),
            model: code_word::<EnterpriseModel>(EnterpriseModel::Producer),
        };
        if founding.is_sourced_entry() {
            let product = self.product(founding.target());
            let store = founding.is(RequestKind::StoreEntry);
            let baked = store && product == good_word(Good::Grain);
            line.product = select(baked, good_word(Good::Bread), product);
            line.model = select(
                store,
                code_word::<EnterpriseModel>(EnterpriseModel::Store),
                code_word::<EnterpriseModel>(EnterpriseModel::Distributor),
            );
        }
        line
    }

    fn runs(&self, row: u32, line: &Line) -> bool {
        let firm = self.traders.at(row);
        self.product(row) == line.product
            && firm.code::<EnterpriseModel>().bits() == line.model
            && firm
                .code::<EnterpriseState>()
                .is(EnterpriseState::Operating)
    }

    fn nearest_of(&self, line: &Line) -> u32 {
        let config = self.traders.config;
        let mut host = u32::new(comptime!(i64::from(NO_ACTOR)));
        let mut closest = comptime!(u32::MAX).runtime();
        for row in config.first_firm..config.actors {
            if self.runs(row, line) {
                let distance = self.home.distance(&self.traders.location(row));
                let closer = distance < closest;
                host = select(closer, row, host);
                closest = min(distance, closest);
            }
        }
        host
    }

    fn product(&self, firm: u32) -> u32 {
        self.traders.profiles.at(Ref::new(firm)).kind().bits()
    }

    fn colleague(&self, nearby: &FirmsByPatch, line: &Line) -> u32 {
        let patch = self.hearsay.outing();
        let mut seen = 0u32;
        let mut host = u32::new(comptime!(i64::from(NO_ACTOR)));
        for step in 0..comptime!(Stop::ALL) {
            let stop = self.hearsay.stop(patch, step);
            let firms = select(stop.on_map, nearby.count(stop.patch), 0u32);
            let visited = min(firms, comptime!(VISITED_FIRMS) - seen);
            for index in 0..visited {
                let row = nearby.nth(stop.patch, index).row();
                let alike = self.runs(row, line);
                host = select(host == NO_ACTOR && alike, row, host);
            }
            seen += visited;
        }
        host
    }
}

#[cube]
pub(crate) fn batch_cost(
    config: &EconomyConfig,
    payroll: Ticks,
    first_inputs: Ticks,
    second_inputs: Ticks,
) -> Ticks {
    plus(
        plus(payroll, plus(first_inputs, second_inputs).value).value,
        ticks(config.firm_rent, 0),
    )
    .value
}

#[cube]
pub(crate) fn discover(
    founder: &Founder<'_, '_>,
    ventures: &Ventures,
    nearby: &FirmsByPatch,
    owner: &mut ActorRow,
) -> u32 {
    let mut best = Prospect::none();
    fill_gaps(founder, ventures, &mut best);
    founder.look_around(nearby, &mut best);
    if best.request > 0 {
        owner.set_replacement_cost(ticks(best.first_cost, 0));
        owner.set_second_input_cost(ticks(best.second_cost, 0));
    }
    best.request
}
