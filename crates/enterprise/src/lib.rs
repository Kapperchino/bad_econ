use bad_econ_core::{
    groups::{Engagements, Regrouping, Transfers, binomial, regroup},
    list::Listing,
    model, parameters,
    stream::StreamStore,
    system::Clock,
    table::{Reading, Ref},
    tally::Sums,
};
use bad_econ_markets::{
    households::mobility::{self, Traders},
    market::news::{Hearsay, News},
};
use bad_econ_world::{
    business::{batch_crew, unit_building, unit_crew},
    crews::settle_crews,
    spatial::{FirmsByCell, FirmsByPatch},
    tables::{Actor, ActorRow, ActorView, Actors, Firms, Profiles, Regions, Residence, Residences},
    world::World,
};
pub mod acquisitions;
mod assets;
pub mod companies;
mod consulting;
pub mod formation;
mod habits;
pub mod management;
mod opportunities;
pub mod ownership;
mod placement;
pub mod regrouping;
mod residents;
pub mod runtime;
pub mod settlement;
mod shares;
pub mod succession;
pub mod transitions;
pub mod vacancies;

use companies::{Companies, Sites, SitesByCompany, SitesByFirm};
pub use formation::{enter, enter_markets, form_households};
use opportunities::Founder;
pub use placement::{MarketQuery, MerchantMarkets};
use regrouping::People;
pub use succession::Neighbors;
pub use transitions::{transitions, transitions_in_rows};
use vacancies::Ventures;

use bad_econ_agents::{households::moving_fare, property};
use bad_econ_core::gpu::random::mix;
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::words::*;
use bad_econ_core::storage::{codes::code_word, layout::LOW_WORD};
use bad_econ_domain::{
    ActorKind, Good, GroupTarget,
    enterprise::{EnterpriseState, EntrepreneurialInterest, EstateStatus},
    property::ProjectStatus,
};
use bad_econ_world::configuration::{
    EconomyConfig, HomeProduction, HouseholdMembers, MarketTables,
};
use bad_econ_world::kinds::*;
use bad_econ_world::policy::{POLICY_SCALE, REVIEW_DAYS};
use bad_econ_world::registry::{
    records::{Petition, Petitions},
    request::{HouseholdSplit, KernelRequest, RequestKind},
};

const ENTRY_CAPITAL: u32 = 10_000;
const FOUNDING_STREAM: u32 = 0x464f_554e;

fn reserve_floor(site: &bad_econ_domain::Actor, reserve: u64) -> u64 {
    match site.kind {
        ActorKind::Firm(Good::Housing) => 0,
        _ => reserve * u64::from(site.establishments.open.max(1)),
    }
}

#[calculation]
pub(crate) fn firm_reserve(
    config: &EconomyConfig,
    kind: KernelActorKind,
    firms: u32,
    operating: Ticks,
) -> Ticks {
    let kept = ticks(config.reserve_low, config.reserve_high);
    maximum(
        operating,
        select(
            kind.produces(Good::Housing),
            zero(),
            times(kept, firms).value,
        ),
    )
}

#[calculation]
fn pooled(config: &EconomyConfig, household: &ActorView) -> bool {
    (const { config.household_members == HouseholdMembers::Multiple })
        && household.living_members.extract(LOW_WORD) > 1
}

#[value]
struct FoundingInterest {
    founders: u32,
}

#[calculation]
impl FoundingInterest {
    fn new(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        household: &ActorView,
        day: u32,
        per_mille: u32,
    ) -> Self {
        let row = profiles.at(Ref::beside(household.id())).sequence();
        let pooled = pooled(config, household);
        let adults = select(
            pooled,
            household.young_adults.extract(LOW_WORD) + household.older_adults.extract(LOW_WORD),
            0u32,
        );
        let cycle = (day + row) / const { REVIEW_DAYS };
        let salt = mix(row ^ mix(cycle ^ mix(config.checkout_seed ^ const { FOUNDING_STREAM })));
        let drawn = binomial::sample(
            adults,
            per_mille as u64,
            const { POLICY_SCALE as u64 },
            mix(salt),
        );
        let individual = (profiles
            .at(Ref::beside(household.id()))
            .entrepreneurial_interest()
            == code_word::<EntrepreneurialInterest>(EntrepreneurialInterest::Interested))
            as u32;
        FoundingInterest {
            founders: min(select(pooled, drawn, individual), const { REVIEW_DAYS }),
        }
    }

    fn interested(&self) -> bool {
        self.founders > 0
    }

    fn reviews(&self, household: u32, day: u32) -> bool {
        (day + household) % const { REVIEW_DAYS } * self.founders % const { REVIEW_DAYS }
            < self.founders
    }
}

#[calculation]
pub(crate) fn founder_shares(config: &EconomyConfig, household: &ActorView) -> u32 {
    let living = household.living_members.extract(LOW_WORD);
    select(pooled(config, household), max(living, 1), 1)
}

#[parameters]
pub(crate) struct FoundingTerms {
    entrepreneurship: u32,
    firm_groups: u32,
}

impl FoundingTerms {
    pub(crate) fn of(world: &World) -> Self {
        Self {
            entrepreneurship: world.config().entrepreneurship,
            firm_groups: world
                .scenario
                .config()
                .firm_groups
                .map_or(u32::MAX, GroupTarget::get),
        }
    }
}

#[calculation]
fn awaits_investment(config: &EconomyConfig, household: &ActorView) -> bool {
    let investment = KernelRequest::load(household.investment_good.extract(0usize));
    (const { config.household_members == HouseholdMembers::Multiple })
        && investment.is(RequestKind::Invest)
        && investment.target() < config.actors
}

#[calculation]
fn capital(config: &EconomyConfig, household: &ActorView) -> Ticks {
    divide(household.cash, founder_shares(config, household))
}

#[calculation]
fn pays_rent(household: &ActorView) -> bool {
    let alone = household.living_members.extract(LOW_WORD) <= 1;
    let housed = !equal(household.housing_available, zero());
    equal(household.rent_arrears, zero()) || (!alone && housed)
}

#[calculation]
pub(crate) fn reviewing(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    household: &ActorView,
    day: u32,
    entrepreneurship: u32,
) -> bool {
    let interest = FoundingInterest::new(config, profiles, household, day, entrepreneurship);
    let planning = !equal(household.investment_good, zero());
    let pooled = const { config.household_members == HouseholdMembers::Multiple };
    (const { config.home_production == HomeProduction::Available })
        && profiles
            .at(Ref::beside(household.id()))
            .kind()
            .is_household()
        && !awaits_investment(config, household)
        && (interest.interested() || (pooled && planning))
        && !equal(household.living_members, zero())
        && equal(household.investment_firm, zero())
        && pays_rent(household)
        && !lt(capital(config, household), ticks(ENTRY_CAPITAL, 0))
        && (planning || interest.reviews(profiles.at(Ref::beside(household.id())).sequence(), day))
}

#[model]
fn seek_openings(
    founder: &mut Actor,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    retail: Firms,
    tables: MarketTables,
    firms: FirmsByCell,
    nearby: FirmsByPatch,
    regions: Regions,
    news: News,
    ventures: Ventures,
    terms: FoundingTerms,
    clock: Clock,
) {
    let household = founder.view();
    let day = clock.day();
    let mut plan = KernelRequest::none();
    let crowded = firms.total() >= terms.firm_groups;
    let partner = crowded && !equal(household.equity_invested(), zero());
    if !partner && reviewing(&config, &profiles, &household, day, terms.entrepreneurship) {
        let traders = Traders::new(&tables, &config, &profiles, &actors, &retail, &firms);
        let row = household.id().row();
        let hearsay = Hearsay::of(&news, &actors, &household, traders.location(row), day);
        let prospects = Founder::new(&traders, hearsay, &household);
        let mut founding = opportunities::discover(&prospects, &ventures, &nearby, &mut founder);
        if crowded {
            founding = prospects
                .joining(&nearby, &KernelRequest::load(founding))
                .bits();
        }
        plan = KernelRequest::load(select(
            may_build(&traders, &regions, &KernelRequest::load(founding), row),
            founding,
            KernelRequest::bare(RequestKind::Purchase).bits(),
        ));
    }
    if !awaits_investment(&config, &household) {
        founder.investment_good = ticks(plan.bits(), 0);
    }
}

#[calculation]
fn may_build(
    traders: &Traders<'_>,
    regions: &Regions,
    founding: &KernelRequest,
    founder: u32,
) -> bool {
    let source = select(
        founding.is(RequestKind::ProducerEntry),
        founding.target(),
        founder,
    );
    let located = source < traders.config.actors;
    let site = traders.at(select(located, source, founder));
    !founding.is_none() && located && property::authorized(traders.config, regions, &site, founder)
}

#[model]
fn propose_enterprises(
    petitioner: &mut Actor,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    retail: Firms,
    residences: Residences,
    tables: MarketTables,
    firms: FirmsByCell,
    sites: Sites,
    by_firm: SitesByFirm,
    by_company: SitesByCompany,
    transfers: Sums<Transfers<People>>,
    engagements: Sums<Engagements<People>>,
    clock: Clock,
    mut petitions: Listing<Petitions>,
) {
    let row = petitioner.id().row();
    let source = transfers.first(row);
    let host = transfers.second(row);
    let mut request = 0u32;
    petitioner.splits_from = ticks(source, 0);
    petitioner.joins_group = ticks(host, 0);
    if source > 0 {
        let home = profiles.at(Ref::new(source - 1)).location();
        petitioner.move_x = ticks(home.x, 0);
        petitioner.move_y = ticks(home.y, 0);
        request = KernelRequest::targeting(RequestKind::Part, source - 1).bits();
    }
    if source + host + engagements.first(row) == 0 {
        request = petition(
            &Traders::new(&tables, &config, &profiles, &actors, &retail, &firms),
            &Companies::new(&sites, &by_firm, &by_company),
            &mut petitioner,
            clock.day(),
        );
    }
    let birth = residences
        .at(Ref::<Residence>::new(petitioner.id().row()))
        .birth();
    if request > 0 || birth > 0 {
        petitions.list(Petition { request, birth });
    }
}

#[calculation]
fn needs_living_household(request: &KernelRequest) -> bool {
    request.bits() <= (const { Good::COUNT as u32 })
        || request.is_sourced_entry()
        || request.is(RequestKind::Join)
        || request.is(RequestKind::WageDependency)
        || request.is(RequestKind::Purchase)
}

#[calculation]
fn changes_ownership(request: &KernelRequest) -> bool {
    request.enters_enterprise() || request.is(RequestKind::Join) || request.is(RequestKind::Invest)
}

#[calculation]
fn closure(profiles: &Profiles<Reading>, firm: &ActorView) -> KernelRequest {
    let profile = profiles.at(Ref::beside(firm.id()));
    let firms = profile.firms();
    let crew = unit_crew(firm);
    let units = (profile.capacity() / crew) as u64;
    let surviving = quotient(units * ((firms / 2) as u64), firms as u64);
    let kept = max(surviving as u32, 1) * crew;
    let lost = profile.capacity() - min(kept, profile.capacity());
    KernelRequest::load(select(
        firms > 1,
        KernelRequest::new(RequestKind::Shrink, lost).bits(),
        KernelRequest::bare(RequestKind::Close).bits(),
    ))
}

#[calculation]
fn seeks_business(plan: &KernelRequest) -> bool {
    plan.is(RequestKind::Purchase) && plan.payload() == 0
}

#[calculation]
fn pools_savings(buyer: &ActorView, people: u32) -> bool {
    people > 1 && equal(buyer.investment_firm, zero())
}

#[calculation]
fn affords_each(traders: &Traders<'_>, target: u32, funds: Ticks, buyers: u32) -> bool {
    let ask = opportunities::lowest_ask(traders, target);
    let firms = traders.profiles.at(Ref::new(target)).firms();
    !lt(funds, ask) && !lt(divide(funds, buyers), divide(ask, firms))
}

#[calculation]
fn finished_places(kind: KernelActorKind, firms: u32, site: &ActorView) -> u32 {
    let pending = site.pending_capacity.extract(LOW_WORD);
    let left = site.construction_remaining.extract(LOW_WORD);
    let building = max(unit_building(site, site.plant_method.extract(LOW_WORD)), 1);
    let unfinished = ceildiv(left, building) * unit_crew(site);
    let finished = pending - min(unfinished, pending);
    let open = firms > 1
        && !kind.produces(Good::Grain)
        && site.construction_days_remaining.extract(LOW_WORD) == 0
        && finished * firms >= pending;
    select(open, finished, 0)
}

#[calculation]
fn petition(
    traders: &Traders<'_>,
    companies: &Companies<'_>,
    petitioner: &mut ActorRow,
    day: u32,
) -> u32 {
    let config = traders.config;
    let profiles = traders.profiles;
    let actor = petitioner.id().row();
    let kind = profiles.at(Ref::beside(petitioner.id())).kind();
    let household = kind.is_household();
    let cash = petitioner.cash;
    let people = founder_shares(config, &petitioner.view());
    let capital = capital(config, &petitioner.view());
    let plan = KernelRequest::load(petitioner.investment_good.extract(0usize));
    let pending_investment = awaits_investment(config, &petitioner.view());
    let mut proposal = select(pending_investment, 0, plan.bits());
    let firms = profiles.at(Ref::beside(petitioner.id())).firms();
    let reserve = firm_reserve(config, kind, firms, petitioner.operating_reserve);
    let funds = select(household, divide(cash, 2), positive(cash, reserve));
    if seeks_business(&plan) {
        proposal = opportunities::purchase(traders, companies, &petitioner.view(), day, funds);
    }
    let mut action = KernelRequest::load(proposal);
    petitioner.investment_good = ticks(proposal, 0);
    let split = petitioner.split_person;
    if !equal(split, zero()) && !lt(cash, ticks(5000, 0)) {
        action = KernelRequest::household(HouseholdSplit::Form);
    }
    let home = profiles.at(Ref::beside(petitioner.id())).location();
    let moving = petitioner.move_due.extract(LOW_WORD);
    let destination = petitioner.move_target.extract(LOW_WORD);
    if destination > 0 && moving == 0 {
        let distance = home.distance(&traders.location(destination - 1));
        let rural = !equal(petitioner.land_plots, zero());
        let nearby = rural && distance <= config.commute_speed;
        let migration = select(
            !lt(cash, moving_fare(config, &petitioner.view())),
            KernelRequest::new(RequestKind::Move, destination).bits(),
            0,
        );
        action = KernelRequest::load(select(
            nearby,
            KernelRequest::bare(RequestKind::WageDependency).bits(),
            migration,
        ));
    }
    if moving > 0 && moving <= day {
        action = KernelRequest::bare(RequestKind::Arrive);
    }
    let status = petitioner.code::<EnterpriseState>();
    let living = petitioner.living_members.extract(LOW_WORD);
    if household && living == 0 && needs_living_household(&action) {
        action = KernelRequest::none();
    }
    let estate = petitioner.estate_settled.extract(LOW_WORD);
    if !household && status.is(EnterpriseState::Liquidating) {
        action = closure(profiles, &petitioner.view());
    }
    if household
        && living == 0
        && (estate == code_word::<EstateStatus>(EstateStatus::Open)
            || ((estate == code_word::<EstateStatus>(EstateStatus::AwaitingSettlement)
                || estate == code_word::<EstateStatus>(EstateStatus::Unclaimed))
                && (day + actor).is_multiple_of(REVIEW_DAYS)))
    {
        action = KernelRequest::bare(RequestKind::Estate);
    }
    let pending = petitioner.pending_capacity.extract(LOW_WORD);
    let building = petitioner
        .code::<ProjectStatus>()
        .is(ProjectStatus::Building);
    let finished = select(
        building,
        finished_places(kind, firms, &petitioner.view()),
        pending,
    );
    if !household && status.is(EnterpriseState::Operating) && finished > 0 {
        action = KernelRequest::new(RequestKind::Expand, finished);
    }
    let invested = petitioner.equity_invested;
    let turn = select(people > 1, actor, 0);
    if action.is_none()
        && household
        && living > 0
        && equal(invested, zero())
        && !lt(capital, ticks(20_000, 0))
        && ((day + turn).is_multiple_of(REVIEW_DAYS) || pending_investment)
    {
        let samples = select(pending_investment, 1u32, 16u32);
        for sample in 0..samples {
            let candidate = select(
                pending_investment,
                plan.target(),
                actor + day * 17 + sample * 31,
            ) % config.actors;
            let candidate_kind = profiles.at(Ref::new(candidate)).kind();
            let firm = traders.live(candidate);
            let first_cost = times32(
                firm.first_input_ticks().extract(LOW_WORD),
                firm.first_input_cost().extract(LOW_WORD),
            );
            let second_cost = times32(
                firm.second_input_ticks().extract(LOW_WORD),
                firm.second_input_cost().extract(LOW_WORD),
            );
            let wage = firm.wage().extract(LOW_WORD);
            let labor = firm.labor_minutes().extract(LOW_WORD) * batch_crew(&firm);
            let packet_cost = plus(times32(wage, labor), plus(first_cost, second_cost).value).value;
            let packet_value = times32(
                firm.price().extract(LOW_WORD),
                firm.output_ticks().extract(LOW_WORD),
            );
            let profitable = !equal(firm.sales(), zero()) && lt(packet_cost, packet_value);
            let nearby = home.distance(&traders.location(candidate)) <= config.search_radius;
            if action.is_none()
                && !candidate_kind.is_household()
                && firm
                    .code::<EnterpriseState>()
                    .before(EnterpriseState::Liquidating)
                && profitable
                && nearby
                && !equal(firm.demand(), zero())
                && lt(firm.cash(), firm.operating_reserve())
            {
                action = KernelRequest::targeting(RequestKind::Invest, candidate);
            }
        }
    }
    if action.is_none()
        && day.is_multiple_of(REVIEW_DAYS)
        && !household
        && status.is(EnterpriseState::Operating)
    {
        action = KernelRequest::load(opportunities::purchase(
            traders,
            companies,
            &petitioner.view(),
            day,
            funds,
        ));
    }
    if action.is(RequestKind::Purchase)
        && (pools_savings(&petitioner.view(), people)
            || !affords_each(
                traders,
                action.target(),
                funds,
                select(household, people, firms),
            ))
    {
        petitioner.investment_good = zero();
        action = KernelRequest::none();
    }
    if people > 1 && changes_ownership(&action) {
        petitioner.investment_good = ticks(action.bits(), 0);
        let person = petitioner.cohort_delegate;
        petitioner.split_person = person;
        action = KernelRequest::load(select(
            equal(person, zero()),
            0,
            KernelRequest::household(HouseholdSplit::SeparateOwner).bits(),
        ));
    }
    action.bits()
}

pub fn propose(world: &World) -> StreamStore {
    bad_econ_markets::market::services::refresh(world);
    let config = world.config();
    let surveys = bad_econ_core::world::TableStore::cleared::<mobility::Survey>(
        &world.device,
        (config.actors - config.first_firm) as usize,
    );
    let stage = world.beside([surveys]);
    let day = stage.play().tune(FoundingTerms::of(world));
    let steps = world.steps();
    steps.run("search_workplaces", || {
        day.run(mobility::describe_workplaces)
            .run(mobility::survey_openings)
            .run(seek_openings)
            .run(mobility::list_movers)
            .pack::<mobility::Movers>()
            .run(mobility::plan_moves)
            .run(mobility::follow_openings);
    });
    let regrouping = regrouping::regrouping(world);
    steps.run("settle_household_groups", || match regrouping {
        Regrouping::Never => {
            if world.scenario.purses(world.scenario.actors()) > 0 {
                day.run(regrouping::settle_households);
            }
        }
        Regrouping::Daily(_) => {
            day.run(settle_crews)
                .run(regrouping::settle_households)
                .run(regrouping::weigh_divisions);
        }
    });
    steps.run("match_household_groups", || {
        regroup::<People>(&day, regrouping)
    });
    steps.run("propose_enterprises", || {
        day.run(propose_enterprises).list::<Petitions>()
    })
}

pub fn allocate_households(world: &World, petitions: StreamStore) -> StreamStore {
    match regrouping::regrouping(world) {
        Regrouping::Never => petitions,
        Regrouping::Daily(_) => {
            let day = world.play();
            day.hand_over::<Petitions>(petitions);
            regrouping::owners::rehouse(&day)
        }
    }
}
