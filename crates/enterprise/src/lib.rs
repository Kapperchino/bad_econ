use bad_econ_core::{
    list::{Listed, Listing},
    parameters,
    stream::StreamStore,
    system,
    system::{Clock, RowId},
    table::Ref,
};
use bad_econ_markets::households::mobility::{self, SiteNeeds};
use bad_econ_world::{
    host::Books,
    spatial::FirmsByCell,
    state::*,
    tables::{Actor, Regions, Residence, Residences},
    world::World,
};
pub mod acquisitions;
mod assets;
pub mod companies;
pub mod formation;
pub mod management;
mod opportunities;
pub mod ownership;
mod placement;
pub mod runtime;
pub mod settlement;
mod shares;
pub mod succession;
pub mod transitions;

use companies::{Companies, Sites, SitesByCompany, SitesByFirm};
pub use formation::{enter, enter_markets, form_households};
use opportunities::{InputQuotes, quote_inputs};
pub use placement::{MarketQuery, MerchantMarkets};
pub use succession::HouseholdIndex;
pub use transitions::{transitions, transitions_in_rows};

use bad_econ_compute::gpu::random::mix;
use bad_econ_compute::storage::codes::code_word;
use bad_econ_compute::storage::words::*;
use bad_econ_domain::{
    ActorKind, Field, Good, MOVING_FARE,
    enterprise::{EnterpriseState, EntrepreneurialInterest, EstateStatus},
};
use bad_econ_world::configuration::{
    EconomyConfig, HomeProduction, HouseholdMembers, MarketTables,
};
use bad_econ_world::kinds::{KernelActorKind, Kind, KindExpand, Trading, TradingExpand};
use bad_econ_world::policy::{POLICY_SCALE, REVIEW_DAYS};
use bad_econ_world::registry::{
    records::{Petition, Petitions},
    request::{HouseholdSplit, KernelRequest, RequestKind},
};
use cubecl::prelude::*;

const ENTRY_CAPITAL: u32 = 10_000;
const FOUNDING_STREAM: u32 = 0x464f_554e;

fn reserve_floor(kind: ActorKind, reserve: u64) -> u64 {
    match kind {
        ActorKind::Firm(Good::Housing) => 0,
        _ => reserve,
    }
}

#[cube]
pub(crate) fn firm_reserve(
    config: &EconomyConfig,
    kind: KernelActorKind,
    operating: Ticks,
) -> Ticks {
    maximum(
        operating,
        select(
            kind.produces(Good::Housing),
            zero(),
            ticks(config.reserve_low, config.reserve_high),
        ),
    )
}

#[cube]
fn pooled(economy: &EconomyView<'_>, household: u32) -> bool {
    comptime!(economy.ledger.config.household_members == HouseholdMembers::Multiple)
        && economy.profiles.at(Ref::new(household)).capacity() > 1
}

#[derive(CubeType)]
struct FoundingInterest {
    founders: u32,
}

#[cube]
impl FoundingInterest {
    fn new(economy: &EconomyView<'_>, household: u32, day: u32, per_mille: u32) -> Self {
        let config = economy.ledger.config;
        let pooled = pooled(economy, household);
        let adults = select(
            pooled,
            economy.ledger.number(Field::YoungAdults, household)
                + economy.ledger.number(Field::OlderAdults, household),
            0u32,
        );
        let cycle = (day + household) / comptime!(REVIEW_DAYS);
        let salt =
            mix(household ^ mix(cycle ^ mix(config.checkout_seed ^ comptime!(FOUNDING_STREAM))));
        let mut drawn = 0u32;
        for adult in 0..adults {
            let draw =
                (u64::cast_from(mix(adult ^ salt)) * comptime!(POLICY_SCALE as u64)) >> 32u64;
            drawn += u32::cast_from(draw < u64::cast_from(per_mille));
        }
        let individual = u32::cast_from(
            economy
                .profiles
                .at(Ref::new(household))
                .entrepreneurial_interest()
                == code_word::<EntrepreneurialInterest>(EntrepreneurialInterest::Interested),
        );
        FoundingInterest {
            founders: min(select(pooled, drawn, individual), comptime!(REVIEW_DAYS)),
        }
    }

    fn interested(&self) -> bool {
        self.founders > 0
    }

    fn reviews(&self, household: u32, day: u32) -> bool {
        (day + household) % comptime!(REVIEW_DAYS) * self.founders % comptime!(REVIEW_DAYS)
            < self.founders
    }
}

#[cube]
pub(crate) fn founder_shares(economy: &EconomyView<'_>, household: u32) -> u32 {
    let living = economy.ledger.number(Field::LivingMembers, household);
    select(pooled(economy, household), max(living, 1), 1)
}

#[parameters]
struct FoundingTerms {
    entrepreneurship: u32,
}

#[system(over = Actor)]
fn propose_enterprises(
    id: RowId,
    mut books: Books,
    residences: Residences,
    tables: MarketTables,
    firms: FirmsByCell,
    sites: Sites,
    by_firm: SitesByFirm,
    by_company: SitesByCompany,
    regions: Regions,
    terms: FoundingTerms,
    inputs: Listed<InputQuotes>,
    needs: Listed<SiteNeeds>,
    clock: Clock,
    mut petitions: Listing<Petitions>,
) {
    let mut economy = EconomyView::of(&books);
    let request = petition(
        &tables,
        &mut economy,
        &firms,
        &Companies::new(&sites, &by_firm, &by_company),
        &regions,
        &inputs,
        &needs,
        id.row,
        clock.day(),
        terms.entrepreneurship,
    );
    let birth = residences.at(Ref::<Residence>::new(id.row)).birth();
    if request > 0 || birth > 0 {
        petitions.list(Petition { request, birth });
    }
}

#[cube]
fn needs_living_household(request: &KernelRequest) -> bool {
    request.bits() <= comptime!(Good::COUNT as u32)
        || request.is_sourced_entry()
        || request.is(RequestKind::WageDependency)
        || request.is(RequestKind::Purchase)
}

#[cube]
fn changes_ownership(request: &KernelRequest) -> bool {
    request.enters_enterprise() || request.is(RequestKind::Invest)
}

#[cube]
fn petition(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    firms: &FirmsByCell,
    companies: &Companies<'_>,
    regions: &Regions,
    inputs: &Listed<InputQuotes>,
    needs: &Listed<SiteNeeds>,
    actor: u32,
    day: u32,
    entrepreneurship: u32,
) -> u32 {
    let config = economy.ledger.config;
    let mut action = KernelRequest::none();
    let kind = economy.profiles.at(Ref::new(actor)).kind();
    let household = kind.is_household();
    if comptime!(config.home_production == HomeProduction::Available) && household {
        mobility::plan_move(tables, economy, firms, needs, actor, day);
    }
    let target = economy.ledger.value(Field::InvestmentGood, actor);
    let cash = economy.ledger.value(Field::Cash, actor);
    let arrears = economy.ledger.value(Field::RentArrears, actor);
    let invested = economy.ledger.value(Field::InvestmentFirm, actor);
    let living = economy.ledger.value(Field::LivingMembers, actor);
    let people = founder_shares(&*economy, actor);
    let interest = FoundingInterest::new(&*economy, actor, day, entrepreneurship);
    let capital = divide(cash, people);
    let investment = KernelRequest::load(target.extract(0usize));
    let pending_investment = comptime!(config.household_members == HouseholdMembers::Multiple)
        && investment.is(RequestKind::Invest)
        && investment.target() < config.actors;
    let eligible = !pending_investment
        && comptime!(config.home_production == HomeProduction::Available)
        && household
        && (interest.interested()
            || (comptime!(config.household_members == HouseholdMembers::Multiple)
                && !equal(target, zero())))
        && !equal(living, zero())
        && equal(invested, zero())
        && equal(arrears, zero())
        && !lt(capital, ticks(ENTRY_CAPITAL, 0));
    let mut proposal = 0;
    let review = !equal(target, zero()) || interest.reviews(actor, day);
    if eligible && review {
        let founding = opportunities::discover(tables, economy, firms, inputs, actor, day);
        let discovered = KernelRequest::load(founding);
        let source = select(
            discovered.is(RequestKind::ProducerEntry),
            discovered.target(),
            actor,
        );
        let located = source < config.actors;
        let authorized = located
            && bad_econ_agents::property::PropertySite::new(select(located, source, actor))
                .authorized(&economy.ledger, regions, actor);
        let founded = select(authorized, founding, 0u32);
        proposal = select(
            founded > 0,
            founded,
            opportunities::purchase(&*economy, firms, companies, actor, day, divide(cash, 2)),
        );
        action = KernelRequest::load(proposal);
    }
    economy
        .ledger
        .set(Field::InvestmentGood, actor, ticks(proposal, 0));
    let split = economy.ledger.value(Field::SplitPerson, actor);
    if !equal(split, zero()) && !lt(cash, ticks(5000, 0)) {
        action = KernelRequest::household(HouseholdSplit::Form);
    }
    let moving = economy.ledger.number(Field::MoveDue, actor);
    let destination = economy.ledger.number(Field::MoveTarget, actor);
    if destination > 0 && moving == 0 {
        let actor_at = economy.profiles.at(Ref::new(actor)).location();
        let distance =
            actor_at.distance(&economy.profiles.at(Ref::new(destination - 1)).location());
        let rural = !equal(economy.ledger.value(Field::LandPlots, actor), zero());
        let nearby = rural && distance <= config.commute_speed;
        let migration = select(
            !lt(cash, ticks(MOVING_FARE, 0)),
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
    let status = economy.ledger.code::<EnterpriseState>(actor);
    let living = economy.ledger.number(Field::LivingMembers, actor);
    if household && living == 0 && needs_living_household(&action) {
        action = KernelRequest::none();
    }
    let estate = economy.ledger.number(Field::EstateSettled, actor);
    if !household && status.is(EnterpriseState::Liquidating) {
        action = KernelRequest::bare(RequestKind::Close);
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
    let pending = economy.ledger.number(Field::PendingCapacity, actor);
    let building = economy
        .ledger
        .code::<bad_econ_domain::property::ProjectStatus>(actor)
        .is(bad_econ_domain::property::ProjectStatus::Building);
    if !household && status.is(EnterpriseState::Operating) && pending > 0 && !building {
        action = KernelRequest::new(RequestKind::Expand, pending);
    }
    let invested = economy.ledger.value(Field::EquityInvested, actor);
    if action.is_none()
        && household
        && living > 0
        && equal(invested, zero())
        && !lt(capital, ticks(20_000, 0))
        && (day.is_multiple_of(REVIEW_DAYS) || pending_investment)
    {
        let samples = select(pending_investment, 1u32, 16u32);
        let actor_at = economy.profiles.at(Ref::new(actor)).location();
        for sample in 0..samples {
            let candidate = select(
                pending_investment,
                investment.target(),
                actor + day * 17 + sample * 31,
            ) % config.actors;
            let candidate_kind = economy.profiles.at(Ref::new(candidate)).kind();
            let status = economy.ledger.code::<EnterpriseState>(candidate);
            let sales = economy.ledger.value(Field::Sales, candidate);
            let demand = economy.ledger.value(Field::Demand, candidate);
            let operating = economy.ledger.value(Field::OperatingReserve, candidate);
            let funds = economy.ledger.value(Field::Cash, candidate);
            let price = economy.ledger.number(Field::Price, candidate);
            let wage = economy.ledger.number(Field::Wage, candidate);
            let labor = economy.ledger.number(Field::LaborMinutes, candidate);
            let output = economy.ledger.number(Field::OutputTicks, candidate);
            let first_cost = times32(
                economy.ledger.number(Field::FirstInputTicks, candidate),
                economy.ledger.number(Field::FirstInputCost, candidate),
            );
            let second_cost = times32(
                economy.ledger.number(Field::SecondInputTicks, candidate),
                economy.ledger.number(Field::SecondInputCost, candidate),
            );
            let crew = bad_econ_world::firms::batch_crew(&economy.ledger, candidate);
            let packet_cost = plus(
                times32(wage, labor * crew),
                plus(first_cost, second_cost).value,
            )
            .value;
            let profitable = !equal(sales, zero()) && lt(packet_cost, times32(price, output));
            let nearby = actor_at.distance(&economy.profiles.at(Ref::new(candidate)).location())
                <= config.search_radius;
            if action.is_none()
                && !candidate_kind.is_household()
                && status.before(EnterpriseState::Liquidating)
                && profitable
                && nearby
                && !equal(demand, zero())
                && lt(funds, operating)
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
        let reserve = economy.ledger.value(Field::OperatingReserve, actor);
        action = KernelRequest::load(opportunities::purchase(
            &*economy,
            firms,
            companies,
            actor,
            day,
            positive(cash, firm_reserve(config, kind, reserve)),
        ));
    }
    if people > 1 && changes_ownership(&action) {
        economy
            .ledger
            .set(Field::InvestmentGood, actor, ticks(action.bits(), 0));
        let person = economy.ledger.value(Field::CohortDelegate, actor);
        economy.ledger.set(Field::SplitPerson, actor, person);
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
    world
        .play()
        .tune(FoundingTerms {
            entrepreneurship: world.config().entrepreneurship,
        })
        .run(quote_inputs)
        .run(mobility::price_needs)
        .run(propose_enterprises)
        .list::<Petitions>()
}
