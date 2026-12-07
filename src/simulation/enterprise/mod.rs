use crate::simulation::economy::buffers::DeviceEconomy;
use crate::simulation::system::Partitioning;
use crate::simulation::{economy::state::*, storage::tiles::Words};
pub(super) mod acquisitions;
mod assets;
mod formation;
pub(super) mod management;
mod opportunities;
pub(super) mod ownership;
mod settlement;
mod shares;
#[cfg(test)]
mod tests;
mod transitions;

pub(super) use formation::{HouseholdFormation, enter, form_households};
pub(super) use settlement::nearest_living_household;
pub(super) use transitions::{transitions, transitions_in_rows};

use super::{
    registry::{
        records::{
            ProposedRecord, RecordBuffers, RecordCountBuffers, RecordCountBuffersLaunch,
            RecordCountTiles, count_records,
        },
        request::{HouseholdSplit, KernelRequest, RequestKind},
    },
    storage::words::*,
    system::{AsBufferArg, Binder, ITEMS, Kernel, Members, System, Tiling, word_count},
};
use crate::domain::{
    ActorKind, Field, Good, MOVING_FARE,
    enterprise::{EnterpriseState, EntrepreneurialInterest, EstateStatus},
};
use crate::simulation::economy::configuration::{
    EconomyConfig, EconomySettings, Feature, MarketTables,
};
use crate::simulation::economy::policy::{POLICY_SCALE, REVIEW_DAYS};
use crate::simulation::gpu::random::mix;
use crate::simulation::storage::codes::{KernelActorKind, code_word};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::Dimension;

const ENTRY_CAPITAL: u32 = 10_000;
const ITEM: Dimension = Dimension(2);
const RECORD_WORD: Dimension = Dimension(3);

const FOUNDING_STREAM: u32 = 0x464f_554e;

fn reserve_floor(kind: ActorKind, reserve: u64) -> u64 {
    match kind {
        ActorKind::Firm(Good::Housing) => 0,
        _ => reserve,
    }
}

#[cube]
pub(in crate::simulation) fn firm_reserve(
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

#[derive(CubeType)]
struct FoundingInterest {
    founders: u32,
}

#[cube]
impl FoundingInterest {
    fn new(economy: &EconomyView<'_>, household: u32, day: u32, per_mille: u32) -> Self {
        let config = economy.ledger.config;
        let pooled =
            comptime!(config.cohorts == Feature::Enabled) && economy.actors.capacity(household) > 1;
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
            economy.actors.entrepreneurial_interest(household)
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
pub(in crate::simulation) fn founder_shares(economy: &EconomyView<'_>, household: u32) -> u32 {
    let config = economy.ledger.config;
    let pooled =
        comptime!(config.cohorts == Feature::Enabled) && economy.actors.capacity(household) > 1;
    let living = economy.ledger.value(Field::LivingMembers, household);
    select(pooled, max(living.extract(0usize), 1), 1)
}

#[derive(CubeType, CubeLaunch)]
struct ProposalInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    spatial: Box<[u32]>,
    output: Box<[u32]>,
    records: RecordCountBuffers,
    day: u32,
    entrepreneurship: u32,
}

#[derive(CubeType)]
struct ProposalTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    output: Words,
    records: RecordCountTiles,
    day: u32,
    entrepreneurship: u32,
}

#[cube]
impl ProposalTiles {
    fn of(input: ProposalInput) -> ProposalTiles {
        ProposalTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            spatial: Words::buffer(&input.spatial),
            output: Words::buffer(&input.output),
            records: RecordCountTiles::of(input.records),
            day: input.day,
            entrepreneurship: input.entrepreneurship,
        }
    }
}

struct EnterpriseProposals;
struct EntryQuotes;

#[cube]
impl Kernel for EntryQuotes {
    type Input = ProposalInput;

    fn execute(input: ProposalInput, space: &Partitioning) {
        let mut input = ProposalTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                opportunities::prepare_quotes(
                    &economy,
                    &input.spatial,
                    &mut input.records.scratch,
                    input.day,
                    &members,
                );
                crate::simulation::economy::households::mobility::prepare_quotes(
                    &input.tables,
                    &mut economy,
                    &input.spatial,
                    &mut input.records.scratch,
                    input.day,
                    &members,
                );
            }
        }
    }
}

#[cube]
impl Kernel for EnterpriseProposals {
    type Input = ProposalInput;

    fn execute(input: ProposalInput, space: &Partitioning) {
        count_records(propose_enterprises(input, space), space);
    }
}

#[cube]
fn propose_enterprises(input: ProposalInput, space: &Partitioning) -> ProposedRecord {
    let mut input = ProposalTiles::of(input);
    let mut request = 0u32;
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
            request = requests(
                &input.tables,
                &mut economy,
                &input.spatial,
                &input.records.scratch,
                &mut input.output,
                input.day,
                input.entrepreneurship,
                &members,
            );
        }
    }
    ProposedRecord {
        buffers: input.records,
        request,
    }
}

#[cube]
fn produces_good(action: u32) -> bool {
    action > 0 && action <= comptime!(Good::COUNT as u32)
}

#[cube]
fn needs_living_household(action: u32) -> bool {
    let request = KernelRequest::load(action);
    action <= comptime!(Good::COUNT as u32)
        || request.is(RequestKind::ProducerEntry)
        || request.is(RequestKind::DistributorEntry)
        || request.is(RequestKind::WageDependency)
        || request.is(RequestKind::Purchase)
        || request.is(RequestKind::StoreEntry)
}

#[cube]
fn changes_ownership(action: u32) -> bool {
    let request = KernelRequest::load(action);
    produces_good(action)
        || request.is(RequestKind::Invest)
        || request.is(RequestKind::ProducerEntry)
        || request.is(RequestKind::DistributorEntry)
        || request.is(RequestKind::StoreEntry)
}

#[allow(
    clippy::manual_is_multiple_of,
    reason = "CubeCL lowers explicit integer remainder"
)]
#[cube]
fn requests(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    quotes: &Words,
    output: &mut Words,
    day: u32,
    entrepreneurship: u32,
    members: &Members,
) -> u32 {
    let config = economy.ledger.config;
    let actor = members.item;
    let mut action = 0u32;
    if actor < config.actors {
        if comptime!(config.home_mode == Feature::Enabled)
            && economy.actors.kind(actor).is_household()
        {
            crate::simulation::economy::households::mobility::plan_move(
                tables, economy, spatial, quotes, actor, day,
            );
        }
        let target = economy.ledger.value(Field::InvestmentGood, actor);
        let cash = economy.ledger.value(Field::Cash, actor);
        let arrears = economy.ledger.value(Field::RentArrears, actor);
        let household = economy.actors.kind(actor).is_household();
        let invested = economy.ledger.value(Field::InvestmentFirm, actor);
        let living = economy.ledger.value(Field::LivingMembers, actor);
        let people = founder_shares(&*economy, actor);
        let interest = FoundingInterest::new(&*economy, actor, day, entrepreneurship);
        let capital = divide(cash, people);
        let pending_investment = comptime!(config.cohorts == Feature::Enabled)
            && KernelRequest::load(target.extract(0usize)).is(RequestKind::Invest);
        let eligible = !pending_investment
            && comptime!(config.home_mode == Feature::Enabled)
            && household
            && (interest.interested()
                || (comptime!(config.cohorts == Feature::Enabled) && !equal(target, zero())))
            && !equal(living, zero())
            && equal(invested, zero())
            && equal(arrears, zero())
            && !lt(capital, ticks(ENTRY_CAPITAL, 0));
        let mut proposal = 0;
        let review = !equal(target, zero()) || interest.reviews(actor, day);
        if eligible && review {
            proposal = opportunities::discover(tables, economy, spatial, quotes, actor, day);
            let discovered = KernelRequest::load(proposal);
            let source = select(
                discovered.is(RequestKind::ProducerEntry),
                discovered.target(),
                actor,
            );
            if !crate::simulation::economy::property::PropertySite::new(source)
                .authorized(&economy.ledger, actor)
            {
                proposal = 0;
            }
            action = proposal;
        }
        economy
            .ledger
            .set(Field::InvestmentGood, actor, ticks(proposal, 0));
        let split = economy.ledger.value(Field::SplitPerson, actor);
        if !equal(split, zero()) && !lt(cash, ticks(5000, 0)) {
            action = KernelRequest::household(HouseholdSplit::Form).bits();
        }
        let moving = economy.ledger.number(Field::MoveDue, actor);
        let destination = economy.ledger.number(Field::MoveTarget, actor);
        if destination > 0 && moving == 0 {
            let distance = economy.actors.distance(actor, destination - 1);
            let rural = !equal(economy.ledger.value(Field::LandPlots, actor), zero());
            let nearby = rural && distance <= config.commute_speed;
            let migration = select(
                !lt(cash, ticks(MOVING_FARE, 0)),
                KernelRequest::new(RequestKind::Move, destination).bits(),
                0,
            );
            action = select(
                nearby,
                KernelRequest::bare(RequestKind::WageDependency).bits(),
                migration,
            );
        }
        if moving > 0 && moving <= day {
            action = KernelRequest::bare(RequestKind::Arrive).bits();
        }
        let kind = economy.actors.kind(actor);
        let status = economy.ledger.code::<EnterpriseState>(actor);
        let living = economy.ledger.number(Field::LivingMembers, actor);
        if kind.is_household() && living == 0 && needs_living_household(action) {
            action = 0;
        }
        let estate = economy.ledger.number(Field::EstateSettled, actor);
        if !kind.is_household() && status.is(EnterpriseState::Liquidating) {
            action = KernelRequest::bare(RequestKind::Close).bits();
        }
        if kind.is_household()
            && living == 0
            && (estate == code_word::<EstateStatus>(EstateStatus::Open)
                || ((estate == code_word::<EstateStatus>(EstateStatus::AwaitingSettlement)
                    || estate == code_word::<EstateStatus>(EstateStatus::Unclaimed))
                    && (day + actor) % REVIEW_DAYS == 0))
        {
            action = KernelRequest::bare(RequestKind::Estate).bits();
        }
        let pending = economy.ledger.number(Field::PendingCapacity, actor);
        let building = crate::simulation::economy::property::PropertySite::new(actor)
            .has_construction_project(&economy.ledger);
        if !kind.is_household() && status.is(EnterpriseState::Operating) && pending > 0 && !building
        {
            action = KernelRequest::new(RequestKind::Expand, pending).bits();
        }
        let invested = economy.ledger.value(Field::EquityInvested, actor);
        if action == 0
            && kind.is_household()
            && living > 0
            && equal(invested, zero())
            && !lt(capital, ticks(20_000, 0))
            && (day % REVIEW_DAYS == 0 || pending_investment)
        {
            let samples = select(pending_investment, 1u32, 16u32);
            for sample in 0..samples {
                let candidate = select(
                    pending_investment,
                    KernelRequest::load(target.extract(0usize)).target(),
                    actor + day * 17 + sample * 31,
                ) % config.actors;
                let candidate_kind = economy.actors.kind(candidate);
                let status = economy.ledger.code::<EnterpriseState>(candidate);
                let sales = economy.ledger.value(Field::Sales, candidate);
                let demand = economy.ledger.value(Field::Demand, candidate);
                let operating = economy.ledger.value(Field::OperatingReserve, candidate);
                let funds = economy.ledger.value(Field::Cash, candidate);
                let price = economy.ledger.number(Field::Price, candidate);
                let wage = economy.ledger.number(Field::Wage, candidate);
                let labor = economy.ledger.number(Field::LaborMinutes, candidate);
                let output = economy.ledger.number(Field::OutputTicks, candidate);
                let inputs = economy.ledger.number(Field::InputTicks, candidate);
                let first_cost = economy.ledger.number(Field::FirstInputCost, candidate);
                let second_cost = economy.ledger.number(Field::SecondInputCost, candidate);
                let packet_cost = plus(
                    times32(wage, labor),
                    times32(inputs, first_cost + second_cost),
                )
                .value;
                let profitable = !equal(sales, zero()) && lt(packet_cost, times32(price, output));
                let nearby = economy.actors.distance(actor, candidate) <= config.search_radius;
                if action == 0
                    && !candidate_kind.is_household()
                    && status.before(EnterpriseState::Liquidating)
                    && profitable
                    && nearby
                    && !equal(demand, zero())
                    && lt(funds, operating)
                {
                    action = KernelRequest::targeting(RequestKind::Invest, candidate).bits();
                }
            }
        }
        if action == 0
            && day % REVIEW_DAYS == 0
            && !kind.is_household()
            && status.is(EnterpriseState::Operating)
        {
            let reserve = economy.ledger.value(Field::OperatingReserve, actor);
            action = opportunities::purchase(
                &*economy,
                spatial,
                actor,
                day,
                positive(cash, firm_reserve(config, kind, reserve)),
            );
        }
        if people > 1 && changes_ownership(action) {
            economy
                .ledger
                .set(Field::InvestmentGood, actor, ticks(action, 0));
            let person = economy.ledger.value(Field::CohortDelegate, actor);
            economy.ledger.set(Field::SplitPerson, actor, person);
            action = select(
                equal(person, zero()),
                0,
                KernelRequest::household(HouseholdSplit::SeparateOwner).bits(),
            );
        }
        output.set(actor, action);
    }
    action
}

pub(super) fn propose(
    DeviceEconomy {
        device,
        state,
        actors,
        config,
    }: DeviceEconomy<'_>,
    spatial: &CubeTensor,
    records: RecordBuffers<'_>,
    day: u32,
) {
    crate::simulation::economy::market::construction::refresh(DeviceEconomy {
        device,
        state,
        actors,
        config,
    });
    let elements = records.requests.meta.num_elements();
    let input = |_: &Binder<'_>| ProposalInputLaunch {
        state: state.buffer_arg(),
        actors: actors.buffer_arg(),
        config: config.launch(),
        tables: config.tables(),
        spatial: spatial.buffer_arg(),
        output: records.requests.buffer_arg(),
        records: RecordCountBuffersLaunch {
            births: records.births.buffer_arg(),
            scratch: records.scratch.buffer_arg(),
            actors: word_count(records.births) as u32,
            scan: super::parallel::ScanMode::new(device),
        },
        day,
        entrepreneurship: config.entrepreneurship,
    };
    let tiling = || Tiling::whole(ITEMS, elements, device.workgroup);
    EntryQuotes::launch_tiled(device, tiling(), input);
    EnterpriseProposals::launch_tiled(device, tiling(), input);
}
