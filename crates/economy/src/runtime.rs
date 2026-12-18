use super::{
    EconomyStage,
    market::{feedback, pricing::REPLACEMENT_QUOTES, search::quotes::SEARCH_PLANE, services},
    parameters::EconomyParameters,
    policy::{self, MATCHING_ROUNDS},
    recovery::CopyDirection,
    subsystem::{Hosts, Placed, Slot, Subsystem, Turn, hosted_stage, recorded_stage},
    transport::{BookingExecution, NetworkActivity, TransportRuntime, TransportStage},
    world::World,
};
use crate::accounting::audit::ObservationBuffers;
use crate::phases::{actors, opening};
use crate::property::{self, landlords};
use crate::routing::{self, Modes};
use crate::trade::{
    MarketReplay, MarketTurn, MarketWork, Markets, MarketsRef, MatchingRound, ProvisionMarket,
};
use crate::{market, settlement, systems, trade};
use anyhow::Result;
use bad_econ_compute::capabilities;
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::gpu::tensor;
use bad_econ_compute::system::{Sharing, SystemSet};
use bad_econ_core::{
    schedule::{HostStage, Schedule, StageAccess},
    table::Table,
};
use bad_econ_domain::{Market, Phase, Scenario, State, calendar::Weather};
use bad_econ_world::{
    configuration::{MarketTables, PlanningTables, market_tables},
    host::{control, economy_config},
    tables::{Actor, Firm},
};

#[derive(Clone, Copy)]
pub struct ExecutionModes {
    pub(crate) market_replay: MarketReplay,
    pub network_activity: NetworkActivity,
    pub booking_execution: BookingExecution,
}

impl ExecutionModes {
    pub fn initial() -> Self {
        Self {
            market_replay: MarketReplay::Reusable,
            network_activity: NetworkActivity::Active,
            booking_execution: BookingExecution::Synchronous,
        }
    }

    pub fn after_registry_growth(self, backend: capabilities::Backend) -> Self {
        Self {
            market_replay: match backend {
                capabilities::Backend::Metal => MarketReplay::Reusable,
                capabilities::Backend::Wgpu => MarketReplay::RegistryGrowth,
            },
            ..self
        }
    }
}

pub struct EconomyRuntime {
    pub market: MarketWork,
    pub modes: ExecutionModes,
    pub observation: ObservationBuffers,
}

type EconomyTurn<'a> = Turn<'a, EconomyRuntime>;

impl EconomyRuntime {
    pub fn schedule<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .resource::<MarketTables>(|context: &mut C| Ok(context.world().economy.config.tables()))
            .resource::<PlanningTables>(|context: &mut C| {
                Ok(context.world().economy.config.planning_tables())
            });
        Phase::ALL.into_iter().for_each(|phase| {
            schedule
                .stage("set_weather", weather_stage())
                .within(phase, Slot::Prepare);
            schedule
                .stage("quote_services", services_stage())
                .within(phase, Slot::Prepare);
        });
        bad_econ_agents::public::medicine::schedule_appointments(schedule);
        Self::schedule_opening(schedule, scenario);
        landlords::schedule_rentals(schedule);
        Self::schedule_proposal(schedule);
        schedule
            .stage(
                "labor_market",
                recorded_stage(trading(), clear_labor_market),
            )
            .within(Phase::Commitment, Slot::Main);
        schedule
            .stage("produce_batches", actors::produce_batches)
            .within(Phase::Commitment, Slot::Close);
        Self::schedule_work(schedule, scenario);
        schedule
            .stage(
                "provision_markets",
                recorded_stage(
                    trading().and(actors::collect_household_rent),
                    clear_provision_markets,
                ),
            )
            .within(Phase::ProvisionPurchase, Slot::Main);
        schedule
            .stage("close_production", actors::close_production)
            .within(Phase::PhysicalClose, Slot::Main);
        crate::exports::schedule_exports(schedule);
        schedule
            .stage("build_property", property::build_property)
            .within(Phase::PhysicalClose, Slot::Main);
        Self::schedule_accounts(schedule, scenario);
        schedule
            .stage("close_transport", transport_stage(TransportStage::Close))
            .within(Phase::Audit, Slot::Main);
    }

    fn schedule_opening<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage(
                "clear_feedback",
                hosted_stage(SystemSet::of(systems::clear_feedback), clear_feedback),
            )
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("settle_arrivals", opening::settle_arrivals)
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("reset_daily_columns", reset_stage())
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("land_deliveries", opening::land_deliveries)
            .within(Phase::Opening, Slot::Main);
        property::schedule_regions(schedule, scenario);
    }

    fn schedule_proposal<C: Hosts<Self>>(schedule: &mut Schedule<C>) {
        schedule
            .stage("quote_transport", transport_stage(TransportStage::Quotes))
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("quote_inputs", input_quote_stage(Phase::Proposal))
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("survey_rivals", actors::survey_rivals)
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("plan_production", actors::plan_production)
            .within(Phase::Proposal, Slot::Main);
    }

    fn schedule_work<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage("pay_wages", recorded_stage(trading(), pay_wages))
            .within(Phase::WorkPayment, Slot::Main);
        crate::production::grist::schedule_grist(schedule);
        schedule
            .stage("finish_work", actors::finish_work)
            .within(Phase::WorkPayment, Slot::Main);
        scenario.config().rent.iter().for_each(|_| {
            schedule
                .stage("collect_firm_rent", actors::collect_firm_rent)
                .within(Phase::WorkPayment, Slot::Main);
        });
        bad_econ_agents::public::treasury::schedule_treasury(schedule);
        schedule
            .stage(
                "operate_transport",
                transport_stage(TransportStage::Operations),
            )
            .within(Phase::WorkPayment, Slot::Main);
        schedule
            .stage("report_wages", recorded_stage(trading(), report_market))
            .within(Phase::WorkPayment, Slot::Main);
    }

    fn schedule_accounts<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage(
                "requote_inputs",
                input_quote_stage(Phase::AccountsDecisions),
            )
            .within(Phase::AccountsDecisions, Slot::Main);
        schedule
            .stage("update_accounts", actors::update_accounts)
            .within(Phase::AccountsDecisions, Slot::Main);
        property::schedule_consolidation(schedule, scenario);
        landlords::schedule_settlement(schedule);
    }
}

fn trading() -> SystemSet {
    market::systems()
        .joined(settlement::systems())
        .joined(routing::systems())
        .joined(systems::systems())
        .joined(trade::systems())
        .without(systems::inspect_actor)
}

fn weather_stage<C: Hosts<EconomyRuntime>>() -> HostStage<C> {
    HostStage::new(
        StageAccess::default().touching([economy_config(Sharing::Write)]),
        |context: &mut C| {
            let world = context.turn().world;
            world.economy.config.heating_per_person =
                Weather::on_day(world.clock.day).heating_units_per_person;
            Ok(())
        },
    )
}

fn services_stage<C: Hosts<EconomyRuntime>>() -> HostStage<C> {
    HostStage::launching(services::systems(), |context: &mut C| {
        services::refresh(&context.world().hosted()?);
        Ok(())
    })
    .touching([
        market_tables(Sharing::Write),
        economy_config(Sharing::Write),
    ])
}

fn reset_stage<C: Hosts<EconomyRuntime>>() -> HostStage<C> {
    HostStage::new(
        StageAccess::resetting(&[Actor::schema(), Firm::schema()]),
        |context: &mut C| {
            context.world().hosted()?.core().reset();
            Ok(())
        },
    )
}

fn transport_stage<C: Hosts<EconomyRuntime>>(stage: TransportStage) -> HostStage<C> {
    HostStage::launching(routing::systems(), move |context: &mut C| {
        Modes::run(context.world(), stage)
    })
    .touching([
        economy_config(Sharing::Write),
        market_tables(Sharing::Write),
        control(Sharing::Write),
    ])
}

fn input_quote_stage<C: Hosts<EconomyRuntime>>(phase: Phase) -> HostStage<C> {
    hosted_stage(
        SystemSet::of(systems::quote_inputs)
            .and(systems::quote_inputs_by_plane)
            .and(systems::apply_input_quotes),
        move |world, runtime| launch_input_quotes(MarketsRef::new(world, runtime), phase),
    )
    .touching([market_tables(Sharing::Read)])
}

fn clear_feedback(world: &World, runtime: &mut EconomyRuntime) -> Result<()> {
    let markets = MarketsRef::new(world, runtime);
    let actors = markets.world.metadata.actors.len();
    let words = feedback::words(actors);
    let parameters = local_parameters(markets, Phase::Opening)?;
    markets
        .feedback()
        .feedback_operation(EconomyStage::ClearFeedback, words, &parameters);
    Ok(())
}

fn local_parameters(markets: MarketsRef<'_>, phase: Phase) -> Result<EconomyParameters> {
    markets
        .context()
        .phase_parameters(phase, Market::Labor, markets.world.metadata.actors.len())
}

fn launch_input_quotes(markets: MarketsRef<'_>, phase: Phase) -> Result<()> {
    let parameters = local_parameters(markets, phase)?;
    let config = &markets.world.economy.config;
    let quotes = (config.actors - config.first_firm) as usize * REPLACEMENT_QUOTES;
    let (stage, threads) = match markets.world.device.capabilities.plane_width() {
        PlaneWidth::Fixed(32) => (
            EconomyStage::InputQuotePlanes,
            quotes * SEARCH_PLANE as usize,
        ),
        _ => (EconomyStage::InputQuotes, quotes),
    };
    [(stage, threads), (EconomyStage::ApplyInputQuotes, quotes)]
        .into_iter()
        .for_each(|(stage, threads)| {
            markets.context().run_stage(
                stage,
                threads,
                &parameters,
                &markets.runtime.market.work.scratch,
            )
        });
    Ok(())
}

const LABOR_ROUNDS: [usize; 4] = [policy::RETAINED_LABOR_ROUND, 0, 1, MATCHING_ROUNDS - 1];

fn clear_labor_market(turn: EconomyTurn<'_>) -> Result<()> {
    let mut markets = Markets::new(turn.world, turn.runtime);
    LABOR_ROUNDS.into_iter().try_for_each(|round| {
        markets.clearing().clear_employment(
            MarketTurn::standard(
                Market::Labor,
                Phase::Commitment,
                turn.trace,
                MatchingRound::new(round),
            ),
            turn.evidence,
        )
    })?;
    markets.clearing().market_result(turn.evidence)
}

fn pay_wages(turn: EconomyTurn<'_>) -> Result<()> {
    Markets::new(turn.world, turn.runtime)
        .clearing()
        .clear_employment(
            MarketTurn::standard(
                Market::Payroll,
                Phase::WorkPayment,
                turn.trace,
                MatchingRound::LAST,
            ),
            turn.evidence,
        )
}

fn report_market(turn: EconomyTurn<'_>) -> Result<()> {
    Markets::new(turn.world, turn.runtime)
        .clearing()
        .market_result(turn.evidence)
}

fn clear_provision_markets(turn: EconomyTurn<'_>) -> Result<()> {
    ProvisionMarket::provision(
        &mut Markets::new(turn.world, turn.runtime),
        turn.trace,
        turn.evidence,
    )
}

impl Subsystem for EconomyRuntime {
    fn preserve(&self, world: &World, direction: CopyDirection) -> Result<()> {
        let config = &world.economy.config;
        if let (Some(live), Some(audited)) = (
            config.commercial_buffer(CopyDirection::Save),
            config.commercial_buffer(CopyDirection::Restore),
        ) {
            match direction {
                CopyDirection::Save => tensor::copy_contiguous(&world.device, &live, &audited),
                CopyDirection::Restore => tensor::copy_contiguous(&world.device, &audited, &live),
            }
        }
        Ok(())
    }

    fn record(&self, world: &World, direction: CopyDirection, state: &mut State) -> Result<()> {
        state.commercial_history = world
            .economy
            .config
            .commercial_history(&world.device, direction)?;
        Ok(())
    }
}
