use super::{
    EconomyStage,
    market::{construction, feedback, pricing::REPLACEMENT_QUOTES, search::quotes::SEARCH_PLANE},
    parameters::EconomyParameters,
    policy::{self, MATCHING_ROUNDS},
    recovery::CopyDirection,
    subsystem::{Hosts, Placed, Slot, Subsystem, Turn, hosted_stage},
    transport::{BookingExecution, NetworkActivity, TransportRuntime, TransportStage},
    world::World,
};
use crate::accounting::audit::ObservationBuffers;
use crate::phases::{actors, opening};
use crate::property;
use crate::routing::Modes;
use crate::trade::{
    MarketReplay, MarketTurn, MarketWork, Markets, MarketsRef, MatchingRound, ProvisionMarket,
};
use anyhow::Result;
use bad_econ_compute::capabilities;
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::gpu::tensor;
use bad_econ_compute::storage::{flags::CONTROL_WORDS, layout::TICK_WORDS};
use bad_econ_core::schedule::{HostStage, Schedule};
use bad_econ_domain::{Market, Phase, Scenario, State, StoreNetwork, calendar::Weather};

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
        Phase::ALL.into_iter().for_each(|phase| {
            schedule
                .stage("set_weather", hosted_stage(set_weather))
                .within(phase, Slot::Prepare);
            schedule
                .stage("quote_construction", hosted_stage(quote_construction))
                .within(phase, Slot::Prepare);
        });
        Self::schedule_opening(schedule);
        schedule
            .stage("assign_rentals", property_stage(Phase::Observation))
            .within(Phase::Observation, Slot::Main);
        Self::schedule_proposal(schedule);
        schedule
            .stage("labor_market", hosted_stage(clear_labor_market))
            .within(Phase::Commitment, Slot::Main);
        Self::schedule_work(schedule, scenario);
        schedule
            .stage("provision_markets", hosted_stage(clear_provision_markets))
            .within(Phase::ProvisionPurchase, Slot::Main);
        schedule
            .stage("close_production", actors::close_production)
            .within(Phase::PhysicalClose, Slot::Main);
        schedule
            .stage("build_property", property_stage(Phase::PhysicalClose))
            .within(Phase::PhysicalClose, Slot::Main);
        Self::schedule_accounts(schedule);
        schedule
            .stage("close_transport", transport_stage(TransportStage::Close))
            .within(Phase::Audit, Slot::Main);
    }

    fn schedule_opening<C: Hosts<Self>>(schedule: &mut Schedule<C>) {
        schedule
            .stage("clear_feedback", hosted_stage(clear_feedback))
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("settle_arrivals", opening::settle_arrivals)
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("reset_daily_columns", hosted_stage(reset_daily_columns))
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("land_deliveries", opening::land_deliveries)
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("allocate_property", property_stage(Phase::Opening))
            .within(Phase::Opening, Slot::Main);
    }

    fn schedule_proposal<C: Hosts<Self>>(schedule: &mut Schedule<C>) {
        schedule
            .stage("quote_transport", transport_stage(TransportStage::Quotes))
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("quote_inputs", hosted_stage(quote_inputs))
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("survey_rivals", actors::survey_rivals)
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("plan_production", actor_stage(Phase::Proposal))
            .within(Phase::Proposal, Slot::Main);
    }

    fn schedule_work<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage("pay_wages", hosted_stage(pay_wages))
            .within(Phase::WorkPayment, Slot::Main);
        schedule
            .stage("finish_work", actor_stage(Phase::WorkPayment))
            .within(Phase::WorkPayment, Slot::Main);
        scenario.config().rent.iter().for_each(|_| {
            schedule
                .stage("collect_firm_rent", actors::collect_firm_rent)
                .within(Phase::WorkPayment, Slot::Main);
        });
        schedule
            .stage(
                "operate_transport",
                transport_stage(TransportStage::Operations),
            )
            .within(Phase::WorkPayment, Slot::Main);
        schedule
            .stage("report_wages", hosted_stage(report_market))
            .within(Phase::WorkPayment, Slot::Main);
    }

    fn schedule_accounts<C: Hosts<Self>>(schedule: &mut Schedule<C>) {
        schedule
            .stage("requote_inputs", hosted_stage(requote_inputs))
            .within(Phase::AccountsDecisions, Slot::Main);
        schedule
            .stage("update_accounts", actor_stage(Phase::AccountsDecisions))
            .within(Phase::AccountsDecisions, Slot::Main);
        schedule
            .stage("settle_property", property_stage(Phase::AccountsDecisions))
            .within(Phase::AccountsDecisions, Slot::Main);
    }
}

fn set_weather(turn: EconomyTurn<'_>) -> Result<()> {
    turn.world.economy.config.heating_per_person =
        Weather::on_day(turn.world.clock.day).heating_units_per_person;
    Ok(())
}

fn quote_construction(turn: EconomyTurn<'_>) -> Result<()> {
    construction::refresh(&turn.world.hosted()?);
    Ok(())
}

fn reset_daily_columns(turn: EconomyTurn<'_>) -> Result<()> {
    turn.world.hosted()?.core().reset();
    Ok(())
}

fn actor_stage<C: Hosts<EconomyRuntime>>(phase: Phase) -> HostStage<C> {
    hosted_stage(move |turn: EconomyTurn<'_>| {
        actors::advance(&turn.world.hosted()?, phase);
        Ok(())
    })
}

fn transport_stage<C: Hosts<EconomyRuntime>>(stage: TransportStage) -> HostStage<C> {
    hosted_stage(move |turn: EconomyTurn<'_>| Modes::run(turn.world, stage))
}

fn property_stage<C: Hosts<EconomyRuntime>>(phase: Phase) -> HostStage<C> {
    hosted_stage(move |turn: EconomyTurn<'_>| {
        let host = turn.world.hosted()?;
        property::launch(&host, &turn.world.economy.spatial, phase);
        property::landlords::launch(&host, phase);
        Ok(())
    })
}

fn clear_feedback(turn: EconomyTurn<'_>) -> Result<()> {
    let markets = MarketsRef::new(turn.world, turn.runtime);
    let actors = markets.world.metadata.actors.len();
    let words = match markets.world.economy.config.store_network {
        StoreNetwork::Separate => feedback::fixed_words(actors),
        StoreNetwork::Combined => CONTROL_WORDS + actors * TICK_WORDS,
    };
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

fn quote_inputs(turn: EconomyTurn<'_>) -> Result<()> {
    launch_input_quotes(turn, Phase::Proposal)
}

fn requote_inputs(turn: EconomyTurn<'_>) -> Result<()> {
    launch_input_quotes(turn, Phase::AccountsDecisions)
}

fn launch_input_quotes(turn: EconomyTurn<'_>, phase: Phase) -> Result<()> {
    let markets = MarketsRef::new(turn.world, turn.runtime);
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

fn clear_labor_market(turn: EconomyTurn<'_>) -> Result<()> {
    let mut markets = Markets::new(turn.world, turn.runtime);
    std::iter::once(policy::RETAINED_LABOR_ROUND)
        .chain(0..MATCHING_ROUNDS)
        .try_for_each(|round| {
            markets
                .clearing()
                .run_market(
                    MarketTurn::standard(
                        Market::Labor,
                        Phase::Commitment,
                        turn.trace,
                        MatchingRound::new(round),
                    ),
                    turn.evidence,
                )
                .map(|_| ())
        })?;
    markets.clearing().market_result(turn.evidence)
}

fn pay_wages(turn: EconomyTurn<'_>) -> Result<()> {
    Markets::new(turn.world, turn.runtime)
        .clearing()
        .run_market(
            MarketTurn::standard(
                Market::Payroll,
                Phase::WorkPayment,
                turn.trace,
                MatchingRound::LAST,
            ),
            turn.evidence,
        )
        .map(|_| ())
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
                CopyDirection::Restore => {
                    tensor::copy_contiguous(&world.device, &audited, &live);
                    super::market::search::exchange::restore_topology(&world.hosted()?);
                }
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
