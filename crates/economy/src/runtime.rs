use super::{
    EconomyStage,
    market::{construction, feedback, pricing::REPLACEMENT_QUOTES, search::quotes::SEARCH_PLANE},
    parameters::EconomyParameters,
    policy::{self, MATCHING_ROUNDS},
    recovery::CopyDirection,
    subsystem::{Slot, Step, Subsystem},
    transport::{BookingExecution, NetworkActivity, TransportRuntime, TransportStage},
    world::World,
};
use crate::accounting::audit::ObservationBuffers;
use crate::routing::Modes;
use crate::trade::{
    MarketReplay, MarketTurn, MarketWork, Markets, MarketsRef, MatchingRound, ProvisionMarket,
};
use anyhow::Result;
use bad_econ_compute::capabilities;
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::gpu::tensor;
use bad_econ_compute::storage::{flags::CONTROL_WORDS, layout::TICK_WORDS};
use bad_econ_domain::{Market, Phase, PhaseEvidence, State, StoreNetwork, calendar::Weather};

#[derive(Clone, Copy)]
enum LocalStep {
    TransportQuotes,
    InputQuotes,
    RivalQuotes,
    ClearFeedback,
    Economy,
    FirmRent,
    TransportOperations,
    Property,
}

impl LocalStep {
    fn plan(phase: Phase) -> &'static [Self] {
        match phase {
            Phase::Opening => &[Self::ClearFeedback, Self::Economy, Self::Property],
            Phase::Proposal => &[
                Self::TransportQuotes,
                Self::InputQuotes,
                Self::RivalQuotes,
                Self::Economy,
                Self::Property,
            ],
            Phase::AccountsDecisions => &[Self::InputQuotes, Self::Economy, Self::Property],
            Phase::PhysicalClose => &[Self::Economy, Self::Property],
            Phase::WorkPayment => &[
                Self::Economy,
                Self::FirmRent,
                Self::TransportOperations,
                Self::Property,
            ],
            Phase::Observation | Phase::Commitment | Phase::ProvisionPurchase | Phase::Audit => {
                &[Self::Economy, Self::Property]
            }
        }
    }
}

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

impl EconomyRuntime {
    fn prepare(world: &mut World) -> Result<()> {
        world.economy.config.heating_per_person =
            Weather::on_day(world.clock.day).heating_units_per_person;
        construction::refresh(world.gpu());
        Ok(())
    }

    pub fn trade(
        markets: &mut Markets<'_>,
        step: Step,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let Step { phase, trace, .. } = step;
        match phase {
            Phase::Commitment => {
                std::iter::once(policy::RETAINED_LABOR_ROUND)
                    .chain(0..MATCHING_ROUNDS)
                    .try_for_each(|round| {
                        markets
                            .clearing()
                            .run_market(
                                MarketTurn::standard(
                                    Market::Labor,
                                    phase,
                                    trace,
                                    MatchingRound::new(round),
                                ),
                                evidence,
                            )
                            .map(|_| ())
                    })?;
                markets.clearing().market_result(evidence)
            }
            Phase::WorkPayment => {
                markets.clearing().run_market(
                    MarketTurn::standard(Market::Payroll, phase, trace, MatchingRound::LAST),
                    evidence,
                )?;
                Self::local(markets.shared(), phase)?;
                markets.clearing().market_result(evidence)
            }
            Phase::ProvisionPurchase => ProvisionMarket::provision(markets, trace, evidence),
            Phase::Audit => {
                Modes::run(markets.world, TransportStage::Close);
                Ok(())
            }
            Phase::Opening
            | Phase::Observation
            | Phase::Proposal
            | Phase::PhysicalClose
            | Phase::AccountsDecisions => Self::local(markets.shared(), phase),
        }
    }

    fn local(markets: MarketsRef<'_>, phase: Phase) -> Result<()> {
        let parameters = markets.context().phase_parameters(
            phase,
            Market::Labor,
            markets.world.metadata.actors.len(),
        )?;
        LocalStep::plan(phase)
            .iter()
            .try_for_each(|&step| Self::local_step(markets, step, phase, &parameters))
    }

    fn local_step(
        markets: MarketsRef<'_>,
        step: LocalStep,
        phase: Phase,
        parameters: &EconomyParameters,
    ) -> Result<()> {
        match step {
            LocalStep::TransportQuotes => Modes::run(markets.world, TransportStage::Quotes),
            LocalStep::InputQuotes => {
                let quotes = (markets.world.economy.config.actors
                    - markets.world.economy.config.first_firm)
                    as usize
                    * REPLACEMENT_QUOTES;
                let (stage, threads) = match markets.world.device.capabilities.plane_width() {
                    PlaneWidth::Fixed(32) => (
                        EconomyStage::InputQuotePlanes,
                        quotes * SEARCH_PLANE as usize,
                    ),
                    _ => (EconomyStage::InputQuotes, quotes),
                };
                markets.context().run_stage(
                    stage,
                    threads,
                    parameters,
                    &markets.runtime.market.work.scratch,
                );
                markets.context().run_stage(
                    EconomyStage::ApplyInputQuotes,
                    quotes,
                    parameters,
                    &markets.runtime.market.work.scratch,
                );
            }
            LocalStep::ClearFeedback => markets.feedback().feedback_operation(
                EconomyStage::ClearFeedback,
                match markets.world.economy.config.store_network {
                    StoreNetwork::Separate => {
                        feedback::fixed_words(markets.world.metadata.actors.len())
                    }
                    StoreNetwork::Combined => {
                        CONTROL_WORDS + markets.world.metadata.actors.len() * TICK_WORDS
                    }
                },
                parameters,
            ),
            LocalStep::RivalQuotes => markets.context().run_stage(
                EconomyStage::RivalQuotes,
                (markets.world.economy.config.actors - markets.world.economy.config.first_firm)
                    as usize
                    * bad_econ_domain::Good::COUNT,
                parameters,
                &markets.runtime.market.work.proposals,
            ),
            LocalStep::Economy => markets.context().run_stage(
                EconomyStage::Local,
                markets.world.metadata.actors.len(),
                parameters,
                &markets.runtime.market.work.proposals,
            ),
            LocalStep::FirmRent => {
                if markets.world.scenario.config().rent.is_some() {
                    markets.context().run_stage(
                        EconomyStage::FirmRent,
                        markets.world.metadata.actors.len(),
                        parameters,
                        &markets.runtime.market.work.proposals,
                    )
                }
            }
            LocalStep::TransportOperations => Modes::run(markets.world, TransportStage::Operations),
            LocalStep::Property => {
                super::property::launch(
                    markets.world.gpu(),
                    &markets.world.economy.spatial,
                    &markets.world.economy.control,
                    phase,
                );
                super::property::landlords::launch(
                    markets.world.gpu(),
                    &markets.world.economy.control,
                    phase,
                );
            }
        }
        Ok(())
    }
}

impl Subsystem for EconomyRuntime {
    fn step(&mut self, world: &mut World, step: Step, evidence: &mut PhaseEvidence) -> Result<()> {
        match step.slot {
            Slot::Prepare => Self::prepare(world),
            Slot::Main => Self::trade(&mut Markets::new(world, self), step, evidence),
            Slot::Open | Slot::Close => Ok(()),
        }
    }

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
                    super::market::search::exchange::restore_topology(world);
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
