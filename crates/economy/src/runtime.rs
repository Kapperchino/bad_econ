use super::{
    EconomyStage,
    market::{construction, feedback, pricing::REPLACEMENT_QUOTES, search::quotes::SEARCH_PLANE},
    parameters::EconomyParameters,
    policy::{self, MATCHING_ROUNDS},
    recovery::CopyDirection,
    subsystem::{Slot, Step, Subsystem},
    transport::railway::RailStage,
    world::World,
};
use crate::trade::{MarketTurn, MatchingRound, ProvisionMarket};
use anyhow::Result;
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::gpu::tensor;
use bad_econ_compute::storage::{flags::CONTROL_WORDS, layout::TICK_WORDS};
use bad_econ_domain::{Market, Phase, PhaseEvidence, State, StoreNetwork, calendar::Weather};

#[derive(Clone, Copy)]
enum LocalStep {
    FreightQuotes,
    InputQuotes,
    ClearFeedback,
    Economy,
    FirmRent,
    RailInfrastructure,
    Property,
}

impl LocalStep {
    fn plan(phase: Phase) -> &'static [Self] {
        match phase {
            Phase::Opening => &[Self::ClearFeedback, Self::Economy, Self::Property],
            Phase::Proposal => &[
                Self::FreightQuotes,
                Self::InputQuotes,
                Self::Economy,
                Self::Property,
            ],
            Phase::AccountsDecisions => &[Self::InputQuotes, Self::Economy, Self::Property],
            Phase::PhysicalClose => &[Self::Economy, Self::Property],
            Phase::WorkPayment => &[
                Self::Economy,
                Self::FirmRent,
                Self::RailInfrastructure,
                Self::Property,
            ],
            Phase::Observation | Phase::Commitment | Phase::ProvisionPurchase | Phase::Audit => {
                &[Self::Economy, Self::Property]
            }
        }
    }
}

pub struct EconomyRuntime;

impl EconomyRuntime {
    fn prepare(world: &mut World) -> Result<()> {
        world.economy.config.heating_per_person =
            Weather::on_day(world.clock.day).heating_units_per_person;
        construction::refresh(world.gpu());
        Ok(())
    }

    fn trade(world: &mut World, step: Step, evidence: &mut PhaseEvidence) -> Result<()> {
        let Step { phase, trace, .. } = step;
        match phase {
            Phase::Commitment => {
                std::iter::once(policy::RETAINED_LABOR_ROUND)
                    .chain(0..MATCHING_ROUNDS)
                    .try_for_each(|round| {
                        world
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
                world.clearing().market_result(evidence)
            }
            Phase::WorkPayment => {
                world.clearing().run_market(
                    MarketTurn::standard(Market::Payroll, phase, trace, MatchingRound::LAST),
                    evidence,
                )?;
                Self::local(world, phase)?;
                world.clearing().market_result(evidence)
            }
            Phase::ProvisionPurchase => ProvisionMarket::provision(world, trace, evidence),
            Phase::Audit => {
                world.railways(RailStage::Close);
                Ok(())
            }
            Phase::Opening
            | Phase::Observation
            | Phase::Proposal
            | Phase::PhysicalClose
            | Phase::AccountsDecisions => Self::local(world, phase),
        }
    }

    fn local(world: &World, phase: Phase) -> Result<()> {
        let parameters =
            world
                .markets()
                .phase_parameters(phase, Market::Labor, world.metadata.actors.len())?;
        LocalStep::plan(phase)
            .iter()
            .try_for_each(|&step| Self::local_step(world, step, phase, &parameters))
    }

    fn local_step(
        world: &World,
        step: LocalStep,
        phase: Phase,
        parameters: &EconomyParameters,
    ) -> Result<()> {
        match step {
            LocalStep::FreightQuotes => world.refresh_freight_quotes(),
            LocalStep::InputQuotes => {
                let quotes = (world.economy.config.actors - world.economy.config.first_firm)
                    as usize
                    * REPLACEMENT_QUOTES;
                let (stage, threads) = match world.device.capabilities.plane_width() {
                    PlaneWidth::Fixed(32) => (
                        EconomyStage::InputQuotePlanes,
                        quotes * SEARCH_PLANE as usize,
                    ),
                    _ => (EconomyStage::InputQuotes, quotes),
                };
                world
                    .markets()
                    .run_stage(stage, threads, parameters, &world.market.work.scratch);
                world.markets().run_stage(
                    EconomyStage::ApplyInputQuotes,
                    quotes,
                    parameters,
                    &world.market.work.scratch,
                );
            }
            LocalStep::ClearFeedback => world.feedback().feedback_operation(
                EconomyStage::ClearFeedback,
                match world.economy.config.store_network {
                    StoreNetwork::Separate => feedback::fixed_words(world.metadata.actors.len()),
                    StoreNetwork::Combined => {
                        CONTROL_WORDS + world.metadata.actors.len() * TICK_WORDS
                    }
                },
                parameters,
            ),
            LocalStep::Economy => world.markets().run_stage(
                EconomyStage::Local,
                world.metadata.actors.len(),
                parameters,
                &world.market.work.proposals,
            ),
            LocalStep::FirmRent => {
                if world.scenario.config().rent.is_some() {
                    world.markets().run_stage(
                        EconomyStage::FirmRent,
                        world.metadata.actors.len(),
                        parameters,
                        &world.market.work.proposals,
                    )
                }
            }
            LocalStep::RailInfrastructure => world.railways(RailStage::Infrastructure),
            LocalStep::Property => {
                super::property::launch(
                    world.gpu(),
                    &world.economy.spatial,
                    &world.economy.control,
                    phase,
                );
                super::property::landlords::launch(world.gpu(), &world.economy.control, phase);
            }
        }
        Ok(())
    }
}

impl Subsystem for EconomyRuntime {
    fn step(&mut self, world: &mut World, step: Step, evidence: &mut PhaseEvidence) -> Result<()> {
        match step.slot {
            Slot::Prepare => Self::prepare(world),
            Slot::Main => Self::trade(world, step, evidence),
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
