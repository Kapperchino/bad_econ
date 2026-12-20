use super::{
    market::{quoting, services},
    recovery::CopyDirection,
    subsystem::{Hosts, Placed, Slot, Subsystem, Turn, hosted_stage, recorded_stage},
    transport::{NetworkActivity, TransportRuntime, TransportStage},
    world::World,
};
use crate::accounting::audit::AuditTables;
use crate::phases::{actors, opening};
use crate::property::{self, landlords};
use crate::routing::Modes;
use crate::trade::{Markets, ProvisionMarket};
use anyhow::Result;
use bad_econ_compute::gpu::tensor;
use bad_econ_core::schedule::{HostStage, Schedule};
use bad_econ_domain::{Phase, Scenario, State, calendar::Weather};
use bad_econ_world::configuration::{MarketTables, PlanningTables};
use burn_wgpu::CubeTensor;

pub struct EconomyRuntime {
    pub feedback: CubeTensor,
    pub network_activity: NetworkActivity,
    pub observation: AuditTables,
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
            services::schedule_quotes(schedule, phase);
        });
        bad_econ_agents::public::medicine::schedule_appointments(schedule);
        Self::schedule_opening(schedule, scenario);
        landlords::schedule_rentals(schedule);
        Self::schedule_proposal(schedule);
        schedule
            .stage("labor_market", recorded_stage(clear_labor_market))
            .within(Phase::Commitment, Slot::Main);
        schedule
            .stage("produce_batches", actors::produce_batches)
            .within(Phase::Commitment, Slot::Close);
        Self::schedule_work(schedule, scenario);
        schedule
            .stage("provision_markets", recorded_stage(clear_provision_markets))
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
            .stage("clear_feedback", hosted_stage(clear_feedback))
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
            .stage("quote_inputs", input_quote_stage())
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
            .stage("pay_wages", recorded_stage(pay_wages))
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
            .stage("report_wages", recorded_stage(report_market))
            .within(Phase::WorkPayment, Slot::Main);
    }

    fn schedule_accounts<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage("requote_inputs", input_quote_stage())
            .within(Phase::AccountsDecisions, Slot::Main);
        schedule
            .stage("update_accounts", actors::update_accounts)
            .within(Phase::AccountsDecisions, Slot::Main);
        property::schedule_consolidation(schedule, scenario);
        landlords::schedule_settlement(schedule);
    }
}

fn weather_stage<C: Hosts<EconomyRuntime>>() -> HostStage<C> {
    HostStage::open(|context: &mut C| {
        let world = context.turn().world;
        world.economy.config.heating_per_person =
            Weather::on_day(world.clock.day).heating_units_per_person;
        Ok(())
    })
}

fn reset_stage<C: Hosts<EconomyRuntime>>() -> HostStage<C> {
    HostStage::open(|context: &mut C| {
        context.world().hosted()?.core().reset();
        Ok(())
    })
}

fn transport_stage<C: Hosts<EconomyRuntime>>(stage: TransportStage) -> HostStage<C> {
    HostStage::open(move |context: &mut C| Modes::run(context.world(), stage))
}

fn input_quote_stage<C: Hosts<EconomyRuntime>>() -> HostStage<C> {
    HostStage::open(|context: &mut C| {
        let world = context.world();
        quoting::requote_inputs(world.hosted()?, &world.economy.spatial);
        Ok(())
    })
}

fn clear_feedback(world: &World, runtime: &mut EconomyRuntime) -> Result<()> {
    world.device.clear(&runtime.feedback);
    Ok(())
}

fn clear_labor_market(turn: EconomyTurn<'_>) -> Result<()> {
    let mut markets = Markets::new(turn.world, turn.runtime);
    markets.clearing().hire(turn.trace, turn.evidence)?;
    markets.clearing().market_result(turn.evidence)
}

fn pay_wages(turn: EconomyTurn<'_>) -> Result<()> {
    Markets::new(turn.world, turn.runtime)
        .clearing()
        .pay_wages(turn.trace, turn.evidence)
}

fn report_market(turn: EconomyTurn<'_>) -> Result<()> {
    Markets::new(turn.world, turn.runtime)
        .clearing()
        .market_result(turn.evidence)
}

fn clear_provision_markets(turn: EconomyTurn<'_>) -> Result<()> {
    ProvisionMarket::provision(&mut Markets::new(turn.world, turn.runtime), turn.evidence)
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
