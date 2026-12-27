use super::{
    market::{feedback, news, quoting, rivals::survey_rivals, services},
    subsystem::{Hosted, Hosts, Placed, Slot, Turn, recorded_stage},
    transport::NetworkActivity,
    world::World,
};
use crate::phases::{self, opening};
use crate::property::{self, landlords};
use crate::routing::railway::{self, RailStage};
use crate::trade::{Markets, provision::provision};
use anyhow::Result;
use bad_econ_core::schedule::{HostStage, Schedule};
use bad_econ_domain::{Phase, Scenario, calendar::Weather};

pub const RESET_DAILY: &str = "reset_daily_columns";

pub struct EconomyRuntime {
    pub network_activity: NetworkActivity,
}

type EconomyTurn<'a> = Turn<'a, EconomyRuntime>;

impl EconomyRuntime {
    pub fn schedule<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        Phase::ALL.into_iter().for_each(|phase| {
            schedule
                .stage("set_weather", recorded_stage(set_weather))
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
            .stage("produce_batches", phases::produce_batches)
            .within(Phase::Commitment, Slot::Close);
        Self::schedule_work(schedule, scenario);
        schedule
            .stage("provision_markets", recorded_stage(clear_provision_markets))
            .within(Phase::ProvisionPurchase, Slot::Main);
        news::schedule_news(schedule);
        schedule
            .stage("close_production", phases::close_production)
            .within(Phase::PhysicalClose, Slot::Main);
        crate::exports::schedule_exports(schedule);
        schedule
            .stage("build_property", property::build_property)
            .within(Phase::PhysicalClose, Slot::Main);
        Self::schedule_accounts(schedule, scenario);
        schedule
            .stage(
                "close_transport",
                world_stage(|world| railway::run(world, RailStage::Close)),
            )
            .within(Phase::Audit, Slot::Main);
    }

    fn schedule_opening<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage(
                "clear_feedback",
                world_stage(|world| feedback::clear(world)),
            )
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("settle_arrivals", opening::settle_arrivals)
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage(RESET_DAILY, world_stage(|world| world.reset()))
            .within(Phase::Opening, Slot::Main);
        schedule
            .stage("land_deliveries", opening::land_deliveries)
            .within(Phase::Opening, Slot::Main);
        property::schedule_regions(schedule, scenario);
    }

    fn schedule_proposal<C: Hosts<Self>>(schedule: &mut Schedule<C>) {
        schedule
            .stage("quote_transport", world_stage(railway::refresh_quotes))
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("quote_inputs", world_stage(quoting::requote_inputs))
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("survey_rivals", world_stage(survey_rivals))
            .within(Phase::Proposal, Slot::Main);
        schedule
            .stage("plan_production", phases::plan_production)
            .within(Phase::Proposal, Slot::Main);
    }

    fn schedule_work<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage("pay_wages", recorded_stage(pay_wages))
            .within(Phase::WorkPayment, Slot::Main);
        crate::production::grist::schedule_grist(schedule);
        schedule
            .stage("finish_work", phases::finish_work)
            .within(Phase::WorkPayment, Slot::Main)
            .stage(
                "manage_firms",
                bad_econ_enterprise::management::manage_firms,
            )
            .within(Phase::WorkPayment, Slot::Main);
        scenario.config().rent.iter().for_each(|_| {
            schedule
                .stage("collect_firm_rent", phases::collect_firm_rent)
                .within(Phase::WorkPayment, Slot::Main);
        });
        bad_econ_agents::public::treasury::schedule_treasury(schedule);
        schedule
            .stage(
                "operate_transport",
                world_stage(|world| railway::run(world, RailStage::Infrastructure)),
            )
            .within(Phase::WorkPayment, Slot::Main);
        schedule
            .stage("report_wages", recorded_stage(report_market))
            .within(Phase::WorkPayment, Slot::Main);
    }

    fn schedule_accounts<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage("requote_inputs", world_stage(quoting::requote_inputs))
            .within(Phase::AccountsDecisions, Slot::Main);
        schedule
            .stage("update_accounts", phases::update_accounts)
            .within(Phase::AccountsDecisions, Slot::Main);
        property::enclosure::schedule_consolidation(schedule, scenario);
        landlords::schedule_settlement(schedule);
    }
}

fn world_stage<C: Hosted>(run: impl Fn(&World) + Send + Sync + 'static) -> HostStage<C> {
    HostStage::open(move |context: &mut C| {
        run(context.economy());
        Ok(())
    })
}

fn set_weather(turn: EconomyTurn<'_>) -> Result<()> {
    let heating = Weather::on_day(turn.world.clock.day).heating_units_per_person;
    if turn.world.config().heating_per_person != heating {
        turn.world
            .configure(|config| config.heating_per_person = heating);
    }
    Ok(())
}

fn clear_labor_market(turn: EconomyTurn<'_>) -> Result<()> {
    let markets = Markets::new(turn.world, turn.runtime);
    markets.hire(turn.trace, turn.evidence)?;
    markets.market_result(turn.evidence)
}

fn pay_wages(turn: EconomyTurn<'_>) -> Result<()> {
    Markets::new(turn.world, turn.runtime).pay_wages(turn.trace, turn.evidence)
}

fn report_market(turn: EconomyTurn<'_>) -> Result<()> {
    Markets::new(turn.world, turn.runtime).market_result(turn.evidence)
}

fn clear_provision_markets(turn: EconomyTurn<'_>) -> Result<()> {
    provision(&mut Markets::new(turn.world, turn.runtime), turn.evidence)
}
