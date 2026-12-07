pub(crate) mod opening;

use crate::domain::{Economy, codes::word_codes};
use crate::simulation::economy::*;
use crate::simulation::storage::codes::CodeExpand;

const CONSTRUCTION_KIND: u32 = Good::Construction as u32;

word_codes! {
    #[derive(Clone, Copy)]
    enum RevenueSource {
        Sales = 0,
        Rentals = 1 => RENTALS_WORD,
        Railway = 2 => RAILWAY_WORD,
        Merchant = 3 => MERCHANT_WORD,
    }
}

#[cube]
impl Code<ActorKind> {
    pub(crate) fn is_trading_firm(&self) -> bool {
        !self.is_household()
            && self.is_not(comptime!(ActorKind::Firm(Good::Housing)))
            && self.is_not(comptime!(ActorKind::Firm(Good::Railway)))
    }

    fn produces_staple(&self) -> bool {
        self.produces(Good::Grain) || self.produces(Good::Flour) || self.produces(Good::Bread)
    }
}

#[derive(CubeType)]
pub(super) struct ActorDay {
    actor: u32,
    day: u32,
}

#[cube]
impl ActorDay {
    pub(super) fn new(actor: u32, day: u32) -> Self {
        ActorDay { actor, day }
    }

    pub(super) fn advance(
        &self,
        tables: &mut MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        stores: &Words,
        #[comptime] phase: Phase,
    ) {
        if self.actor < economy.ledger.config.actors {
            match comptime!(phase) {
                Phase::Proposal => self.plan_production(tables, control, economy),
                Phase::WorkPayment => self.finish_work(tables, control, economy, stores),
                Phase::PhysicalClose => self.close_production(control, economy),
                Phase::AccountsDecisions => self.update_accounts(tables, control, economy),
                _ => {}
            }
        }
    }

    fn plan_production(
        &self,
        tables: &mut MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
    ) {
        let id = self.actor;
        let day = self.day;
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        let previous_plan = economy.ledger.number(Field::Plan, id);
        let previous_vacancies = economy.ledger.number(Field::Slots, id);
        if !kind.is_household() {
            let cash = economy.ledger.value(Field::Cash, id);
            let rent = economy.ledger.value(Field::RentalIncome, id);
            economy.ledger.set(Field::BusinessOpeningCash, id, cash);
            economy.ledger.set(Field::BusinessOpeningRent, id, rent);
        }
        if kind.produces(Good::Railway) {
            employment::post_wage(&mut economy.ledger, control, id);
            railway::offer_crew_jobs(economy, control, id);
        }
        if kind.is_trading_firm() {
            if milling::historical(&*economy, id) {
                milling::select_method(economy, id, day);
            } else if comptime!(config.home_production == HomeProduction::Available) {
                enterprises::FirmPolicy::new(id).select_method(control, economy);
            }
            let planned = if pricing::merchant(&economy.ledger, id) {
                market::distribution::plan_shifts(tables, economy, control, id, day)
            } else {
                self.producer_shifts(control, economy)
            };
            let status = economy.ledger.code::<EnterpriseState>(id);
            let planned = select(status.is(EnterpriseState::Operating), planned, zero());
            economy.ledger.set(Field::Slots, id, planned);
            economy.ledger.set(Field::Plan, id, planned);
        }
        employment::bid_for_vacancies(
            &mut economy.ledger,
            control,
            id,
            kind.bits(),
            day,
            previous_plan,
            previous_vacancies,
        );
    }

    fn producer_shifts(&self, control: &mut [u32], economy: &mut EconomyView<'_>) -> Ticks {
        let id = self.actor;
        let day = self.day;
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        employment::post_wage(&mut economy.ledger, control, id);
        let mut demand = economy.ledger.value(Field::Demand, id);
        if kind.produces_staple() {
            demand = farming::production_target(control, demand);
        }
        let mut desired = proposed_starts(
            KernelStarts {
                coverage: u32::cast_from(config.coverage),
                demand,
                finished: economy
                    .ledger
                    .good_value(GoodAccount::Inventory, kind.bits(), id),
                pipeline: economy.ledger.value(Field::Pipeline, id),
            },
            control,
        );
        if kind.produces(Good::Construction) {
            desired = demand;
        }
        if farming::FarmSite::new(id, kind.bits()).is_farm(&economy.ledger) {
            desired = farming::FarmPlan::new(
                &economy.ledger,
                farming::FarmSite::new(id, kind.bits()),
                day,
            )
            .starts(control);
        }
        let quotient = divide_up(
            desired,
            economy.ledger.number(Field::OutputTicks, id),
            control,
        );
        let capacity = milling::shift_limit(&*economy, id, day);
        let mut planned = minimum(
            maximum(quotient, trial_packet(&economy.ledger, id, kind.bits())),
            ticks(capacity, 0u32),
        );
        for input in 0u32..2 {
            let good = economy
                .ledger
                .number_at(field_word(Field::FirstInput) + input, id);
            if good > 0 {
                planned = minimum(
                    planned,
                    divide(
                        economy.ledger.good_value(GoodAccount::Inventory, good, id),
                        economy.ledger.number(Field::InputTicks, id),
                    ),
                );
            }
        }
        let budget = employment::ShiftBudget::new(&economy.ledger, control, id);
        let funded = farming::FarmPlan::new(
            &economy.ledger,
            farming::FarmSite::new(id, kind.bits()),
            day,
        )
        .funded_shifts(control, &budget);
        minimum(planned, funded)
    }

    fn finish_work(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        stores: &Words,
    ) {
        let id = self.actor;
        let day = self.day;
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        economy.ledger.set_number(Field::CartageMinutes, id, 0);
        if kind.produces(Good::Railway) {
            let crew =
                economy.ledger.number(Field::Plan, id) - economy.ledger.number(Field::Slots, id);
            let shift = economy.ledger.number(Field::LaborMinutes, id);
            economy
                .ledger
                .set_number(Field::CartageCapacity, id, crew * shift);
            economy.ledger.set_number(Field::Pipeline, id, 0);
        }
        if kind.is_household() {
            employment::finish_day(economy, control, id);
        }
        if kind.produces(Good::Grain) {
            farming::FarmSite::new(id, kind.bits()).offer_wheat(&mut economy.ledger, control, day);
        }
        if pricing::merchant(&economy.ledger, id) {
            market::distribution::open(tables, economy, stores, control, id);
            let services = economy.ledger.value(Field::Pipeline, id);
            let services = property::PropertySite::new(id).scale_output(
                &mut economy.ledger,
                control,
                services,
            );
            economy.ledger.set(Field::RetailOpen, id, services);
            economy.ledger.set_number(Field::Pipeline, id, 0);
        }
        if kind.produces(Good::Construction) {
            let completed = economy.ledger.value(Field::Pipeline, id);
            let available = property::PropertySite::new(id).scale_output(
                &mut economy.ledger,
                control,
                completed,
            );
            economy.ledger.set(Field::Pipeline, id, available);
            economy
                .ledger
                .increase(control, Field::Produced, id, available);
            economy
                .ledger
                .increase(control, Field::UnscaledProduced, id, completed);
        }
        if kind.is_household()
            && comptime!(config.home_production == HomeProduction::Available)
            && economy.ledger.number(Field::LivingMembers, id) > 0
        {
            enterprises::expand(tables, economy, control, id);
            let has_kitchen = food::HomeKitchen::available(&economy.ledger, id);
            let mut farm = home_production::HouseholdFarm::new(&mut economy.ledger, id, day);
            farm.open_grain_quote();
            if has_kitchen {
                farm.produce(control);
                farm.reserve_grain(control);
            } else {
                economy.ledger.set(Field::GrainReserve, id, zero());
            }
        }
    }

    fn close_production(&self, control: &mut [u32], economy: &mut EconomyView<'_>) {
        let id = self.actor;
        let day = self.day;
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        match kind.bits() {
            ActorKind::HOUSEHOLD_WORD => {
                let paid = home_production::PaidWork::load(&economy.ledger, control, id);
                let prior_income = economy.ledger.value(Field::IncomeForecast, id);
                let income = blend(
                    prior_income,
                    times(paid.earnings, POLICY_SCALE).record(control),
                    POLICY_SCALE / REVIEW_DAYS,
                    control,
                );
                economy.ledger.set(Field::IncomeForecast, id, income);
                if config.heating_per_person > 0 {
                    consumption::HeatingDemand::new(&economy.ledger, id)
                        .serve(&mut economy.ledger, control);
                }
                let bread = economy.ledger.value(Field::Bread, id);
                let minimum_ration = economy.ledger.value(Field::NutritionNeed, id);
                let reserve =
                    food::HouseholdRation::new(&economy.ledger, id).consumption_reserve(config);
                let available = maximum(minimum_ration, positive(bread, reserve));
                let consumed = minimum(
                    minimum(bread, available),
                    economy.ledger.value(Field::FoodNeed, id),
                );
                let remaining = minus(economy.ledger.value(Field::Bread, id), consumed);
                economy.ledger.set(Field::Bread, id, remaining);
                economy
                    .ledger
                    .increase(control, Field::Consumed, id, consumed);
                economy.ledger.increase_good(
                    control,
                    GoodAccount::Consumption,
                    good_word(Good::Bread),
                    id,
                    consumed,
                );
                if comptime!(config.economy == Economy::Industrial) {
                    for offset in 0..Good::COUNT {
                        let interval = config.market_table.get(offset as u32);
                        if interval > 1
                            && ((day + id).is_multiple_of(max(interval, 1))
                                || consumption::scaled_luxury(config, offset as u32 + 1))
                            && economy.ledger.number(Field::LivingMembers, id) > 0
                        {
                            let good = offset as u32 + 1;
                            let stock = economy.ledger.good_value(GoodAccount::Inventory, good, id);
                            let members = consumption::consumers(&economy.ledger, id);
                            let used =
                                consumption::durable_use(config, members, stock, good, day + id);
                            economy.ledger.consume_final(control, good, id, stock, used);
                        }
                    }
                }
                let shortage = minus(economy.ledger.value(Field::FoodNeed, id), consumed);
                economy.ledger.set(Field::Shortage, id, shortage);
                let previous_fatigue = economy.ledger.number(Field::Fatigue, id);
                let work = paid.minutes;
                let workers = match comptime!(config.household_members) {
                    HouseholdMembers::Multiple => {
                        max(economy.ledger.number(Field::EligibleWorkers, id), 1)
                    }
                    HouseholdMembers::Single => 1u32,
                };
                let home = economy.ledger.number(Field::HomeMinutes, id);
                let research = economy.ledger.number(Field::ResearchMinutes, id);
                let exertion = match comptime!(config.household_members) {
                    HouseholdMembers::Multiple => (work + home + research) / workers,
                    HouseholdMembers::Single => work + research,
                };
                let fatigue = config.fatigue.next(previous_fatigue, work, exertion);
                economy.ledger.set_number(Field::Fatigue, id, fatigue);
            }
            self::CONSTRUCTION_KIND => {
                self.close_construction(control, &mut economy.ledger);
            }
            _ => {
                let completed = economy.ledger.value(Field::Pipeline, id);
                let mut farm = farming::FarmProduction::new(
                    &mut economy.ledger,
                    farming::FarmSite::new(id, kind.bits()),
                    day,
                );
                let output = farm.finish(control, completed);
                economy
                    .ledger
                    .set(Field::FinishedToday, id, output.finished);
                economy
                    .ledger
                    .increase(control, Field::UnscaledProduced, id, output.unscaled);
                economy.ledger.increase_good(
                    control,
                    GoodAccount::Inventory,
                    kind.bits(),
                    id,
                    output.finished,
                );
                economy
                    .ledger
                    .increase(control, Field::Produced, id, output.finished);
                economy.ledger.set_number(Field::Pipeline, id, 0u32);
            }
        }
    }

    fn close_construction(&self, control: &mut [u32], ledger: &mut Ledger<'_>) {
        let id = self.actor;
        let unused = ledger.value(Field::Pipeline, id);
        if !equal(unused, zero()) {
            let shifts = ledger.number(Field::Plan, id) - ledger.number(Field::Slots, id);
            let reserved = shifts * ledger.number(Field::InputTicks, id);
            let available = plus(unused, ledger.value(Field::Sales, id)).record(control);
            let refund = ratio(unused, reserved, available.extract(LOW_WORD)).record(control);
            for input in 0u32..2u32 {
                let good = ledger.number_at(field_word(Field::FirstInput) + input, id);
                if good > 0 {
                    ledger.return_input(control, good, id, refund);
                }
            }
            ledger.increase_good(
                control,
                GoodAccount::Consumption,
                good_word(Good::Construction),
                id,
                unused,
            );
        }
        ledger.set(Field::Pipeline, id, zero());
    }

    fn update_accounts(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
    ) {
        let id = self.actor;
        let day = self.day;
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        if !kind.is_household() {
            let business = code_word::<RevenueSource>(RevenueSource::Rentals)
                * u32::cast_from(kind.produces(Good::Housing))
                + code_word::<RevenueSource>(RevenueSource::Railway)
                    * u32::cast_from(kind.produces(Good::Railway));
            let source = Code::<RevenueSource>::select(
                pricing::merchant(&economy.ledger, id),
                Code::<RevenueSource>::of(RevenueSource::Merchant),
                Code::<RevenueSource>::load(business),
            );
            let revenue = match source.bits() {
                RevenueSource::MERCHANT_WORD => economy.ledger.value(Field::BusinessRevenue, id),
                RevenueSource::RAILWAY_WORD => zero(),
                RevenueSource::RENTALS_WORD => minus(
                    economy.ledger.value(Field::RentalIncome, id),
                    economy.ledger.value(Field::BusinessOpeningRent, id),
                ),
                _ => times(
                    economy.ledger.value(Field::Sales, id),
                    economy.ledger.number(Field::Price, id),
                )
                .record(control),
            };
            let cash = economy.ledger.value(Field::Cash, id);
            economy.ledger.set(Field::BusinessClosingCash, id, cash);
            let rail_revenue = economy.ledger.value(Field::RailRevenue, id);
            let cartage_revenue = economy.ledger.value(Field::CartageIncome, id);
            economy.ledger.set(
                Field::BusinessRevenue,
                id,
                plus(plus(revenue, rail_revenue).record(control), cartage_revenue).record(control),
            );
        }
        if kind.is_household() && comptime!(config.home_production == HomeProduction::Available) {
            home_production::adjust_bread_quote(&mut economy.ledger, control, id);
            home_production::HouseholdFarm::new(&mut economy.ledger, id, day)
                .close_grain_sales(control);
        }
        let firm = enterprises::FirmPolicy::new(id);
        if kind.produces(Good::Railway) {
            firm.reserve_operating_costs(tables, control, economy);
            employment::adjust_wage(&mut economy.ledger, control, id, kind.bits(), day, zero());
            if comptime!(config.home_production == HomeProduction::Available) {
                firm.advance_lifecycle(tables, control, economy, day);
            }
        }
        if kind.is_trading_firm() {
            if comptime!(config.home_production == HomeProduction::Available) {
                let packets = economy.ledger.number(Field::Plan, id)
                    - economy.ledger.number(Field::Slots, id);
                firm.maintain(control, &mut economy.ledger, packets);
            }
            if comptime!(config.home_production == HomeProduction::Available)
                || pricing::merchant(&economy.ledger, id)
            {
                firm.advance_lifecycle(tables, control, economy, day);
            }
            let old = economy.ledger.value(Field::Demand, id);
            let orders = pricing::ProductOrders::load(&economy.ledger, control, id, kind.bits());
            let observed = blend(old, orders.requested, config.forecast_weight, control);
            let unsold = positive(
                economy.ledger.value_at(kind.bits(), id),
                economy.ledger.value(Field::FinishedToday, id),
            );
            let sold_out =
                kind.bits() != comptime!(Good::Construction as u32) && equal(unsold, zero());
            let demand = select(sold_out, maximum(old, observed), observed);
            economy.ledger.set(Field::Demand, id, demand);
            let pricing = pricing::FirmPricing::new(id, kind.bits());
            let target = pricing.inventory_target(control, &*economy, demand, day);
            let stock = economy
                .ledger
                .good_value(GoodAccount::Inventory, kind.bits(), id);
            let mut excess = positive(stock, target);
            let mut unfilled = orders.unfilled;
            if comptime!(
                config.economy == Economy::Industrial
                    && config.home_production == HomeProduction::Available
            ) && config.home.seasonal()
                && kind.produces(Good::Grain)
                && farming::FarmSite::new(id, kind.bits()).is_farm(&economy.ledger)
            {
                let days = farming::CropCalendar::new(config).on(day).days_to_harvest();
                let shortage = divide(positive(target, stock), days);
                excess = divide(excess, days);
                unfilled = maximum(unfilled, shortage);
            }
            let positive_sign = !lt(unfilled, excess);
            let magnitude = select(
                positive_sign,
                minus(unfilled, excess),
                minus(excess, unfilled),
            );
            let denominator = maximum(demand, ticks(1, 0));
            let scaled =
                fraction_index(magnitude, denominator) * config.price_response / POLICY_SCALE;
            let table_index = select(
                positive_sign,
                PRICE_INDEX_LIMIT + scaled,
                PRICE_INDEX_LIMIT - scaled,
            );
            pricing.reprice(
                tables,
                control,
                &mut economy.ledger,
                excess,
                &orders,
                tables.price_table[table_index as usize],
            );
            if pricing::merchant(&economy.ledger, id) {
                market::distribution::close(tables, economy, control, id, day);
            }
            firm.reserve_operating_costs(tables, control, economy);

            employment::adjust_wage(
                &mut economy.ledger,
                control,
                id,
                kind.bits(),
                day,
                positive(stock, target),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Experiment, Scenario};
    use crate::simulation::{
        Simulation,
        system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
    };
    use crate::tests::support::device;
    use anyhow::Result;

    #[derive(CubeType, CubeLaunch)]
    struct CloseInput {
        state: Words,
        actors: ActorTable,
        config: EconomyConfig,
        control: Box<[u32]>,
    }

    struct CloseProbe;

    #[cube]
    impl Kernel for CloseProbe {
        type Input = CloseInput;

        fn execute(mut input: CloseInput, space: &Partitioning) {
            let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
            for group in space {
                for unit in &group {
                    if Members::of(space, &unit).item == 0 {
                        ActorDay::new(0, 0).close_production(&mut input.control, &mut economy);
                    }
                }
            }
        }
    }

    #[test]
    fn shortages_keep_the_high_word_of_food_need_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(4, 42, Experiment::Baseline)?;
        let need = (1u64 << 33) + 10;
        let mut initial = scenario.initial()?;
        initial.set(Field::FoodNeed, 0, need);
        let mut simulation = Simulation::from_state(scenario, initial, device(64)?)?;
        let before = simulation.download()?;
        let device = &simulation.device;
        CloseProbe::launch_tiled(device, Tiling::whole(ITEMS, 1, device.workgroup()), |_| {
            CloseInputLaunch {
                state: simulation.economy.state.buffer_arg(),
                actors: simulation.economy.actors.buffer_arg(),
                config: simulation.economy.config.launch(),
                control: simulation.economy.control.buffer_arg(),
            }
        });
        let closed = simulation.download()?;
        let consumed = closed.get(Field::Consumed, 0) - before.get(Field::Consumed, 0);
        assert_eq!(closed.get(Field::Shortage, 0), need - consumed);
        Ok(())
    }
}
