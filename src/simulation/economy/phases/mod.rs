pub(in crate::simulation) mod opening;
pub(in crate::simulation) mod production_profile;
#[cfg(test)]
pub(in crate::simulation) mod reference;

use crate::domain::{Economy, codes::word_codes};
use crate::simulation::economy::*;
use crate::simulation::storage::{codes::CodeExpand, rows::RecordViewMut};
use production_profile::ProducerPlanRecord;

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
    pub(in crate::simulation::economy) fn is_trading_firm(&self) -> bool {
        !self.is_household()
            && self.is_not(comptime!(ActorKind::Firm(Good::Housing)))
            && self.is_not(comptime!(ActorKind::Firm(Good::Railway)))
    }
}

#[derive(CubeType)]
struct ProducerShifts {
    capacity: u32,
    demand: Ticks,
    funded: Ticks,
    with_inputs: Ticks,
    stocked: Ticks,
    payroll_cash: Ticks,
    shift_payroll: u32,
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
        proposals: &mut Words,
        #[comptime] phase: Phase,
        #[comptime] metrics: Feature,
    ) {
        if self.actor < economy.ledger.config.actors {
            match comptime!(phase) {
                Phase::Proposal => {
                    self.plan_production(tables, control, economy, proposals, metrics)
                }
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
        proposals: &mut Words,
        #[comptime] metrics: Feature,
    ) {
        let id = self.actor;
        let day = self.day;
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        let previous_plan = economy.ledger.number(Field::Plan, id);
        let previous_vacancies = economy.ledger.number(Field::Slots, id);
        if comptime!(metrics == Feature::Enabled) && id >= config.first_firm {
            let at = (id - config.first_firm) as usize * comptime!(ProducerPlanRecord::WORDS);
            for word in 0..comptime!(ProducerPlanRecord::WORDS) {
                proposals.set((at + word) as u32, 0);
            }
        }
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
            } else if comptime!(config.home_mode == Feature::Enabled) {
                enterprises::FirmPolicy::new(id).select_method(control, economy);
            }
            let planned = if pricing::merchant(&economy.ledger, id) {
                market::distribution::plan_shifts(tables, economy, control, id, day)
            } else {
                let plan = self.producer_shifts(control, economy);
                if comptime!(metrics == Feature::Enabled) {
                    self.record_producer_plan(&*economy, proposals, &plan);
                }
                plan.stocked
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
            kind.output(),
            day,
            previous_plan,
            previous_vacancies,
        );
    }

    fn producer_shifts(
        &self,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
    ) -> ProducerShifts {
        let id = self.actor;
        let day = self.day;
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        employment::post_wage(&mut economy.ledger, control, id);
        let mut demand = economy.ledger.value(Field::Demand, id);
        if kind.bits() <= good_word(Good::Bread) {
            demand = farming::production_target(control, demand);
        }
        let mut desired = proposed_starts(
            KernelStarts {
                coverage: u32::cast_from(config.coverage),
                demand,
                finished: economy
                    .ledger
                    .good_value(GoodAccount::Inventory, kind.output(), id),
                pipeline: economy.ledger.value(Field::Pipeline, id),
            },
            control,
        );
        if kind.produces(Good::Construction) {
            desired = demand;
        }
        if farming::FarmSite::new(id, kind.output()).is_farm(&economy.ledger) {
            desired = farming::FarmPlan::new(
                &economy.ledger,
                farming::FarmSite::new(id, kind.output()),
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
            maximum(quotient, trial_packet(&economy.ledger, id, kind.output())),
            ticks(capacity, 0u32),
        );
        let before_inputs = planned;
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
            farming::FarmSite::new(id, kind.output()),
            day,
        )
        .funded_shifts(control, &budget);
        ProducerShifts {
            capacity,
            demand: before_inputs,
            funded: minimum(before_inputs, funded),
            with_inputs: planned,
            stocked: minimum(planned, funded),
            payroll_cash: budget.cash,
            shift_payroll: budget.pay,
        }
    }

    fn record_producer_plan(
        &self,
        economy: &EconomyView<'_>,
        proposals: &mut Words,
        plan: &ProducerShifts,
    ) {
        let id = self.actor;
        let ledger = &economy.ledger;
        let status = ledger.code::<EnterpriseState>(id);
        let output = ledger.number(Field::OutputTicks, id);
        let start = (id - ledger.config.first_firm) as usize * comptime!(ProducerPlanRecord::WORDS);
        let mut record = RecordViewMut::at(proposals, start);
        if status.is(EnterpriseState::Operating) {
            let lost = times(minus(plan.funded, plan.stocked), output).value;
            record.set_amount(ProducerPlanRecord::INPUT_LOSS, lost);
        }
        if economy.actors.kind(id).produces(Good::Bread) {
            record.set_number(ProducerPlanRecord::BAKERY_STATUS, status.bits() + 1);
            record.set_number(ProducerPlanRecord::OUTPUT_PER_SHIFT, output);
            record.set_number(ProducerPlanRecord::CAPACITY_SHIFTS, plan.capacity);
            record.set_number(
                ProducerPlanRecord::DEMAND_SHIFTS,
                plan.demand.extract(LOW_WORD),
            );
            record.set_number(
                ProducerPlanRecord::FUNDED_SHIFTS,
                plan.funded.extract(LOW_WORD),
            );
            record.set_number(
                ProducerPlanRecord::INPUT_SHIFTS,
                plan.with_inputs.extract(LOW_WORD),
            );
            record.set_number(
                ProducerPlanRecord::STOCKED_SHIFTS,
                plan.stocked.extract(LOW_WORD),
            );
            record.set_number(ProducerPlanRecord::SHIFT_PAYROLL, plan.shift_payroll);
            record.set_number(
                ProducerPlanRecord::ACTIVE_METHOD,
                ledger.number(Field::ActiveMethod, id),
            );
            record.set_number(
                ProducerPlanRecord::EQUIPPED,
                u32::cast_from(
                    !equal(ledger.value(Field::Tools, id), zero())
                        || ledger.number(Field::InstalledCapital, id) > 0,
                ),
            );
            record.set_amount(
                ProducerPlanRecord::FLOUR_STOCK,
                ledger.value(Field::Flour, id),
            );
            record.set_amount(
                ProducerPlanRecord::FLOUR_TRANSIT,
                ledger.value_at(fixed_good_column(GoodAccount::Transit, Good::Flour), id),
            );
            record.set_amount(
                ProducerPlanRecord::OPENING_CASH,
                ledger.value(Field::BusinessOpeningCash, id),
            );
            record.set_amount(ProducerPlanRecord::CASH_AFTER_RENT, plan.payroll_cash);
        }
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
            farming::FarmSite::new(id, kind.output()).offer_wheat(
                &mut economy.ledger,
                control,
                day,
            );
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
            && comptime!(config.home_mode == Feature::Enabled)
            && economy.ledger.number(Field::LivingMembers, id) > 0
        {
            enterprises::expand(tables, economy, control, id);
            let has_kitchen = food::HomeKitchen::available(&economy.ledger, id);
            let mut farm = household_production::HouseholdFarm::new(&mut economy.ledger, id, day);
            farm.open_grain_quote();
            if has_kitchen {
                farm.produce(control);
                farm.reserve_grain(control);
            } else {
                economy.ledger.set(Field::GrainReserve, id, zero());
            }
        }
    }

    #[allow(
        clippy::manual_is_multiple_of,
        reason = "CubeCL supports integer remainder"
    )]
    fn close_production(&self, control: &mut [u32], economy: &mut EconomyView<'_>) {
        let id = self.actor;
        let day = self.day;
        let config = economy.ledger.config;
        let kind = economy.actors.kind(id);
        match kind.bits() {
            ActorKind::HOUSEHOLD_WORD => {
                let paid = household_production::PaidWork::load(&economy.ledger, control, id);
                let prior_income = economy.ledger.value(Field::IncomeForecast, id);
                let income = KernelObservation {
                    kind: comptime!(ObservationKind::Observed as u32),
                    value: times(paid.earnings, POLICY_SCALE).record(control),
                }
                .blend(prior_income, POLICY_SCALE / 30, control);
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
                            && ((day + id) % max(interval, 1) == 0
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
                let shortage =
                    economy.ledger.number(Field::FoodNeed, id) - consumed.extract(LOW_WORD);
                economy.ledger.set_number(Field::Shortage, id, shortage);
                let previous_fatigue = economy.ledger.number(Field::Fatigue, id);
                let mut fatigue = min(previous_fatigue + config.work_fatigue, POLICY_SCALE);
                let work = paid.minutes;
                if work == 0 {
                    fatigue = max(previous_fatigue, config.rest_recovery) - config.rest_recovery;
                }
                let workers = match comptime!(config.cohorts) {
                    Feature::Enabled => max(economy.ledger.number(Field::EligibleWorkers, id), 1),
                    Feature::Disabled => 1u32,
                };
                let home = economy.ledger.number(Field::HomeMinutes, id);
                let research = economy.ledger.number(Field::ResearchMinutes, id);
                let exertion = match comptime!(config.cohorts) {
                    Feature::Enabled => (work + home + research) / workers,
                    Feature::Disabled => work + research,
                };
                match comptime!((config.household_policy, config.cohorts)) {
                    (Feature::Enabled, _) => {
                        fatigue = KernelFatigue {
                            fatigue: previous_fatigue,
                            response: config.fatigue_response,
                            exertion_minutes: exertion,
                            rest_minutes: config.rest_minutes,
                        }
                        .next_fatigue();
                    }
                    (Feature::Disabled, Feature::Enabled) => {
                        let tired = previous_fatigue + exertion * config.work_fatigue / 480;
                        fatigue = min(
                            max(tired, config.rest_recovery) - config.rest_recovery,
                            POLICY_SCALE,
                        );
                    }
                    (Feature::Disabled, Feature::Disabled) => {}
                }
                economy.ledger.set_number(Field::Fatigue, id, fatigue);
            }
            self::CONSTRUCTION_KIND => {
                self.close_construction(control, &mut economy.ledger);
            }
            _ => {
                let completed = economy.ledger.value(Field::Pipeline, id);
                let mut farm = farming::FarmProduction::new(
                    &mut economy.ledger,
                    farming::FarmSite::new(id, kind.output()),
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
                    kind.output(),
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
        if kind.is_household() && comptime!(config.home_mode == Feature::Enabled) {
            enterprises::household_quote(&mut economy.ledger, control, id);
            household_production::HouseholdFarm::new(&mut economy.ledger, id, day)
                .close_grain_sales(control);
        }
        let firm = enterprises::FirmPolicy::new(id);
        if kind.produces(Good::Railway) {
            firm.reserve_operating_costs(tables, control, economy);
            employment::adjust_wage(&mut economy.ledger, control, id, kind.output(), day, zero());
            if comptime!(config.home_mode == Feature::Enabled) {
                firm.advance_lifecycle(tables, control, economy, day);
            }
        }
        if kind.is_trading_firm() {
            if comptime!(config.home_mode == Feature::Enabled) {
                let packets = economy.ledger.number(Field::Plan, id)
                    - economy.ledger.number(Field::Slots, id);
                firm.maintain(control, &mut economy.ledger, packets);
            }
            if comptime!(config.home_mode == Feature::Enabled)
                || pricing::merchant(&economy.ledger, id)
            {
                firm.advance_lifecycle(tables, control, economy, day);
            }
            let old = economy.ledger.value(Field::Demand, id);
            let orders = pricing::ProductOrders::load(&economy.ledger, control, id, kind.output());
            let observed = KernelObservation {
                kind: comptime!(ObservationKind::Observed as u32),
                value: orders.requested,
            }
            .blend(old, config.forecast_weight, control);
            let unsold = positive(
                economy.ledger.value_at(kind.output(), id),
                economy.ledger.value(Field::FinishedToday, id),
            );
            let sold_out =
                kind.output() != comptime!(Good::Construction as u32) && equal(unsold, zero());
            let demand = select(sold_out, maximum(old, observed), observed);
            economy.ledger.set(Field::Demand, id, demand);
            let pricing = pricing::FirmPricing::new(id, kind.output());
            let target = pricing.inventory_target(control, &*economy, demand, day);
            let stock = economy
                .ledger
                .good_value(GoodAccount::Inventory, kind.output(), id);
            let mut excess = positive(stock, target);
            let mut unfilled = orders.unfilled;
            if comptime!(
                config.economy == Economy::Industrial && config.home_mode == Feature::Enabled
            ) && config.home.harvest_days < 365
                && kind.produces(Good::Grain)
                && farming::FarmSite::new(id, kind.output()).is_farm(&economy.ledger)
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
                kind.output(),
                day,
                positive(stock, target),
            );
        }
    }
}
