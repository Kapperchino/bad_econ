use super::ActorDay;
use crate::*;
use bad_econ_core::{
    system,
    system::{Clock, Group, Res, ResMut, RowId},
    table::At,
};
use bad_econ_world::{
    configuration::PlanningTables,
    host::{Books, Control},
    tables::{Actor, EachGood, Firm, actor, firm},
};

#[system(over = Actor)]
#[access(
    reads(
        agreed_wage,
        dispute,
        employer_tactic,
        batch_crew,
        batch_work,
        basic_batch_crew,
        Actor::opening_minutes,
        Actor::premises_rent,
        installed_tools,
        reserved_plots,
        basic_first_input,
        basic_first_input_ticks,
        basic_second_input_ticks,
        basic_labor_minutes,
        basic_output_ticks,
        basic_second_input,
        Firm::brokerage,
        cash,
        crop_work,
        demand,
        enterprise_model,
        enterprise_status,
        farm_hectares,
        Actor::goods_transit,
        grain_quote,
        grain_reserve,
        grain_sales,
        harvest_year,
        harvested_this_year,
        installed_capital,
        inventory,
        mill_steam_access,
        occupied_plots,
        operating_reserve,
        pipeline,
        price,
        rail_built,
        rent_arrears,
        rental_income,
        replacement_cost,
        Firm::retail_cost,
        Firm::retail_demand,
        Firm::retail_rival,
        retail_margin,
        Firm::retail_position,
        Firm::retail_quote,
        sales,
        stock_coverage,
        workers_per_plot
    ),
    writes(
        plant_method,
        active_method,
        business_opening_cash,
        business_opening_rent,
        first_input,
        first_input_ticks,
        second_input_ticks,
        labor_minutes,
        output_ticks,
        pending_capacity,
        plan,
        Firm::retail_earmarked,
        second_input,
        slots,
        uncapped_wage,
        wage
    )
)]
pub fn plan_production(
    id: RowId,
    books: Books,
    mut tables: ResMut<PlanningTables>,
    mut control: Control,
    clock: Clock,
) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).plan_production(
        &mut tables.value.market,
        &mut control.words,
        &mut economy,
    );
}

#[system(over = Actor)]
#[access(
    reads(
        dispute,
        employer_tactic,
        batch_crew,
        Actor::eligible_workers,
        Actor::employed,
        Actor::medical_minutes,
        Actor::opening_minutes,
        Actor::public_pay,
        Actor::storage_space,
        Actor::storage_wanted,
        Actor::premises_rent,
        installed_tools,
        plant_method,
        active_method,
        basic_labor_minutes,
        basic_output_ticks,
        business_opening_cash,
        cash,
        demand,
        employer,
        enterprise_model,
        enterprise_status,
        expected_grain_sales,
        food_need,
        food_price,
        Actor::goods_transit,
        gross_income,
        heating_need,
        hours,
        investment_firm,
        labor_minutes,
        land_plots,
        living_members,
        nutrition_need,
        occupied_plots,
        opening_gross_income,
        operating_reserve,
        output_ticks,
        plan,
        property_region,
        rent_arrears,
        replacement_cost,
        reserved_plots,
        Firm::retail_cost,
        Firm::retail_demand,
        Firm::retail_rival,
        retail_margin,
        slots,
        stock_coverage,
        wage,
        workers_per_plot
    ),
    writes(
        baking_remainder,
        batch_work,
        business_revenue,
        cartage_minutes,
        construction_days_remaining,
        construction_remaining,
        crew_minutes,
        crop_work,
        finished_today,
        goods_used,
        grain_quote,
        grain_reserve,
        harvest_year,
        home_minutes,
        home_time,
        household_output,
        inventory,
        job,
        job_days_remaining,
        pending_capacity,
        pipeline,
        price,
        primary_retail_unfilled,
        Firm::prior_unfilled,
        produced,
        project_status,
        requested_plots,
        requested_work,
        retail_open,
        Firm::retail_orders,
        Firm::retail_quote,
        scale_remainder,
        time,
        unscaled_produced,
        used
    )
)]
pub fn finish_work(
    id: RowId,
    books: Books,
    tables: Res<MarketTables>,
    mut control: Control,
    clock: Clock,
) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).finish_work(tables.get(), &mut control.words, &mut economy);
}

#[system(over = Actor)]
#[access(
    reads(
        batch_crew,
        first_input,
        first_input_ticks,
        labor_minutes,
        opening_minutes,
        output_ticks,
        second_input,
        second_input_ticks
    ),
    writes(batch_work, batches_finished, goods_used, inventory, pipeline, used)
)]
pub fn produce_batches(id: RowId, books: Books, mut control: Control, clock: Clock) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).produce_batches(&mut control.words, &mut economy);
}

#[system(over = Actor)]
#[access(
    reads(
        active_method,
        batches_finished,
        cartage_income,
        cartage_minutes,
        eligible_workers,
        enterprise_model,
        farm_hectares,
        first_input,
        food_need,
        gross_income,
        heating_need,
        home_minutes,
        hours,
        first_input_ticks,
        medical_minutes,
        medical_officers,
        public_pay,
        second_input_ticks,
        living_members,
        nutrition_need,
        occupied_plots,
        opening_gross_income,
        plan,
        research_minutes,
        sales,
        second_input,
        slots
    ),
    writes(
        consumed,
        crop_work,
        fatigue,
        finished_today,
        goods_consumed,
        goods_used,
        harvest_year,
        harvested_this_year,
        heating_served,
        household_output,
        income_forecast,
        inventory,
        pipeline,
        produced,
        scale_remainder,
        shortage,
        unscaled_produced,
        used
    )
)]
pub fn close_production(id: RowId, books: Books, mut control: Control, clock: Clock) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).close_production(&mut control.words, &mut economy);
}

#[system(over = Actor)]
#[access(
    reads(
        agreed_wage,
        dispute,
        employer_tactic,
        batch_crew,
        Actor::batches_finished,
        Actor::medical_minutes,
        Actor::opening_minutes,
        Actor::premises_rent,
        installed_tools,
        plant_method,
        pending_capacity,
        reserved_plots,
        baking_remainder,
        basic_labor_minutes,
        basic_output_ticks,
        business_opening_rent,
        cartage_income,
        cartage_minutes,
        cash,
        construction_remaining,
        crew_minutes,
        crop_work,
        enterprise_model,
        finished_today,
        first_input,
        first_input_cost,
        food_need,
        food_price,
        Actor::goods_transit,
        grain_reserve,
        grain_sales,
        gross_income,
        hours,
        first_input_ticks,
        second_input_ticks,
        labor_minutes,
        land_plots,
        nutrition_need,
        opening_gross_income,
        outbound_freight,
        output_ticks,
        plan,
        primary_retail_unfilled,
        rail_revenue,
        rent_arrears,
        rental_income,
        replacement_cost,
        requested_work,
        Firm::retail_cost,
        Firm::retail_orders,
        Firm::retail_rival,
        Firm::retail_sold,
        sales,
        second_input,
        second_input_cost,
        slots,
        stock_coverage,
        unfilled,
        union_members,
        workers_per_plot,
        Actor::public_pay
    ),
    writes(
        Actor::maintenance_days,
        Actor::maintenance_work,
        Actor::storage_wanted,
        business_closing_cash,
        business_revenue,
        demand,
        enterprise_status,
        equipment_condition,
        expected_grain_sales,
        goods_used,
        grain_quote,
        grain_review_earnings,
        grain_review_minutes,
        grain_review_sales,
        idle_days,
        inventory,
        operating_reserve,
        price,
        price_quote,
        Firm::retail_demand,
        retail_margin,
        Firm::retail_position,
        Firm::retail_quote,
        safety_provision,
        uncapped_wage,
        used,
        wage
    )
)]
pub fn update_accounts(
    id: RowId,
    books: Books,
    tables: Res<MarketTables>,
    mut control: Control,
    clock: Clock,
) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).update_accounts(
        tables.get(),
        &mut control.words,
        &mut economy,
    );
}

#[system(over = Actor)]
#[access(
    reads(Actor::workers_per_plot, land_plots, landlord, living_members),
    writes(
        Actor::premises_rent,
        cash,
        enterprise_status,
        rent_arrears,
        rent_overdue_days,
        rent_pending,
        rent_treasury
    )
)]
pub fn collect_firm_rent(id: RowId, books: Books, mut control: Control) {
    let mut economy = EconomyView::of(&books);
    rent::collect(
        &mut economy,
        &mut control.words,
        id.row,
        rent::Tenants::Firms,
    );
}

#[system(over = Actor)]
#[access(
    reads(
        cartage_payable,
        enterprise_status,
        food_need,
        food_price,
        housing_available,
        land_plots,
        landlord,
        living_members,
        nutrition_need,
        price
    ),
    writes(cash, housing_status, rent_arrears, rent_pending, rent_treasury)
)]
pub fn collect_household_rent(id: RowId, books: Books, mut control: Control) {
    let mut economy = EconomyView::of(&books);
    rent::collect(
        &mut economy,
        &mut control.words,
        id.row,
        rent::Tenants::Households,
    );
}

#[system(over = Firm, per = EachGood, lanes = Plane)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::grain_quote,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::price,
        Actor::sales,
        retail_demand,
        retail_quote
    ),
    writes(retail_rival)
)]
pub fn survey_rivals(
    id: RowId,
    good: At<EachGood>,
    books: Books,
    tables: Res<PlanningTables>,
    clock: Clock,
    group: Group,
) {
    let firm = books.firm(id.row);
    if firm >= books.config.first_firm {
        let mut economy = EconomyView::of(&books);
        market::distribution::survey_rivals(
            &mut economy,
            &tables.get().market,
            firm,
            good.index() + 1,
            clock.day(),
            &group,
        );
    }
}
