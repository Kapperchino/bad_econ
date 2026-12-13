use crate::host::TransitUnderflow;
use bad_econ_core::{
    Ticks,
    policy::{Conserved, Daily, Quantity, Reset},
    table,
    table::{ColumnId, ColumnMarker, Extents, Key, KeyCount, Table, TableLayout},
};
use bad_econ_domain::{
    Field, Good, GoodAccount, LayoutColumn, RetailAccount, RetailHistory, StateLayout, railway::RailCapacityField,
};
use cubecl::prelude::*;

const RING: &str = "ring";
const RAIL_BLOCKS: &str = "rail blocks";
const BROKERAGES: &str = "brokerages";

pub struct Cash;

impl Quantity for Cash {
    const NAME: &'static str = "cash";
}

pub struct EachGood;
pub struct RingSlot;
pub struct RailLedger;
pub struct RailBlock;
pub struct Brokerage;

impl Key for EachGood {
    const COUNT: KeyCount = KeyCount::Fixed(Good::COUNT as u32);
}

impl Key for RingSlot {
    const COUNT: KeyCount = KeyCount::Named(RING);
}

impl Key for RailLedger {
    const COUNT: KeyCount = KeyCount::Fixed(RailCapacityField::COUNT as u32);
}

impl Key for RailBlock {
    const COUNT: KeyCount = KeyCount::Named(RAIL_BLOCKS);
}

impl Key for Brokerage {
    const COUNT: KeyCount = KeyCount::Named(BROKERAGES);
}

#[table]
pub struct Actor {
    #[policy(Conserved<Cash>)]
    cash: Ticks,
    inventory: Indexed<EachGood, Ticks>,
    #[policy(Conserved<Cash>)]
    escrow: Ticks,
    slots: Ticks,
    wage: Ticks,
    price: Ticks,
    demand: Ticks,
    pipeline: Ticks,
    time: Ticks,
    fatigue: Ticks,
    #[policy(Reset<Daily>)]
    employer: Ticks,
    due: Ticks,
    #[policy(Reset<Daily>)]
    employed: Ticks,
    transit: Ticks,
    #[policy(Reset<Daily>)]
    sales: Ticks,
    #[policy(Reset<Daily>)]
    unfilled: Ticks,
    produced: Ticks,
    used: Ticks,
    consumed: Ticks,
    #[policy(Reset<Daily>)]
    shortage: Ticks,
    plan: Ticks,
    #[policy(Reset<Daily>)]
    purchased: Ticks,
    #[policy(Reset<Daily>)]
    hours: Ticks,
    gross_income: Ticks,
    #[policy(Conserved<Cash>)]
    payroll_reserve: Ticks,
    #[policy(Conserved<Cash>)]
    tax_treasury: Ticks,
    #[policy(Conserved<Cash>)]
    charge_treasury: Ticks,
    #[policy(Reset<Daily>)]
    research_minutes: Ticks,
    labor_minutes: Ticks,
    input_ticks: Ticks,
    output_ticks: Ticks,
    first_input: Ticks,
    second_input: Ticks,
    active_method: Ticks,
    food_need: Ticks,
    food_fraction: Ticks,
    living_members: Ticks,
    worker: Ticks,
    equipment_condition: Ticks,
    safety_provision: Ticks,
    #[policy(Reset<Daily>)]
    home_minutes: Ticks,
    land_plots: Ticks,
    crop_work: Ticks,
    harvest_year: Ticks,
    enterprise_status: Ticks,
    investment_good: Ticks,
    investment_firm: Ticks,
    construction_remaining: Ticks,
    idle_days: Ticks,
    installed_capital: Ticks,
    enterprise_model: Ticks,
    stock_coverage: Ticks,
    retail_margin: Ticks,
    replacement_cost: Ticks,
    retail_open: Ticks,
    split_person: Ticks,
    move_target: Ticks,
    move_due: Ticks,
    move_x: Ticks,
    move_y: Ticks,
    parent_household: Ticks,
    estate_settled: Ticks,
    basic_labor_minutes: Ticks,
    basic_input_ticks: Ticks,
    basic_output_ticks: Ticks,
    basic_first_input: Ticks,
    basic_second_input: Ticks,
    food_access: Ticks,
    home_time: Ticks,
    first_input_cost: Ticks,
    second_input_cost: Ticks,
    operating_reserve: Ticks,
    household_budget: Ticks,
    equity_invested: Ticks,
    previous_x: Ticks,
    previous_y: Ticks,
    pending_capacity: Ticks,
    job: Ticks,
    rent_treasury: Ticks,
    rent_arrears: Ticks,
    property_region: Ticks,
    property_use: Ticks,
    occupied_plots: Ticks,
    requested_plots: Ticks,
    reserved_plots: Ticks,
    displaced_plots: Ticks,
    project_status: Ticks,
    housing_status: Ticks,
    rent_overdue_days: Ticks,
    workers_per_plot: Ticks,
    unscaled_produced: Ticks,
    scale_remainder: Ticks,
    #[policy(Conserved<Cash>)]
    rent_pending: Ticks,
    landlord: Ticks,
    rental_income: Ticks,
    housing_available: Ticks,
    maintenance_days: Ticks,
    business_opening_cash: Ticks,
    business_closing_cash: Ticks,
    business_opening_rent: Ticks,
    business_revenue: Ticks,
    rail_built: Ticks,
    rail_operating: Ticks,
    freight_escrow: Ticks,
    rail_revenue: Ticks,
    rail_capacity: Ticks,
    heating_need: Ticks,
    heating_served: Ticks,
    nutrition_need: Ticks,
    milling_remainder: Ticks,
    baking_remainder: Ticks,
    farm_hectares: Ticks,
    harvested_this_year: Ticks,
    opening_gross_income: Ticks,
    price_quote: Ticks,
    income_forecast: Ticks,
    food_price: Ticks,
    job_days_remaining: Ticks,
    eligible_workers: Ticks,
    cohort_delegate: Ticks,
    infants: Ticks,
    children: Ticks,
    young_adults: Ticks,
    older_adults: Ticks,
    seniors: Ticks,
    cohort_births: Ticks,
    background_deaths: Ticks,
    occupational_deaths: Ticks,
    famine_deaths: Ticks,
    cold_deaths: Ticks,
    cohort_famine_exposure: Ticks,
    cohort_cold_exposure: Ticks,
    female_infants: Ticks,
    female_children: Ticks,
    female_young_adults: Ticks,
    female_older_adults: Ticks,
    female_seniors: Ticks,
    recovering_mothers: Ticks,
    grain_reserve: Ticks,
    grain_quote: Ticks,
    #[policy(Reset<Daily>)]
    grain_sales: Ticks,
    expected_grain_sales: Ticks,
    road_freight: Ticks,
    cartage_minutes: Ticks,
    #[policy(Reset<Daily>)]
    cartage_income: Ticks,
    cartage_payable: Ticks,
    crew_minutes: Ticks,
    maintenance_work: Ticks,
    construction_days_remaining: Ticks,
    grain_review_earnings: Ticks,
    grain_review_minutes: Ticks,
    grain_review_sales: Ticks,
    primary_retail_unfilled: Ticks,
    uncapped_wage: Ticks,
    finished_today: Ticks,
    #[policy(Conserved<Cash>)]
    delivery_escrow: Ticks,
    #[policy(Reset<Daily>)]
    outbound_freight: Ticks,
    mill_steam_access: Ticks,
    bread_shop: Ticks,
    rival_freight: Ticks,
    goods_used: Indexed<EachGood, Ticks>,
    #[underflow(TransitUnderflow)]
    goods_transit: Indexed<EachGood, Ticks>,
    goods_consumed: Indexed<EachGood, Ticks>,
    household_output: Indexed<EachGood, Ticks>,
    shipments: Indexed<(EachGood, RingSlot), Ticks>,
    awaiting_cartage: Indexed<(EachGood, RingSlot), Ticks>,
    rail_ledger: Indexed<(RailLedger, RailBlock), Ticks>,
    #[policy(Reset<Daily>)]
    retail_sold_final: Indexed<EachGood, Ticks>,
}

#[table]
pub struct Firm {
    brokerage: Indexed<Brokerage, Ticks>,
    retail_quote: Indexed<EachGood, Ticks>,
    retail_cost: Indexed<EachGood, Ticks>,
    retail_demand: Indexed<EachGood, Ticks>,
    retail_orders: Indexed<EachGood, Ticks>,
    #[policy(Reset<Daily>)]
    retail_sold: Indexed<EachGood, Ticks>,
    retail_rival: Indexed<EachGood, Ticks>,
    retail_position: Indexed<EachGood, Ticks>,
    retail_earmarked: Indexed<EachGood, Ticks>,
    #[policy(Reset<Daily>)]
    prior_sales: Ticks,
    prior_unfilled: Ticks,
    replacement_expense: Ticks,
}

fn brokerages(ring: usize, fields: usize) -> usize {
    (fields - StateLayout::ring_end_for(ring) - RetailAccount::FIELDS) % RailCapacityField::COUNT
}

pub fn firm_tail(layout: StateLayout) -> usize {
    layout.fields() - RetailAccount::FIELDS - brokerages(layout.ring(), layout.fields())
}

pub fn final_sales(layout: StateLayout) -> usize {
    layout
        .column(LayoutColumn::Retail {
            account: RetailAccount::SoldFinal,
            good: Good::ALL[0],
        })
        .get()
}

pub fn extents(ring: usize, fields: usize) -> Extents {
    let brokerages = brokerages(ring, fields);
    let tail = fields - StateLayout::ring_end_for(ring) - RetailAccount::FIELDS;
    Extents::default()
        .with(RING, ring as u32)
        .with(BROKERAGES, brokerages as u32)
        .with(
            RAIL_BLOCKS,
            ((tail - brokerages) / RailCapacityField::COUNT) as u32,
        )
}

pub fn actor_layout(layout: StateLayout) -> TableLayout {
    Actor::schema().layout(&extents(layout.ring(), layout.fields()))
}

pub fn firm_layout(layout: StateLayout) -> TableLayout {
    Firm::schema().layout(&extents(layout.ring(), layout.fields()))
}

pub fn field_column(field: Field) -> ColumnId {
    match field {
        Field::Grain
        | Field::Flour
        | Field::Bread
        | Field::Iron
        | Field::Coal
        | Field::Steel
        | Field::Flax
        | Field::Linen
        | Field::Cloth
        | Field::Clothes
        | Field::Wood
        | Field::Tools
        | Field::Furniture
        | Field::Cotton
        | Field::Dye
        | Field::Glass
        | Field::Construction
        | Field::Housing
        | Field::Locomotives
        | Field::Railway
        | Field::LuxuryClothes
        | Field::LuxuryFurniture => actor::inventory::ID,
        Field::Cash => actor::cash::ID,
        Field::Escrow => actor::escrow::ID,
        Field::Slots => actor::slots::ID,
        Field::Wage => actor::wage::ID,
        Field::Price => actor::price::ID,
        Field::Demand => actor::demand::ID,
        Field::Pipeline => actor::pipeline::ID,
        Field::Time => actor::time::ID,
        Field::Fatigue => actor::fatigue::ID,
        Field::Employer => actor::employer::ID,
        Field::Due => actor::due::ID,
        Field::Employed => actor::employed::ID,
        Field::Transit => actor::transit::ID,
        Field::Sales => actor::sales::ID,
        Field::Unfilled => actor::unfilled::ID,
        Field::Produced => actor::produced::ID,
        Field::Used => actor::used::ID,
        Field::Consumed => actor::consumed::ID,
        Field::Shortage => actor::shortage::ID,
        Field::Plan => actor::plan::ID,
        Field::Purchased => actor::purchased::ID,
        Field::Hours => actor::hours::ID,
        Field::GrossIncome => actor::gross_income::ID,
        Field::PayrollReserve => actor::payroll_reserve::ID,
        Field::TaxTreasury => actor::tax_treasury::ID,
        Field::ChargeTreasury => actor::charge_treasury::ID,
        Field::ResearchMinutes => actor::research_minutes::ID,
        Field::LaborMinutes => actor::labor_minutes::ID,
        Field::InputTicks => actor::input_ticks::ID,
        Field::OutputTicks => actor::output_ticks::ID,
        Field::FirstInput => actor::first_input::ID,
        Field::SecondInput => actor::second_input::ID,
        Field::ActiveMethod => actor::active_method::ID,
        Field::FoodNeed => actor::food_need::ID,
        Field::FoodFraction => actor::food_fraction::ID,
        Field::LivingMembers => actor::living_members::ID,
        Field::Worker => actor::worker::ID,
        Field::EquipmentCondition => actor::equipment_condition::ID,
        Field::SafetyProvision => actor::safety_provision::ID,
        Field::HomeMinutes => actor::home_minutes::ID,
        Field::LandPlots => actor::land_plots::ID,
        Field::CropWork => actor::crop_work::ID,
        Field::HarvestYear => actor::harvest_year::ID,
        Field::EnterpriseStatus => actor::enterprise_status::ID,
        Field::InvestmentGood => actor::investment_good::ID,
        Field::InvestmentFirm => actor::investment_firm::ID,
        Field::ConstructionRemaining => actor::construction_remaining::ID,
        Field::IdleDays => actor::idle_days::ID,
        Field::InstalledCapital => actor::installed_capital::ID,
        Field::EnterpriseModel => actor::enterprise_model::ID,
        Field::StockCoverage => actor::stock_coverage::ID,
        Field::RetailMargin => actor::retail_margin::ID,
        Field::ReplacementCost => actor::replacement_cost::ID,
        Field::RetailOpen => actor::retail_open::ID,
        Field::SplitPerson => actor::split_person::ID,
        Field::MoveTarget => actor::move_target::ID,
        Field::MoveDue => actor::move_due::ID,
        Field::MoveX => actor::move_x::ID,
        Field::MoveY => actor::move_y::ID,
        Field::ParentHousehold => actor::parent_household::ID,
        Field::EstateSettled => actor::estate_settled::ID,
        Field::BasicLaborMinutes => actor::basic_labor_minutes::ID,
        Field::BasicInputTicks => actor::basic_input_ticks::ID,
        Field::BasicOutputTicks => actor::basic_output_ticks::ID,
        Field::BasicFirstInput => actor::basic_first_input::ID,
        Field::BasicSecondInput => actor::basic_second_input::ID,
        Field::FoodAccess => actor::food_access::ID,
        Field::HomeTime => actor::home_time::ID,
        Field::FirstInputCost => actor::first_input_cost::ID,
        Field::SecondInputCost => actor::second_input_cost::ID,
        Field::OperatingReserve => actor::operating_reserve::ID,
        Field::HouseholdBudget => actor::household_budget::ID,
        Field::EquityInvested => actor::equity_invested::ID,
        Field::PreviousX => actor::previous_x::ID,
        Field::PreviousY => actor::previous_y::ID,
        Field::PendingCapacity => actor::pending_capacity::ID,
        Field::Job => actor::job::ID,
        Field::RentTreasury => actor::rent_treasury::ID,
        Field::RentArrears => actor::rent_arrears::ID,
        Field::PropertyRegion => actor::property_region::ID,
        Field::PropertyUse => actor::property_use::ID,
        Field::OccupiedPlots => actor::occupied_plots::ID,
        Field::RequestedPlots => actor::requested_plots::ID,
        Field::ReservedPlots => actor::reserved_plots::ID,
        Field::DisplacedPlots => actor::displaced_plots::ID,
        Field::ProjectStatus => actor::project_status::ID,
        Field::HousingStatus => actor::housing_status::ID,
        Field::RentOverdueDays => actor::rent_overdue_days::ID,
        Field::WorkersPerPlot => actor::workers_per_plot::ID,
        Field::UnscaledProduced => actor::unscaled_produced::ID,
        Field::ScaleRemainder => actor::scale_remainder::ID,
        Field::RentPending => actor::rent_pending::ID,
        Field::Landlord => actor::landlord::ID,
        Field::RentalIncome => actor::rental_income::ID,
        Field::HousingAvailable => actor::housing_available::ID,
        Field::MaintenanceDays => actor::maintenance_days::ID,
        Field::BusinessOpeningCash => actor::business_opening_cash::ID,
        Field::BusinessClosingCash => actor::business_closing_cash::ID,
        Field::BusinessOpeningRent => actor::business_opening_rent::ID,
        Field::BusinessRevenue => actor::business_revenue::ID,
        Field::RailBuilt => actor::rail_built::ID,
        Field::RailOperating => actor::rail_operating::ID,
        Field::FreightEscrow => actor::freight_escrow::ID,
        Field::RailRevenue => actor::rail_revenue::ID,
        Field::RailCapacity => actor::rail_capacity::ID,
        Field::HeatingNeed => actor::heating_need::ID,
        Field::HeatingServed => actor::heating_served::ID,
        Field::NutritionNeed => actor::nutrition_need::ID,
        Field::MillingRemainder => actor::milling_remainder::ID,
        Field::BakingRemainder => actor::baking_remainder::ID,
        Field::FarmHectares => actor::farm_hectares::ID,
        Field::HarvestedThisYear => actor::harvested_this_year::ID,
        Field::OpeningGrossIncome => actor::opening_gross_income::ID,
        Field::PriceQuote => actor::price_quote::ID,
        Field::IncomeForecast => actor::income_forecast::ID,
        Field::FoodPrice => actor::food_price::ID,
        Field::JobDaysRemaining => actor::job_days_remaining::ID,
        Field::EligibleWorkers => actor::eligible_workers::ID,
        Field::CohortDelegate => actor::cohort_delegate::ID,
        Field::Infants => actor::infants::ID,
        Field::Children => actor::children::ID,
        Field::YoungAdults => actor::young_adults::ID,
        Field::OlderAdults => actor::older_adults::ID,
        Field::Seniors => actor::seniors::ID,
        Field::CohortBirths => actor::cohort_births::ID,
        Field::BackgroundDeaths => actor::background_deaths::ID,
        Field::OccupationalDeaths => actor::occupational_deaths::ID,
        Field::FamineDeaths => actor::famine_deaths::ID,
        Field::ColdDeaths => actor::cold_deaths::ID,
        Field::CohortFamineExposure => actor::cohort_famine_exposure::ID,
        Field::CohortColdExposure => actor::cohort_cold_exposure::ID,
        Field::FemaleInfants => actor::female_infants::ID,
        Field::FemaleChildren => actor::female_children::ID,
        Field::FemaleYoungAdults => actor::female_young_adults::ID,
        Field::FemaleOlderAdults => actor::female_older_adults::ID,
        Field::FemaleSeniors => actor::female_seniors::ID,
        Field::RecoveringMothers => actor::recovering_mothers::ID,
        Field::GrainReserve => actor::grain_reserve::ID,
        Field::GrainQuote => actor::grain_quote::ID,
        Field::GrainSales => actor::grain_sales::ID,
        Field::ExpectedGrainSales => actor::expected_grain_sales::ID,
        Field::RoadFreight => actor::road_freight::ID,
        Field::CartageMinutes => actor::cartage_minutes::ID,
        Field::CartageIncome => actor::cartage_income::ID,
        Field::CartagePayable => actor::cartage_payable::ID,
        Field::CrewMinutes => actor::crew_minutes::ID,
        Field::MaintenanceWork => actor::maintenance_work::ID,
        Field::ConstructionDaysRemaining => actor::construction_days_remaining::ID,
        Field::GrainReviewEarnings => actor::grain_review_earnings::ID,
        Field::GrainReviewMinutes => actor::grain_review_minutes::ID,
        Field::GrainReviewSales => actor::grain_review_sales::ID,
        Field::PrimaryRetailUnfilled => actor::primary_retail_unfilled::ID,
        Field::UncappedWage => actor::uncapped_wage::ID,
        Field::FinishedToday => actor::finished_today::ID,
        Field::DeliveryEscrow => actor::delivery_escrow::ID,
        Field::OutboundFreight => actor::outbound_freight::ID,
        Field::MillSteamAccess => actor::mill_steam_access::ID,
        Field::BreadShop => actor::bread_shop::ID,
        Field::RivalFreight => actor::rival_freight::ID,
    }
}

pub fn account_column(account: GoodAccount) -> ColumnId {
    match account {
        GoodAccount::Inventory => actor::inventory::ID,
        GoodAccount::Used => actor::goods_used::ID,
        GoodAccount::Transit => actor::goods_transit::ID,
        GoodAccount::Consumption => actor::goods_consumed::ID,
        GoodAccount::HouseholdOutput => actor::household_output::ID,
    }
}

pub fn retail_column(account: RetailAccount) -> ColumnId {
    match account {
        RetailAccount::Quote => firm::retail_quote::ID,
        RetailAccount::Cost => firm::retail_cost::ID,
        RetailAccount::Demand => firm::retail_demand::ID,
        RetailAccount::Orders => firm::retail_orders::ID,
        RetailAccount::Sold => firm::retail_sold::ID,
        RetailAccount::SoldFinal => actor::retail_sold_final::ID,
        RetailAccount::Rival => firm::retail_rival::ID,
        RetailAccount::Position => firm::retail_position::ID,
        RetailAccount::Earmarked => firm::retail_earmarked::ID,
    }
}

pub fn history_column(history: RetailHistory) -> ColumnId {
    match history {
        RetailHistory::PriorSales => firm::prior_sales::ID,
        RetailHistory::PriorUnfilled => firm::prior_unfilled::ID,
        RetailHistory::ReplacementExpense => firm::replacement_expense::ID,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{LedgerShape, Segment};
    use bad_econ_core::table::TableName;
    use anyhow::Result;
    use bad_econ_core::table::Column;
    use bad_econ_domain::{
        CohortSizes, CommercialAccount, Economy, Experiment, LayoutColumn, Scenario,
        ScenarioConfig, StateColumn,
    };

    const FIELDS: [Field; 181] = [
        Field::Cash,
        Field::Grain,
        Field::Flour,
        Field::Bread,
        Field::Iron,
        Field::Coal,
        Field::Steel,
        Field::Flax,
        Field::Linen,
        Field::Cloth,
        Field::Clothes,
        Field::Wood,
        Field::Tools,
        Field::Furniture,
        Field::Cotton,
        Field::Dye,
        Field::Glass,
        Field::Construction,
        Field::Housing,
        Field::Locomotives,
        Field::Railway,
        Field::LuxuryClothes,
        Field::LuxuryFurniture,
        Field::Escrow,
        Field::Slots,
        Field::Wage,
        Field::Price,
        Field::Demand,
        Field::Pipeline,
        Field::Time,
        Field::Fatigue,
        Field::Employer,
        Field::Due,
        Field::Employed,
        Field::Transit,
        Field::Sales,
        Field::Unfilled,
        Field::Produced,
        Field::Used,
        Field::Consumed,
        Field::Shortage,
        Field::Plan,
        Field::Purchased,
        Field::Hours,
        Field::GrossIncome,
        Field::PayrollReserve,
        Field::TaxTreasury,
        Field::ChargeTreasury,
        Field::ResearchMinutes,
        Field::LaborMinutes,
        Field::InputTicks,
        Field::OutputTicks,
        Field::FirstInput,
        Field::SecondInput,
        Field::ActiveMethod,
        Field::FoodNeed,
        Field::FoodFraction,
        Field::LivingMembers,
        Field::Worker,
        Field::EquipmentCondition,
        Field::SafetyProvision,
        Field::HomeMinutes,
        Field::LandPlots,
        Field::CropWork,
        Field::HarvestYear,
        Field::EnterpriseStatus,
        Field::InvestmentGood,
        Field::InvestmentFirm,
        Field::ConstructionRemaining,
        Field::IdleDays,
        Field::InstalledCapital,
        Field::EnterpriseModel,
        Field::StockCoverage,
        Field::RetailMargin,
        Field::ReplacementCost,
        Field::RetailOpen,
        Field::SplitPerson,
        Field::MoveTarget,
        Field::MoveDue,
        Field::MoveX,
        Field::MoveY,
        Field::ParentHousehold,
        Field::EstateSettled,
        Field::BasicLaborMinutes,
        Field::BasicInputTicks,
        Field::BasicOutputTicks,
        Field::BasicFirstInput,
        Field::BasicSecondInput,
        Field::FoodAccess,
        Field::HomeTime,
        Field::FirstInputCost,
        Field::SecondInputCost,
        Field::OperatingReserve,
        Field::HouseholdBudget,
        Field::EquityInvested,
        Field::PreviousX,
        Field::PreviousY,
        Field::PendingCapacity,
        Field::Job,
        Field::RentTreasury,
        Field::RentArrears,
        Field::PropertyRegion,
        Field::PropertyUse,
        Field::OccupiedPlots,
        Field::RequestedPlots,
        Field::ReservedPlots,
        Field::DisplacedPlots,
        Field::ProjectStatus,
        Field::HousingStatus,
        Field::RentOverdueDays,
        Field::WorkersPerPlot,
        Field::UnscaledProduced,
        Field::ScaleRemainder,
        Field::RentPending,
        Field::Landlord,
        Field::RentalIncome,
        Field::HousingAvailable,
        Field::MaintenanceDays,
        Field::BusinessOpeningCash,
        Field::BusinessClosingCash,
        Field::BusinessOpeningRent,
        Field::BusinessRevenue,
        Field::RailBuilt,
        Field::RailOperating,
        Field::FreightEscrow,
        Field::RailRevenue,
        Field::RailCapacity,
        Field::HeatingNeed,
        Field::HeatingServed,
        Field::NutritionNeed,
        Field::MillingRemainder,
        Field::BakingRemainder,
        Field::FarmHectares,
        Field::HarvestedThisYear,
        Field::OpeningGrossIncome,
        Field::PriceQuote,
        Field::IncomeForecast,
        Field::FoodPrice,
        Field::JobDaysRemaining,
        Field::EligibleWorkers,
        Field::CohortDelegate,
        Field::Infants,
        Field::Children,
        Field::YoungAdults,
        Field::OlderAdults,
        Field::Seniors,
        Field::CohortBirths,
        Field::BackgroundDeaths,
        Field::OccupationalDeaths,
        Field::FamineDeaths,
        Field::ColdDeaths,
        Field::CohortFamineExposure,
        Field::CohortColdExposure,
        Field::FemaleInfants,
        Field::FemaleChildren,
        Field::FemaleYoungAdults,
        Field::FemaleOlderAdults,
        Field::FemaleSeniors,
        Field::RecoveringMothers,
        Field::GrainReserve,
        Field::GrainQuote,
        Field::GrainSales,
        Field::ExpectedGrainSales,
        Field::RoadFreight,
        Field::CartageMinutes,
        Field::CartageIncome,
        Field::CartagePayable,
        Field::CrewMinutes,
        Field::MaintenanceWork,
        Field::ConstructionDaysRemaining,
        Field::GrainReviewEarnings,
        Field::GrainReviewMinutes,
        Field::GrainReviewSales,
        Field::PrimaryRetailUnfilled,
        Field::UncappedWage,
        Field::FinishedToday,
        Field::DeliveryEscrow,
        Field::OutboundFreight,
        Field::MillSteamAccess,
        Field::BreadShop,
        Field::RivalFreight,
    ];

    fn place(state: StateLayout, column: ColumnId, keys: [usize; 2]) -> Segment {
        let start = |layout: TableLayout| {
            layout.span(column).word(1, 0, keys) / <Ticks as Column>::WORDS as usize
        };
        match column.table == Firm::NAME {
            true => Segment::Firms(start(firm_layout(state))),
            false => Segment::Actors(start(actor_layout(state))),
        }
    }

    fn shape(state: StateLayout) -> LedgerShape {
        LedgerShape {
            stride: 1,
            first_firm: 0,
            ring: state.ring(),
            fields: state.fields(),
            firm_tail: firm_tail(state),
            final_sales: final_sales(state),
        }
    }

    fn check(scenario: &Scenario) {
        let state = scenario.layout();
        let layout = actor_layout(state);
        let shape = shape(state);
        let logical = |column: usize| shape.segment(column);
        FIELDS.iter().enumerate().for_each(|(index, &field)| {
            let good = Good::ALL
                .into_iter()
                .position(|good| Field::inventory(good) as usize == index)
                .unwrap_or(0);
            assert_eq!(field as usize, index);
            assert_eq!(place(state, field_column(field), [good, 0]), logical(index));
        });
        Good::ALL.into_iter().for_each(|good| {
            let at = good.index();
            [
                GoodAccount::Inventory,
                GoodAccount::Used,
                GoodAccount::Transit,
                GoodAccount::Consumption,
                GoodAccount::HouseholdOutput,
            ]
            .into_iter()
            .for_each(|account| {
                assert_eq!(place(state, account_column(account), [at, 0]), logical(StateColumn::index(account.column(good))));
            });
            (0..state.ring()).for_each(|slot| {
                assert_eq!(place(state, actor::shipments::ID, [at, slot]), logical(state.column(LayoutColumn::Shipment { good, slot }).get()));
                assert_eq!(place(state, actor::awaiting_cartage::ID, [at, slot]), logical(state
                        .column(LayoutColumn::Cartage { good, days: slot })
                        .get()));
            });
            RetailAccount::ALL.into_iter().for_each(|account| {
                assert_eq!(place(state, retail_column(account), [at, 0]), logical(state.column(LayoutColumn::Retail { account, good }).get()));
            });
        });
        [
            (RetailHistory::PriorSales, firm::prior_sales::ID),
            (RetailHistory::PriorUnfilled, firm::prior_unfilled::ID),
            (
                RetailHistory::ReplacementExpense,
                firm::replacement_expense::ID,
            ),
        ]
        .into_iter()
        .for_each(|(history, column)| {
            assert_eq!(place(state, column, [0, 0]), logical(state.fields() - history.offset()));
        });
        let rail = layout.span(actor::rail_ledger::ID);
        (0..rail.outer as usize).for_each(|ledger| {
            (0..rail.inner as usize).for_each(|block| {
                let offset = ledger * rail.inner as usize + block;
                assert_eq!(place(state, actor::rail_ledger::ID, [ledger, block]), logical(state.column(LayoutColumn::RailCapacity(offset)).get()));
            });
        });
        let brokerage = firm_layout(state).span(firm::brokerage::ID);
        CommercialAccount::ALL
            .into_iter()
            .take(brokerage.outer as usize)
            .enumerate()
            .for_each(|(at, account)| {
                assert_eq!(place(state, firm::brokerage::ID, [at, 0]), logical(state.column(LayoutColumn::Commercial(account)).get()));
            });
        assert_eq!(
            layout.row_words() + firm_layout(state).row_words(),
            state.fields() * <Ticks as Column>::WORDS
        );
    }

    #[test]
    fn the_tables_place_every_logical_column_where_the_shape_expects() -> Result<()> {
        check(&Scenario::for_people(
            2000,
            CohortSizes::default(),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?);
        [
            "railway",
            "institutions",
            "property",
            "baseline",
            "industrial",
        ]
        .into_iter()
        .try_for_each(|name| {
            let path = format!("{}/../../scenarios/{name}.json", env!("CARGO_MANIFEST_DIR"));
            let config: ScenarioConfig = serde_json::from_slice(&std::fs::read(path)?)?;
            check(&Scenario::new(config)?);
            Ok(())
        })
    }
}
