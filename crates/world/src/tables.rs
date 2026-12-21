use crate::{host::TransitUnderflow, kinds::KernelActorKind, location::Location};
use bad_econ_core::{
    Ticks,
    policy::{Conserved, Daily, Quantity, Reset},
    table,
    table::{ColumnId, ColumnMarker, Extents, Key, KeyCount, Reads, Ref, Table, TableName},
};
use bad_econ_domain::{
    BASE_FIELDS, Field, Good, GoodAccount, LayoutColumn, RetailAccount, RetailHistory, StateLayout,
    railway::RailCapacityField,
};
use cubecl::prelude::*;
use std::sync::OnceLock;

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
pub struct Stretch;

impl Stretch {
    pub const ALL: u32 = 16;
}

impl Key for Stretch {
    const COUNT: KeyCount = KeyCount::Fixed(Self::ALL);
}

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

pub struct LaterActor;

impl TableName for LaterActor {
    const NAME: &'static str = "LaterActor";
}

pub struct TradeCell;

impl TableName for TradeCell {
    const NAME: &'static str = "TradeCell";
}

pub struct LandCell;

impl TableName for LandCell {
    const NAME: &'static str = "LandCell";
}

pub struct Nation;

impl TableName for Nation {
    const NAME: &'static str = "Nation";
}

#[table]
pub struct Profile {
    x: u32,
    y: u32,
    kind: KernelActorKind,
    owner: Ref<Actor>,
    capacity: u32,
    geographic_capacity: u32,
    entrepreneurial_interest: u32,
    expansion_draw: u32,
    trade_cell: Option<Ref<TradeCell>>,
    land_cell: Ref<LandCell>,
}

#[cube]
impl<A: 'static> ProfileView<A> {
    pub fn location(&self) -> Location
    where
        A: Reads<profile::x> + Reads<profile::y>,
    {
        Location::new(self.x(), self.y())
    }
}

#[table]
pub struct Carter {
    actor: Ref<Actor>,
}

#[table]
pub struct Landlord {
    firm: Ref<Actor>,
}

#[table]
pub struct Tenant {
    actor: Ref<Actor>,
    landlord: Ref<Actor>,
}

#[table]
pub struct GrainFarm {
    actor: Ref<Actor>,
}

#[table]
pub struct Residence {
    first: u32,
    members: u32,
    birth: u32,
}

#[table]
pub struct Provider {
    good: u32,
    lowest: Indexed<Stretch, u32>,
    value: Indexed<Stretch, Ticks>,
    orders: Indexed<Stretch, Ticks>,
}

#[table]
pub struct Dealer {
    firm: Ref<Actor>,
}

#[table]
pub struct Broker {
    firm: Ref<Actor>,
}

#[table]
pub struct Region {
    lower_x: u32,
    lower_y: u32,
    upper_x: u32,
    upper_y: u32,
    plots: u32,
    landowner: Ref<Actor>,
}

#[table]
pub struct BidTray {
    collected: u32,
}

#[table]
pub struct GoodPrice {
    price: u32,
}

pub struct Rings;

impl bad_econ_core::world::Region for Rings {
    const COLUMNS: &'static [ColumnId] = &[actor::shipments::ID, actor::awaiting_cartage::ID];
}

#[table]
pub struct PricePoint {
    value: u32,
}

#[table]
pub struct MarketTerm {
    value: u32,
}

#[table]
pub struct Ground {
    town: u32,
}

#[table]
pub struct RingMark {
    goods: u32,
}

#[table]
pub struct Portfolio {
    commission_rate: u32,
    previous_orders: u32,
    settled_orders: u32,
    repeat_orders: u32,
    turnover: Ticks,
    referral_expense: Ticks,
    requested_units: Ticks,
    requested_orders: Ticks,
    expected_fees: Ticks,
    forecast_units: u32,
    forecast_orders: u32,
    quiet_days: u32,
}

#[table]
pub struct Contact {
    key: u32,
    peer: u32,
    last_trade: u32,
    volume: Ticks,
    weight: Ticks,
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
    first_input_ticks: Ticks,
    second_input_ticks: Ticks,
    output_ticks: Ticks,
    first_input: Ticks,
    second_input: Ticks,
    batch_crew: Ticks,
    active_method: Ticks,
    batch_work: Ticks,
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
    plant_method: Ticks,
    installed_tools: Ticks,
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
    basic_first_input_ticks: Ticks,
    basic_second_input_ticks: Ticks,
    basic_output_ticks: Ticks,
    basic_first_input: Ticks,
    basic_second_input: Ticks,
    basic_batch_crew: Ticks,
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
    requested_work: Ticks,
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
    miller: Ticks,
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
    violent_deaths: Ticks,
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
    storage_space: Ticks,
    storage_wanted: Ticks,
    premises_rent: Ticks,
    #[policy(Conserved<Cash>)]
    foreign_credit: Ticks,
    foreign_orders: Ticks,
    foreign_price: Ticks,
    poor_rate: Ticks,
    poor_relief: Ticks,
    #[policy(Conserved<Cash>)]
    public_funds: Ticks,
    public_revenue: Ticks,
    #[policy(Reset<Daily>)]
    medical_care: Ticks,
    medical_officers: Ticks,
    #[policy(Reset<Daily>)]
    medical_minutes: Ticks,
    #[policy(Reset<Daily>)]
    public_pay: Ticks,
    public_wages: Ticks,
    #[policy(Reset<Daily>)]
    public_claims: Ticks,
    #[policy(Reset<Daily>)]
    batches_finished: Ticks,
    opening_minutes: Ticks,
    union_standing: Ticks,
    grievance: Ticks,
    #[policy(Reset<Daily>)]
    marked_workers: Ticks,
    dispute: Ticks,
    dispute_days: Ticks,
    agreed_wage: Ticks,
    employer_tactic: Ticks,
    workforce: Ticks,
    union_members: Ticks,
    #[policy(Conserved<Cash>)]
    strike_fund: Ticks,
    intimidation: Ticks,
    notoriety: Ticks,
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

pub fn field_columns() -> &'static [ColumnId] {
    static COLUMNS: OnceLock<Vec<ColumnId>> = OnceLock::new();
    COLUMNS.get_or_init(|| {
        let extents = Extents::default();
        Actor::schema()
            .columns
            .iter()
            .flat_map(|column| {
                let [outer, inner] = column.extents.map(|keys| extents.count(keys));
                std::iter::repeat_n(column.id, (outer * inner) as usize)
            })
            .take(BASE_FIELDS)
            .collect()
    })
}

pub fn field_column(field: Field) -> ColumnId {
    field_columns()[field as usize]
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{LedgerShape, Segment};
    use anyhow::Result;
    use bad_econ_core::table::{Column, TableLayout, TableName};
    use bad_econ_domain::{
        CohortSizes, CommercialAccount, Economy, Experiment, LayoutColumn, Scenario,
        ScenarioConfig, StateColumn, TRANSIT_FIELDS,
    };

    fn actor_layout(layout: StateLayout) -> TableLayout {
        Actor::schema().layout(&extents(layout.ring(), layout.fields()))
    }

    fn firm_layout(layout: StateLayout) -> TableLayout {
        Firm::schema().layout(&extents(layout.ring(), layout.fields()))
    }

    const FIELDS: [Field; 220] = [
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
        Field::Fodder,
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
        Field::FirstInputTicks,
        Field::SecondInputTicks,
        Field::OutputTicks,
        Field::FirstInput,
        Field::SecondInput,
        Field::BatchCrew,
        Field::ActiveMethod,
        Field::BatchWork,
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
        Field::PlantMethod,
        Field::InstalledTools,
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
        Field::BasicFirstInputTicks,
        Field::BasicSecondInputTicks,
        Field::BasicOutputTicks,
        Field::BasicFirstInput,
        Field::BasicSecondInput,
        Field::BasicBatchCrew,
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
        Field::RequestedWork,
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
        Field::Miller,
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
        Field::ViolentDeaths,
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
        Field::StorageSpace,
        Field::StorageWanted,
        Field::PremisesRent,
        Field::ForeignCredit,
        Field::ForeignOrders,
        Field::ForeignPrice,
        Field::PoorRate,
        Field::PoorRelief,
        Field::PublicFunds,
        Field::PublicRevenue,
        Field::MedicalCare,
        Field::MedicalOfficers,
        Field::MedicalMinutes,
        Field::PublicPay,
        Field::PublicWages,
        Field::PublicClaims,
        Field::BatchesFinished,
        Field::OpeningMinutes,
        Field::UnionStanding,
        Field::Grievance,
        Field::MarkedWorkers,
        Field::Dispute,
        Field::DisputeDays,
        Field::AgreedWage,
        Field::EmployerTactic,
        Field::Workforce,
        Field::UnionMembers,
        Field::StrikeFund,
        Field::Intimidation,
        Field::Notoriety,
    ];

    fn snake(field: Field) -> String {
        format!("{field:?}")
            .chars()
            .flat_map(|letter| {
                letter
                    .is_uppercase()
                    .then_some('_')
                    .into_iter()
                    .chain(letter.to_lowercase())
            })
            .skip(1)
            .collect()
    }

    fn place(state: StateLayout, column: ColumnId, keys: [usize; 2]) -> Segment {
        let start =
            |layout: TableLayout| layout.span(column).word(1, 0, keys) / <Ticks as Column>::WORDS;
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
        assert_eq!(FIELDS.len() + Good::COUNT, TRANSIT_FIELDS);
        FIELDS.iter().enumerate().for_each(|(index, &field)| {
            let good = Good::ALL
                .into_iter()
                .position(|good| Field::inventory(good) as usize == index);
            let name = good.map_or_else(|| snake(field), |_| "inventory".to_string());
            assert_eq!(field as usize, index);
            assert_eq!(field_column(field).name, name);
            assert_eq!(
                place(state, field_column(field), [good.unwrap_or(0), 0]),
                logical(index)
            );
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
                assert_eq!(
                    place(state, account_column(account), [at, 0]),
                    logical(StateColumn::index(account.column(good)))
                );
            });
            (0..state.ring()).for_each(|slot| {
                assert_eq!(
                    place(state, actor::shipments::ID, [at, slot]),
                    logical(state.column(LayoutColumn::Shipment { good, slot }).get())
                );
                assert_eq!(
                    place(state, actor::awaiting_cartage::ID, [at, slot]),
                    logical(
                        state
                            .column(LayoutColumn::Cartage { good, days: slot })
                            .get()
                    )
                );
            });
            RetailAccount::ALL.into_iter().for_each(|account| {
                assert_eq!(
                    place(state, retail_column(account), [at, 0]),
                    logical(state.column(LayoutColumn::Retail { account, good }).get())
                );
            });
        });
        [
            (RetailHistory::PriorSales, firm::prior_sales::ID),
            (RetailHistory::PriorUnfilled, firm::prior_unfilled::ID),
        ]
        .into_iter()
        .for_each(|(history, column)| {
            assert_eq!(
                place(state, column, [0, 0]),
                logical(state.fields() - history.offset())
            );
        });
        let rail = layout.span(actor::rail_ledger::ID);
        (0..rail.outer as usize).for_each(|ledger| {
            (0..rail.inner as usize).for_each(|block| {
                let offset = ledger * rail.inner as usize + block;
                assert_eq!(
                    place(state, actor::rail_ledger::ID, [ledger, block]),
                    logical(state.column(LayoutColumn::RailCapacity(offset)).get())
                );
            });
        });
        let brokerage = firm_layout(state).span(firm::brokerage::ID);
        CommercialAccount::ALL
            .into_iter()
            .take(brokerage.outer as usize)
            .enumerate()
            .for_each(|(at, account)| {
                assert_eq!(
                    place(state, firm::brokerage::ID, [at, 0]),
                    logical(state.column(LayoutColumn::Commercial(account)).get())
                );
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
