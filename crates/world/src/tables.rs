use crate::{host::TransitUnderflow, kinds::KernelActorKind, location::Location};
use bad_econ_compute::storage::{codes::Code, layout::LOW_WORD, words::ticks};
use bad_econ_core::{
    Ticks,
    policy::{Conserved, Daily, Quantity, Reset},
    table,
    table::{
        ColumnId, ColumnMarker, Extents, Key, KeyCount, Reads, Ref, Table, TableLayout, TableName,
        Unique,
    },
};
use bad_econ_domain::{
    BASE_FIELDS, ColumnIndex, Good, RetailAccount, StateLayout, codes::StateCode,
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
    actor: Unique<Actor>,
}

#[table]
pub struct Landlord {
    firm: Unique<Actor>,
}

#[table]
pub struct Tenant {
    actor: Unique<Actor>,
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
    #[run(Recipe, 7)]
    labor_minutes: Ticks,
    #[run(InputTicks, 2)]
    first_input_ticks: Ticks,
    second_input_ticks: Ticks,
    output_ticks: Ticks,
    #[run(Inputs, 2)]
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
    #[run(BasicRecipe, 7)]
    basic_labor_minutes: Ticks,
    #[run(BasicInputTicks, 2)]
    basic_first_input_ticks: Ticks,
    basic_second_input_ticks: Ticks,
    basic_output_ticks: Ticks,
    #[run(BasicInputs, 2)]
    basic_first_input: Ticks,
    basic_second_input: Ticks,
    basic_batch_crew: Ticks,
    food_access: Ticks,
    home_time: Ticks,
    #[run(InputCosts, 2)]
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
    #[run(Ages, 5)]
    infants: Ticks,
    children: Ticks,
    young_adults: Ticks,
    older_adults: Ticks,
    seniors: Ticks,
    #[run(CohortMetrics, 8)]
    cohort_births: Ticks,
    #[run(Deaths, 5)]
    background_deaths: Ticks,
    occupational_deaths: Ticks,
    famine_deaths: Ticks,
    cold_deaths: Ticks,
    violent_deaths: Ticks,
    cohort_famine_exposure: Ticks,
    cohort_cold_exposure: Ticks,
    #[run(FemaleAges, 5)]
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

#[table(within = Actor)]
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

#[cube]
impl<A: 'static> ActorView<A> {
    pub fn code<E: StateCode>(&self) -> Code<E> {
        let cell = comptime!(LedgerCell::of(E::FIELD));
        Code::<E>::load(
            self.column::<Ticks>(comptime!(cell.column), comptime!(cell.key).runtime())
                .extract(LOW_WORD),
        )
    }
}

#[cube]
impl<A: 'static> ActorRow<A> {
    pub fn code<E: StateCode>(&self) -> Code<E> {
        self.view().code::<E>()
    }

    pub fn set_code<E: StateCode>(&mut self, code: Code<E>) {
        let cell = comptime!(LedgerCell::of(E::FIELD));
        self.set_column::<Ticks>(
            comptime!(cell.column),
            comptime!(cell.key).runtime(),
            ticks(code.bits(), 0u32),
        );
    }
}

pub fn extents(layout: StateLayout) -> Extents {
    let tail = layout.fields() - layout.ring_end() - RetailAccount::FIELDS;
    let brokerages = tail % RailCapacityField::COUNT;
    Extents::default()
        .with(RING, layout.ring() as u32)
        .with(BROKERAGES, brokerages as u32)
        .with(
            RAIL_BLOCKS,
            ((tail - brokerages) / RailCapacityField::COUNT) as u32,
        )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LedgerCell {
    pub column: ColumnId,
    pub key: u32,
}

impl LedgerCell {
    pub fn of(field: impl Into<ColumnIndex>) -> Self {
        base_cells()[field.into().get()]
    }

    pub fn ordinal(self) -> u32 {
        let actors = Actor::schema().layout(&Extents::assumed());
        actors.span(self.column).ordinal(self.key)
    }
}

pub fn logical_cells(actors: &TableLayout, firms: &TableLayout) -> Vec<LedgerCell> {
    let final_sales = actors.span(actor::retail_sold_final::ID);
    let own = actors
        .spans()
        .iter()
        .copied()
        .filter(|span| *span != final_sales);
    let retail = firms.spans().iter().flat_map(|&span| {
        let next = (span.column == firm::retail_sold::ID).then_some(final_sales);
        std::iter::once(span).chain(next)
    });
    own.chain(retail)
        .flat_map(|span| {
            (0..span.keys()).map(move |key| LedgerCell {
                column: span.column,
                key,
            })
        })
        .collect()
}

pub fn base_cells() -> &'static [LedgerCell] {
    static CELLS: OnceLock<Vec<LedgerCell>> = OnceLock::new();
    CELLS.get_or_init(|| {
        let extents = Extents::assumed();
        let mut cells = logical_cells(
            &Actor::schema().layout(&extents),
            &Firm::schema().layout(&extents),
        );
        cells.truncate(BASE_FIELDS);
        cells
    })
}

#[cfg(test)]
mod tests;
