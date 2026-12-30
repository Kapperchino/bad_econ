use crate::{host::TransitUnderflow, kinds::KernelActorKind, location::Location};
use bad_econ_compute::storage::{
    codes::Code,
    layout::{HIGH_WORD, LOW_WORD},
    words::ticks,
};
use bad_econ_core::{
    Ticks, balanced,
    fault::{ArithmeticUnderflow, FaultId},
    policy::{Conserved, Daily, Quantity, Reset},
    table,
    table::{
        At, ColumnId, ColumnMarker, Extents, Flags, Key, KeyCount, KeySet, Reads, Ref, Subset,
        Table, TableLayout, TableName, Unique,
    },
};
use bad_econ_domain::{
    AVERAGED_FIELDS, BASE_FIELDS, COMMON_FIELDS, CREW_SEATS, ColumnIndex, Field, Good, HOME_SEATS,
    HOUSEHOLD_BANDS, HomeUse, MILL_SEATS, RetailAccount, SHARED_FIELDS, StateLayout, TRIALS,
    codes::StateCode, railway::RailCapacityField,
};
use cubecl::prelude::*;
use std::sync::OnceLock;

const RING: &str = "ring";
const RAIL_BLOCKS: &str = "rail blocks";
const BROKERAGES: &str = "brokerages";

const _: () = {
    let slots = crate::columns::INPUT_SLOTS as usize;
    assert!(slots == Good::Grain.inputs().len());
    assert!(Inputs::RUN.columns.len() == slots);
    assert!(InputTicks::RUN.columns.len() == slots);
    assert!(Recipe::RUN.columns.len() == 3 + 2 * slots);
    assert!(BasicInputs::RUN.columns.len() == slots);
    assert!(BasicInputTicks::RUN.columns.len() == slots);
    assert!(InputCosts::RUN.columns.len() == slots);
    assert!(BasicRecipe::RUN.columns.len() == Recipe::RUN.columns.len());
};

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

const fn goods_with(uses: &[HomeUse]) -> KeySet {
    let mut mask = 0;
    let mut at = 0;
    while at < Good::COUNT * uses.len() {
        let good = Good::ALL[at / uses.len()];
        mask |= ((good.home_use() as u32 == uses[at % uses.len()] as u32) as u32) << good.index();
        at += 1;
    }
    KeySet::Only(mask)
}

pub struct NeverStockedAtHome;

impl Subset<EachGood> for NeverStockedAtHome {
    const KEYS: KeySet = goods_with(&[HomeUse::Foreign]);
}

pub struct NeverConsumedAtHome;

impl Subset<EachGood> for NeverConsumedAtHome {
    const KEYS: KeySet = goods_with(&[HomeUse::Foreign, HomeUse::Stocked]);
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

pub struct Nation;

impl TableName for Nation {
    const NAME: &'static str = "Nation";
}

#[table]
pub struct Profile {
    identity: Ticks,
    x: u32,
    y: u32,
    kind: KernelActorKind,
    owner: Ref<Actor>,
    capacity: u32,
    establishments: u32,
    geographic_capacity: u32,
    opening_capacity: u32,
    entrepreneurial_interest: u32,
    expansion_draw: u32,
    woodland: bool,
    trade_cell: Option<Ref<TradeCell>>,
    patch: Option<Ref<Ground>>,
}

#[cube]
impl<A: 'static> ProfileView<A> {
    pub fn sequence(&self) -> u32
    where
        A: Reads<profile::identity>,
    {
        let identity = self.identity();
        let low = identity.extract(LOW_WORD);
        let high = identity.extract(HIGH_WORD);
        (low - min(low, 1)) ^ high
    }

    pub fn location(&self) -> Location
    where
        A: Reads<profile::x> + Reads<profile::y>,
    {
        Location::new(self.x(), self.y())
    }

    pub fn firms(&self) -> u32
    where
        A: Reads<profile::establishments>,
    {
        max(self.establishments(), 1)
    }

    pub fn typical_capacity(&self) -> u32
    where
        A: Reads<profile::capacity> + Reads<profile::establishments>,
    {
        self.capacity() / self.firms()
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
    firm: Unique<Actor>,
}

#[table]
pub struct Broker {
    firm: Unique<Actor>,
}

#[table]
pub struct Refusal {
    units: Ticks,
    orders: u32,
    served: u32,
}

#[table]
pub struct Consultation {
    briefed: bool,
    visitors: u32,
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
pub struct Settlement {
    seat: Ref<Ground>,
    residents: u32,
}

#[table]
pub struct LocalMarket {
    unserved: Ticks,
    seekers: u32,
    rivals: u32,
    sellers: u32,
    asking: Ticks,
}

#[table]
pub struct Bulletin {
    shortage: Indexed<EachGood, Ticks>,
    shortage_at: Indexed<EachGood, u32>,
    shortage_seen: Indexed<EachGood, u32>,
    price: Indexed<EachGood, u32>,
    seller_at: Indexed<EachGood, u32>,
    seller_seen: Indexed<EachGood, u32>,
}

#[table]
pub struct Dealing {
    partners: Flags,
}

#[table]
pub struct RingMark {
    goods: u32,
}

#[table(within = Actor)]
pub struct Sourcing {
    supplier: Indexed<EachGood, u32>,
}

#[table(within = Actor)]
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

pub struct Rank;

impl Rank {
    pub const ALL: u32 = HOUSEHOLD_BANDS as u32 - 1;
}

impl Key for Rank {
    const COUNT: KeyCount = KeyCount::Fixed(Self::ALL);
}

pub struct Band;

impl Key for Band {
    const COUNT: KeyCount = KeyCount::Fixed(HOUSEHOLD_BANDS as u32);
}

pub struct Trial;

impl Key for Trial {
    const COUNT: KeyCount = KeyCount::Fixed((TRIALS * HOUSEHOLD_BANDS) as u32);
}

pub const INLINE_BANDS: usize = 4;

pub struct ExtraBands;

impl Subset<Rank> for ExtraBands {
    const KEYS: KeySet = KeySet::Except((1 << (INLINE_BANDS - 1)) - 1);
}

impl Subset<Band> for ExtraBands {
    const KEYS: KeySet = KeySet::Except((1 << INLINE_BANDS) - 1);
}

impl Subset<Trial> for ExtraBands {
    const KEYS: KeySet = KeySet::Except((1 << (INLINE_BANDS * TRIALS)) - 1);
}

#[table(part(ExtraCohorts))]
pub struct Purse {
    broke: u32,
    #[part(ExtraCohorts, keys = ExtraBands)]
    members: Indexed<Rank, u32>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    amount: Indexed<Rank, Ticks>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    height: Indexed<Rank, u32>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    people: Indexed<Band, u32>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    working: Indexed<Band, u32>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    bread: Indexed<Band, Ticks>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    income: Indexed<Band, Ticks>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    arrears: Indexed<Band, Ticks>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    sufferers: Indexed<Trial, u32>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    suffered: Indexed<Trial, Ticks>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    squared: Indexed<Trial, Ticks>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    coal: Indexed<Band, Ticks>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    wood: Indexed<Band, Ticks>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    warmed: Indexed<Band, u32>,
    #[part(ExtraCohorts, keys = ExtraBands)]
    eaten: Indexed<Band, u32>,
}

pub struct Lodge;

impl Key for Lodge {
    const COUNT: KeyCount = KeyCount::Fixed(HOME_SEATS as u32);
}

pub struct Grinder;

impl Key for Grinder {
    const COUNT: KeyCount = KeyCount::Fixed(MILL_SEATS as u32);
}

pub struct Seat;

impl Key for Seat {
    const COUNT: KeyCount = KeyCount::Fixed(CREW_SEATS as u32);
}

pub const INLINE_SEATS: usize = 4;

pub struct ExtraSeats;

impl Subset<Seat> for ExtraSeats {
    const KEYS: KeySet = KeySet::Except((1 << INLINE_SEATS) - 1);
}

#[table(part(Contracts))]
pub struct Crew {
    #[part(Contracts, keys = ExtraSeats)]
    employer: Indexed<Seat, u32>,
    #[part(Contracts, keys = ExtraSeats)]
    workers: Indexed<Seat, u32>,
    #[part(Contracts, keys = ExtraSeats)]
    days: Indexed<Seat, u32>,
    #[part(Contracts, keys = ExtraSeats)]
    members: Indexed<Seat, u32>,
    #[part(Contracts, keys = ExtraSeats)]
    standing: Indexed<Seat, u32>,
    #[part(Contracts, keys = ExtraSeats)]
    grievance: Indexed<Seat, u32>,
    #[part(Contracts, keys = ExtraSeats)]
    earnings: Indexed<Seat, u32>,
    #[part(Contracts, keys = ExtraSeats)]
    spent: Indexed<Seat, u32>,
    landlord: Indexed<Lodge, u32>,
    homes: Indexed<Lodge, u32>,
    mill: Indexed<Grinder, u32>,
    farmers: Indexed<Grinder, u32>,
    #[policy(Reset<Daily>)]
    rent: Indexed<Lodge, Ticks>,
    #[policy(Reset<Daily>)]
    #[part(Contracts, keys = ExtraSeats)]
    hired: Indexed<Seat, u32>,
    #[policy(Reset<Daily>)]
    #[part(Contracts, keys = ExtraSeats)]
    fresh: Indexed<Seat, u32>,
    #[policy(Reset<Daily>)]
    #[part(Contracts, keys = ExtraSeats)]
    newcomers: Indexed<Seat, u32>,
    #[policy(Reset<Daily>)]
    #[part(Contracts, keys = ExtraSeats)]
    wage: Indexed<Seat, u32>,
    #[policy(Reset<Daily>)]
    #[part(Contracts, keys = ExtraSeats)]
    pay: Indexed<Seat, Ticks>,
    #[policy(Reset<Daily>)]
    #[part(Contracts, keys = ExtraSeats)]
    owed: Indexed<Seat, Ticks>,
    #[policy(Reset<Daily>)]
    #[part(Contracts, keys = ExtraSeats)]
    marked: Indexed<Seat, u32>,
    #[policy(Reset<Daily>)]
    away: u32,
    #[policy(Reset<Daily>)]
    railway: u32,
    #[policy(Reset<Daily>)]
    crossing: u32,
}

#[cube]
impl CrewView {
    pub fn seats(&self) -> u32 {
        self.cells
            .key_limit(comptime!(crew::workers::ID), comptime!(CREW_SEATS as u32))
    }
}

#[table]
pub struct Chapter {
    members: u32,
    dispute: u32,
    days: u32,
    wage: u32,
    fear: u32,
    notoriety: u32,
    hunted: u32,
}

#[table(
    ledger,
    narrow,
    part(Deliveries, standing = Firm),
    part(Business, standing = Firm),
    part(Farming),
    part(Occasional)
)]
pub struct Actor {
    #[policy(Conserved<Cash>)]
    #[wide]
    #[ledger]
    cash: Ticks,
    #[part(Business, keys = NeverStockedAtHome)]
    #[ledger]
    inventory: Indexed<EachGood, Ticks>,
    #[policy(Conserved<Cash>)]
    #[part(Business)]
    #[ledger]
    #[commitment]
    escrow: Ticks,
    #[part(Business)]
    slots: Ticks,
    wage: Ticks,
    price: Ticks,
    #[part(Business)]
    demand: Ticks,
    #[part(Business)]
    #[commitment]
    pipeline: Ticks,
    time: Ticks,
    fatigue: Ticks,
    #[policy(Reset<Daily>)]
    employer: Ticks,
    #[commitment]
    due: Ticks,
    #[policy(Reset<Daily>)]
    employed: Ticks,
    #[part(Business)]
    #[wide]
    #[ledger]
    transit: Ticks,
    #[policy(Reset<Daily>)]
    sales: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Business)]
    #[wide]
    unfilled: Ticks,
    #[part(Business)]
    #[wide]
    #[ledger]
    produced: Ticks,
    #[part(Farming)]
    #[wide]
    #[ledger]
    used: Ticks,
    #[wide]
    consumed: Ticks,
    #[policy(Reset<Daily>)]
    shortage: Ticks,
    #[part(Business)]
    plan: Ticks,
    #[policy(Reset<Daily>)]
    purchased: Ticks,
    #[policy(Reset<Daily>)]
    hours: Ticks,
    #[wide]
    gross_income: Ticks,
    #[policy(Conserved<Cash>)]
    #[part(Occasional)]
    #[ledger]
    payroll_reserve: Ticks,
    #[policy(Conserved<Cash>)]
    #[part(Occasional)]
    #[ledger]
    tax_treasury: Ticks,
    #[policy(Conserved<Cash>)]
    #[part(Occasional)]
    #[ledger]
    charge_treasury: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    research_minutes: Ticks,
    #[run(Recipe, 7)]
    #[part(Business)]
    labor_minutes: Ticks,
    #[run(InputTicks, 2)]
    #[part(Business)]
    first_input_ticks: Ticks,
    #[part(Business)]
    second_input_ticks: Ticks,
    #[part(Business)]
    output_ticks: Ticks,
    #[run(Inputs, 2)]
    #[part(Business)]
    first_input: Ticks,
    #[part(Business)]
    second_input: Ticks,
    #[part(Business)]
    batch_crew: Ticks,
    #[part(Business)]
    active_method: Ticks,
    #[part(Business)]
    batch_work: Ticks,
    food_need: Ticks,
    food_fraction: Ticks,
    living_members: Ticks,
    worker: Ticks,
    equipment_condition: Ticks,
    #[part(Business)]
    safety_provision: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Farming)]
    home_minutes: Ticks,
    #[part(Farming)]
    land_plots: Ticks,
    #[part(Farming)]
    crop_work: Ticks,
    #[part(Farming)]
    harvest_year: Ticks,
    enterprise_status: Ticks,
    #[part(Occasional)]
    investment_good: Ticks,
    #[part(Occasional)]
    investment_firm: Ticks,
    #[part(Business)]
    construction_remaining: Ticks,
    #[part(Business)]
    idle_days: Ticks,
    #[part(Business)]
    installed_capital: Ticks,
    #[part(Business)]
    plant_method: Ticks,
    #[part(Business)]
    installed_tools: Ticks,
    #[part(Business)]
    enterprise_model: Ticks,
    #[part(Business)]
    stock_coverage: Ticks,
    #[part(Business)]
    retail_margin: Ticks,
    #[part(Business)]
    replacement_cost: Ticks,
    #[part(Business)]
    retail_open: Ticks,
    #[part(Occasional)]
    split_person: Ticks,
    #[part(Occasional)]
    move_target: Ticks,
    move_due: Ticks,
    move_x: Ticks,
    move_y: Ticks,
    #[part(Occasional)]
    parent_household: Ticks,
    estate_settled: Ticks,
    #[run(BasicRecipe, 7)]
    #[part(Business)]
    basic_labor_minutes: Ticks,
    #[run(BasicInputTicks, 2)]
    #[part(Business)]
    basic_first_input_ticks: Ticks,
    #[part(Business)]
    basic_second_input_ticks: Ticks,
    #[part(Business)]
    basic_output_ticks: Ticks,
    #[run(BasicInputs, 2)]
    #[part(Business)]
    basic_first_input: Ticks,
    #[part(Business)]
    basic_second_input: Ticks,
    #[part(Business)]
    basic_batch_crew: Ticks,
    food_access: Ticks,
    home_time: Ticks,
    #[run(InputCosts, 2)]
    #[part(Business)]
    first_input_cost: Ticks,
    #[part(Business)]
    second_input_cost: Ticks,
    #[part(Business)]
    #[wide]
    operating_reserve: Ticks,
    household_budget: Ticks,
    #[part(Occasional)]
    equity_invested: Ticks,
    previous_x: Ticks,
    previous_y: Ticks,
    #[part(Business)]
    pending_capacity: Ticks,
    job: Ticks,
    #[wide]
    #[ledger]
    rent_treasury: Ticks,
    rent_arrears: Ticks,
    #[part(Business)]
    property_region: Ticks,
    #[part(Business)]
    property_use: Ticks,
    #[part(Business)]
    occupied_plots: Ticks,
    #[part(Business)]
    requested_plots: Ticks,
    #[part(Business)]
    requested_work: Ticks,
    #[part(Business)]
    reserved_plots: Ticks,
    #[part(Farming)]
    displaced_plots: Ticks,
    #[part(Business)]
    project_status: Ticks,
    housing_status: Ticks,
    #[part(Business)]
    rent_overdue_days: Ticks,
    #[part(Business)]
    workers_per_plot: Ticks,
    #[part(Business)]
    #[wide]
    unscaled_produced: Ticks,
    #[part(Business)]
    scale_remainder: Ticks,
    #[policy(Conserved<Cash>)]
    #[ledger]
    rent_pending: Ticks,
    landlord: Ticks,
    #[part(Business)]
    #[wide]
    rental_income: Ticks,
    housing_available: Ticks,
    #[part(Business)]
    maintenance_days: Ticks,
    #[part(Business)]
    #[wide]
    business_opening_cash: Ticks,
    #[part(Business)]
    #[wide]
    business_closing_cash: Ticks,
    #[part(Business)]
    #[wide]
    business_opening_rent: Ticks,
    #[part(Business)]
    #[wide]
    business_revenue: Ticks,
    #[part(Business)]
    rail_built: Ticks,
    #[part(Business)]
    rail_operating: Ticks,
    #[part(Business)]
    freight_escrow: Ticks,
    #[part(Business)]
    rail_revenue: Ticks,
    #[part(Business)]
    rail_capacity: Ticks,
    heating_need: Ticks,
    heating_served: Ticks,
    nutrition_need: Ticks,
    #[part(Farming)]
    miller: Ticks,
    #[part(Farming)]
    baking_remainder: Ticks,
    #[part(Business)]
    farm_hectares: Ticks,
    #[part(Business)]
    harvested_this_year: Ticks,
    #[wide]
    opening_gross_income: Ticks,
    #[wide]
    price_quote: Ticks,
    #[wide]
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
    #[part(Occasional)]
    recovering_mothers: Ticks,
    #[part(Farming)]
    #[wide]
    grain_reserve: Ticks,
    grain_quote: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Farming)]
    grain_sales: Ticks,
    #[part(Farming)]
    expected_grain_sales: Ticks,
    #[part(Business)]
    #[wide]
    #[ledger]
    road_freight: Ticks,
    #[part(Occasional)]
    cartage_minutes: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    #[wide]
    cartage_income: Ticks,
    #[part(Business)]
    #[wide]
    cartage_payable: Ticks,
    #[part(Business)]
    crew_minutes: Ticks,
    #[part(Business)]
    maintenance_work: Ticks,
    #[part(Business)]
    construction_days_remaining: Ticks,
    #[wide]
    grain_review_earnings: Ticks,
    #[wide]
    grain_review_minutes: Ticks,
    #[part(Farming)]
    grain_review_sales: Ticks,
    #[part(Business)]
    #[wide]
    primary_retail_unfilled: Ticks,
    #[part(Business)]
    uncapped_wage: Ticks,
    #[part(Business)]
    finished_today: Ticks,
    #[policy(Conserved<Cash>)]
    #[part(Business)]
    #[wide]
    #[ledger]
    delivery_escrow: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Business)]
    outbound_freight: Ticks,
    #[part(Business)]
    mill_steam_access: Ticks,
    bread_shop: Ticks,
    #[part(Business)]
    storage_space: Ticks,
    #[part(Business)]
    #[wide]
    storage_wanted: Ticks,
    #[part(Business)]
    premises_rent: Ticks,
    #[policy(Conserved<Cash>)]
    #[part(Business)]
    #[wide]
    #[ledger]
    foreign_credit: Ticks,
    #[part(Business)]
    foreign_orders: Ticks,
    #[part(Business)]
    foreign_price: Ticks,
    #[part(Business)]
    #[wide]
    poor_rate: Ticks,
    #[wide]
    #[ledger]
    poor_relief: Ticks,
    #[policy(Conserved<Cash>)]
    #[wide]
    #[ledger]
    public_funds: Ticks,
    #[wide]
    #[ledger]
    public_revenue: Ticks,
    #[policy(Reset<Daily>)]
    medical_care: Ticks,
    #[part(Occasional)]
    medical_officers: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    medical_minutes: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    public_pay: Ticks,
    #[part(Occasional)]
    #[ledger]
    public_wages: Ticks,
    #[policy(Reset<Daily>)]
    #[wide]
    public_claims: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Business)]
    batches_finished: Ticks,
    #[part(Business)]
    opening_minutes: Ticks,
    union_standing: Ticks,
    grievance: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    marked_workers: Ticks,
    #[part(Business)]
    dispute: Ticks,
    #[part(Business)]
    dispute_days: Ticks,
    #[part(Business)]
    agreed_wage: Ticks,
    #[part(Business)]
    employer_tactic: Ticks,
    #[part(Business)]
    workforce: Ticks,
    union_members: Ticks,
    #[part(Business)]
    struck_firms: Ticks,
    #[part(Business)]
    struck_members: Ticks,
    #[part(Business)]
    agreed_firms: Ticks,
    #[part(Business)]
    beaten_firms: Ticks,
    #[part(Business)]
    union_clustering: Ticks,
    #[policy(Conserved<Cash>)]
    #[part(Business)]
    #[ledger]
    strike_fund: Ticks,
    #[part(Business)]
    intimidation: Ticks,
    #[part(Business)]
    notoriety: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    parting_workers: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    parting_reason: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    splits_from: Ticks,
    #[policy(Reset<Daily>)]
    #[part(Occasional)]
    joins_group: Ticks,
    #[part(Farming)]
    #[wide]
    #[ledger]
    goods_used: Indexed<EachGood, Ticks>,
    #[underflow(TransitUnderflow)]
    #[part(Business)]
    #[wide]
    #[ledger]
    goods_transit: Indexed<EachGood, Ticks>,
    #[part(Business, keys = NeverConsumedAtHome)]
    #[wide]
    #[ledger]
    goods_consumed: Indexed<EachGood, Ticks>,
    #[part(Farming)]
    #[ledger]
    household_output: Indexed<EachGood, Ticks>,
    #[part(Deliveries)]
    #[ledger]
    shipments: Indexed<(EachGood, RingSlot), Ticks>,
    #[part(Deliveries)]
    #[ledger]
    awaiting_cartage: Indexed<(EachGood, RingSlot), Ticks>,
    #[part(Occasional)]
    rail_ledger: Indexed<(RailLedger, RailBlock), Ticks>,
    #[policy(Reset<Daily>)]
    #[part(Business)]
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
}

bad_econ_core::write_role!(pub Employee, actor::cash, actor::payroll_reserve, actor::tax_treasury,
    actor::charge_treasury, actor::poor_relief, actor::public_wages, actor::time, actor::hours,
    actor::research_minutes, actor::cartage_minutes, actor::due, actor::gross_income);
bad_econ_core::write_role!(pub Employer, actor::cash, actor::escrow);
bad_econ_core::write_role!(pub PublicFund, actor::public_funds);

#[cube]
impl ActorRow {
    pub fn employee(&self) -> ActorRow<Employee> {
        ActorRow::<Employee>::of(self.cells())
    }

    pub fn employer_account(&self) -> ActorRow<Employer> {
        ActorRow::<Employer>::of(self.cells())
    }

    pub fn treasury_account(&self) -> ActorRow<PublicFund> {
        ActorRow::<PublicFund>::of(self.cells())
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

#[cube]
impl ActorRow {
    pub(crate) fn post_sub_stock(&mut self, good: At<EachGood>, units: Ticks) {
        if good.index() + 1 == crate::good_word(Good::Construction) {
            self.sub_pipeline(units);
        } else {
            self.post_sub_inventory(good, units);
        }
    }

    pub fn inherit(&mut self, giver: &ActorView) {
        for field in COMMON_FIELDS {
            let cell = comptime!(LedgerCell::of(field));
            let key = comptime!(cell.key).runtime();
            let value = giver.column::<Ticks>(comptime!(cell.column), key);
            self.set_column::<Ticks>(comptime!(cell.column), key, value);
        }
    }

    pub fn set_average(&mut self, #[comptime] field: Field, value: u32) {
        let cell = comptime!(LedgerCell::averaged(field));
        self.set_column::<Ticks>(
            comptime!(cell.column),
            comptime!(cell.key).runtime(),
            ticks(value, 0),
        );
    }

    fn post_sub_share(&mut self, #[comptime] field: Field, amount: Ticks) {
        let cell = comptime!(LedgerCell::shared(field));
        self.cells.subtract(
            comptime!(cell.column),
            comptime!(cell.key).runtime(),
            amount,
            comptime!(FaultId::of::<ArithmeticUnderflow>()),
        );
    }

    fn post_add_share(&mut self, #[comptime] field: Field, amount: Ticks) {
        let cell = comptime!(LedgerCell::shared(field));
        self.cells.add(
            comptime!(cell.column),
            comptime!(cell.key).runtime(),
            amount,
        );
    }
}

#[balanced]
pub fn transfer_share(
    giver: &mut ActorRow,
    recipient: &mut ActorRow,
    #[comptime] field: Field,
    amount: Ticks,
) {
    giver.sub_share(field, amount);
    recipient.add_share(field, amount);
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
    fn shared(field: Field) -> Self {
        assert!(SHARED_FIELDS.contains(&field));
        Self::of(field)
    }

    fn averaged(field: Field) -> Self {
        assert!(AVERAGED_FIELDS.contains(&field));
        Self::of(field)
    }

    pub fn of(field: impl Into<ColumnIndex>) -> Self {
        base_cells()[field.into().get()]
    }

    pub fn ordinal(self) -> u32 {
        Actor::schema().index(self.column, self.key)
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
            &Actor::schema().logical(&extents),
            &Firm::schema().logical(&extents),
        );
        cells.truncate(BASE_FIELDS);
        cells
    })
}

#[cfg(test)]
mod tests;
