use crate::regions;
use anyhow::{Context, Result};
use bad_econ_compute::storage::rows::{row_layout, tick_layout};
use bad_econ_domain::{ActorRows, Good, Scenario, labor::Dispute, ledger::TickLayout};

row_layout!(pub ActorMetadataRows, ActorLayout {
    x: u32 => X,
    y: u32 => Y,
    kind: u32 => KIND,
    owner: u32 => OWNER,
    capacity: u32 => CAPACITY,
    geographic_capacity: u32 => GEOGRAPHIC_CAPACITY,
    entrepreneurial_interest: u32 => ENTREPRENEURIAL_INTEREST,
    expansion_draw: u32 => EXPANSION_DRAW,
});
impl ActorMetadataRows {
    pub fn from_actors(scenario: &Scenario, actors: &ActorRows) -> Self {
        (0..actors.len())
            .map(|row| ActorLayout::new(scenario, actors, row))
            .collect()
    }
}

impl ActorLayout {
    pub fn new(scenario: &Scenario, actors: &ActorRows, row: usize) -> Self {
        let actor = actors.at(row);
        Self {
            x: actor.position.x,
            y: actor.position.y,
            kind: actor.kind.into(),
            owner: actor.owner.word(),
            capacity: actor.capacity,
            geographic_capacity: scenario.geographic_capacity(&actor),
            expansion_draw: bad_econ_domain::enterprise::ExpansionPolicy::draw(
                scenario.config().seed,
                actors.at(actor.owner.0).identity,
            ),
            entrepreneurial_interest: scenario
                .config()
                .entrepreneurship
                .interest(scenario.config().seed, actor.identity)
                as u32,
        }
    }
}

tick_layout!(
    pub struct SummaryLayout {
        cash: TickLayout => CASH,
        payroll_reserves: TickLayout => PAYROLL_RESERVES,
        income_tax: TickLayout => INCOME_TAX,
        employee_charges: TickLayout => EMPLOYEE_CHARGES,
        public_funds: TickLayout => PUBLIC_FUNDS,
        public_revenue: TickLayout => PUBLIC_REVENUE,
        public_benefits: TickLayout => PUBLIC_BENEFITS,
        public_wages: TickLayout => PUBLIC_WAGES,
        rent_collected: TickLayout => RENT_COLLECTED,
        rent_arrears: TickLayout => RENT_ARREARS,
        homeless_households: TickLayout => HOMELESS_HOUSEHOLDS,
        employed: TickLayout => EMPLOYED,
        shortages: TickLayout => SHORTAGES,
        inventories: [TickLayout; Good::COUNT] => INVENTORIES,
        transit: [TickLayout; Good::COUNT] => TRANSIT,
        produced: [TickLayout; Good::COUNT] => PRODUCED,
        used: [TickLayout; Good::COUNT] => USED,
        consumed: TickLayout => CONSUMED,
        household_production: [TickLayout; Good::COUNT] => HOUSEHOLD_PRODUCTION,
        distributors: TickLayout => DISTRIBUTORS,
        closures: TickLayout => CLOSURES,
        consumption: [TickLayout; Good::COUNT] => CONSUMPTION,
        minimum_wage: TickLayout => MINIMUM_WAGE,
        maximum_wage: TickLayout => MAXIMUM_WAGE,
        minimum_price: TickLayout => MINIMUM_PRICE,
        maximum_price: TickLayout => MAXIMUM_PRICE,
        firms_by_good: [TickLayout; Good::COUNT] => FIRMS_BY_GOOD,
        wage_minima: [TickLayout; Good::COUNT] => WAGE_MINIMA,
        wage_maxima: [TickLayout; Good::COUNT] => WAGE_MAXIMA,
        wage_totals: [TickLayout; Good::COUNT] => WAGE_TOTALS,
        wage_squares: [TickLayout; Good::COUNT] => WAGE_SQUARES,
        price_minima: [TickLayout; Good::COUNT] => PRICE_MINIMA,
        price_maxima: [TickLayout; Good::COUNT] => PRICE_MAXIMA,
        price_totals: [TickLayout; Good::COUNT] => PRICE_TOTALS,
        price_squares: [TickLayout; Good::COUNT] => PRICE_SQUARES,
        workforce: TickLayout => WORKFORCE,
        subsistence: TickLayout => SUBSISTENCE,
        inactive: TickLayout => INACTIVE,
        rural_employed: TickLayout => RURAL_EMPLOYED,
        transport_workers: TickLayout => TRANSPORT_WORKERS,
        medical_officers: TickLayout => MEDICAL_OFFICERS,
        cartage_minutes: TickLayout => CARTAGE_MINUTES,
        cartage_receipts: TickLayout => CARTAGE_RECEIPTS,
        awaiting_pickup: TickLayout => AWAITING_PICKUP,
        household_cash: TickLayout => HOUSEHOLD_CASH,
        active_by_good: [TickLayout; Good::COUNT] => ACTIVE_BY_GOOD,
        business_types: [TickLayout; 4] => BUSINESS_TYPES,
        business_states: [TickLayout; 4] => BUSINESS_STATES,
        firm_cash: [TickLayout; Good::COUNT] => FIRM_CASH,
        business_opening: [TickLayout; Good::COUNT] => BUSINESS_OPENING,
        business_closing: [TickLayout; Good::COUNT] => BUSINESS_CLOSING,
        business_revenue: [TickLayout; Good::COUNT] => BUSINESS_REVENUE,
        price_counts: [TickLayout; Good::COUNT] => PRICE_COUNTS,
        union_members: TickLayout => UNION_MEMBERS,
        strikers: TickLayout => STRIKERS,
        strikebreakers: TickLayout => STRIKEBREAKERS,
        blacklisted: TickLayout => BLACKLISTED,
        strike_funds: TickLayout => STRIKE_FUNDS,
        disputes: [TickLayout; Dispute::ALL.len()] => DISPUTES,
    }
);
impl SummaryLayout {
    pub const METRICS: usize = Self::TICKS;

    pub fn new(words: &[u32]) -> Result<&Self> {
        let record = words
            .get(..Self::WORDS)
            .context("incomplete summary record")?;
        Ok(bytemuck::from_bytes(bytemuck::cast_slice(record)))
    }
}

tick_layout!(
    pub struct HistogramLayout {
        wealth: [TickLayout; u64::BITS as usize] => WEALTH_BINS,
        regions: [TickLayout; regions::REGIONS] => REGION_BINS,
    }
);
impl HistogramLayout {
    pub fn new(words: &[u32]) -> Result<&Self> {
        let record = words
            .get(..Self::WORDS)
            .context("incomplete histogram record")?;
        Ok(bytemuck::from_bytes(bytemuck::cast_slice(record)))
    }
}
