use anyhow::{Context, Result};
use bad_econ_compute::storage::flags::ControlLayout;
use bad_econ_compute::storage::layout::WORD_BYTES;
use bad_econ_compute::storage::rows::{row_layout, tick_layout, word_layout};
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::storage::words::Ticks;
use bad_econ_domain::{
    ActorRows, Good, Scenario,
    labor::Dispute,
    ledger::{LEG_WORDS, MAX_LEGS, TickLayout},
};
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use std::mem::offset_of;

pub const EVENT_WORDS: usize = MAX_LEGS * LEG_WORDS;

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
        Self::appended(scenario, actors, 0)
    }

    pub fn appended(scenario: &Scenario, actors: &ActorRows, first: usize) -> Self {
        (first..actors.len())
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

word_layout!(
    pub struct ProposalLayout {
        actor: u32 => ACTOR,
        quantity: TickLayout => QUANTITY,
        distance: u32 => DISTANCE,
    }
);
impl ProposalLayout {
    pub const QUANTITY_LOW: usize = Self::QUANTITY + TickLayout::LOW;
    pub const QUANTITY_HIGH: usize = Self::QUANTITY + TickLayout::HIGH;
}

#[cube]
pub fn proposal_word(actor: u32, #[comptime] field: usize) -> u32 {
    actor * comptime!(ProposalLayout::WORDS as u32) + comptime!(field as u32)
}

#[cube]
pub fn proposal_quantity(proposals: &Words, actor: u32) -> Ticks {
    proposals.amount(proposal_word(actor, ProposalLayout::QUANTITY))
}

#[cube]
pub fn set_proposal_quantity(proposals: &mut Words, actor: u32, quantity: Ticks) {
    proposals.set_amount(proposal_word(actor, ProposalLayout::QUANTITY), quantity);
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
    pub const WEALTH_BINS: usize = u64::BITS as usize;
    pub const REGION_SIDE: usize = crate::regions::SIDE;
    pub const REGIONS: usize = crate::regions::REGIONS;
    pub const WEALTH_START: usize = offset_of!(ObservationControlLayout, wealth_bins) / WORD_BYTES;
    pub const REGIONS_START: usize = offset_of!(ObservationControlLayout, regions) / WORD_BYTES;
    pub const CONTROL_WORDS: usize = size_of::<ObservationControlLayout>() / WORD_BYTES;

    pub fn new(words: &[u32]) -> Result<&Self> {
        let record = words
            .get(..Self::WORDS)
            .context("incomplete summary record")?;
        Ok(bytemuck::from_bytes(bytemuck::cast_slice(record)))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ObservationControlLayout {
    pub scheduler: ControlLayout,
    pub wealth_bins: [u32; SummaryLayout::WEALTH_BINS],
    pub regions: [u32; SummaryLayout::REGIONS],
}
impl ObservationControlLayout {
    pub fn new(words: &[u32]) -> Result<&Self> {
        let record = words
            .get(..SummaryLayout::CONTROL_WORDS)
            .context("incomplete observation control record")?;
        Ok(bytemuck::from_bytes(bytemuck::cast_slice(record)))
    }
}
