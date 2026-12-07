use crate::simulation::storage::flags::ControlLayout;
use crate::simulation::storage::layout::{HIGH_WORD, LOW_WORD, WORD_BYTES};
use crate::simulation::storage::rows::{row_layout, tick_layout, word_layout};
use crate::simulation::storage::tiles::Words;
use crate::simulation::storage::words::{Ticks, ticks};
use crate::{
    domain::{ActorRows, Good, Scenario},
    ledger::{LEG_WORDS, MAX_LEGS, TickLayout},
};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use std::mem::offset_of;

pub const EVENT_WORDS: usize = MAX_LEGS * LEG_WORDS;

row_layout!(ActorMetadataRows, ActorLayout {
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
    pub(crate) fn from_actors(scenario: &Scenario, actors: &ActorRows) -> Self {
        Self::appended(scenario, actors, 0)
    }

    pub(crate) fn appended(scenario: &Scenario, actors: &ActorRows, first: usize) -> Self {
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
            expansion_draw: crate::domain::enterprise::ExpansionPolicy::draw(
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
    ticks(
        proposals.get(proposal_word(actor, ProposalLayout::QUANTITY_LOW)),
        proposals.get(proposal_word(actor, ProposalLayout::QUANTITY_HIGH)),
    )
}

#[cube]
pub fn set_proposal_quantity(proposals: &mut Words, actor: u32, quantity: Ticks) {
    proposals.set(
        proposal_word(actor, ProposalLayout::QUANTITY_LOW),
        quantity.extract(LOW_WORD),
    );
    proposals.set(
        proposal_word(actor, ProposalLayout::QUANTITY_HIGH),
        quantity.extract(HIGH_WORD),
    );
}

tick_layout!(
    pub struct SummaryLayout {
        cash: TickLayout => CASH,
        payroll_reserves: TickLayout => PAYROLL_RESERVES,
        income_tax: TickLayout => INCOME_TAX,
        employee_charges: TickLayout => EMPLOYEE_CHARGES,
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
    }
);
impl SummaryLayout {
    pub const METRICS: usize = Self::TICKS;
    pub const WEALTH_BINS: usize = u64::BITS as usize;
    pub const REGION_SIDE: usize = crate::simulation::economy::market::search::regions::SIDE;
    pub const REGIONS: usize = Self::REGION_SIDE * Self::REGION_SIDE;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        Experiment, FirmSeed, HouseholdSeed, Identity, PerGood, Population, Position, Row,
        Technique,
    };
    use crate::simulation::Simulation;

    const OWNERS: [u64; 3] = [10, 20, 30];

    fn owned_firms(households: &[u64]) -> Result<Scenario> {
        let mut config = Scenario::baseline(households.len() as u32, 42, Experiment::Concentrated)?
            .config()
            .clone();
        config.firms = OWNERS.len() as u32;
        config.population = Some(Population {
            households: households
                .iter()
                .map(|&identity| HouseholdSeed {
                    identity: Identity(identity),
                    position: Position { x: 0, y: 0 },
                    cash: 1_000,
                    inventories: PerGood::default(),
                    fatigue: 0,
                })
                .collect(),
            firms: OWNERS
                .into_iter()
                .zip([Good::Grain, Good::Flour, Good::Bread])
                .map(|(owner, good)| {
                    Ok(FirmSeed {
                        identity: Identity(100 + owner),
                        position: Position { x: 0, y: 0 },
                        owner: Identity(owner),
                        good,
                        cash: 1_000,
                        inventories: PerGood::default(),
                        capacity: 1,
                        technique: Technique::new(60, u32::from(good != Good::Grain), 3)?,
                        wage: 1,
                        price: 10,
                    })
                })
                .collect::<Result<_>>()?,
        });
        Scenario::new(config)
    }

    fn expansion_draws(scenario: Scenario) -> Result<Vec<u32>> {
        let simulation = Simulation::new(scenario.clone(), crate::tests::support::device(64)?)?;
        let words = simulation.device.read(&simulation.economy.actors)?;
        let stride = words.len() / ActorLayout::WORDS;
        OWNERS
            .into_iter()
            .map(|owner| {
                let Row(firm) = scenario
                    .row_of(Identity(100 + owner))
                    .context("seeded firm")?;
                Ok(words[ActorLayout::EXPANSION_DRAW * stride + firm])
            })
            .collect()
    }

    #[test]
    fn gpu_expansion_disposition_follows_the_owner_when_household_rows_shift() -> Result<()> {
        let draws = expansion_draws(owned_firms(&OWNERS)?)?;
        let shifted = expansion_draws(owned_firms(&[5, 10, 20, 30])?)?;
        assert_eq!(shifted, draws);
        Ok(())
    }
}
