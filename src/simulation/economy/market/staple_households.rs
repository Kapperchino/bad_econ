use crate::simulation::gpu::lanes::{grid_position};
use super::{demand::PurchaseRequest, pricing::QuoteSource};
use crate::{
    domain::{Field, Market, Phase},
    simulation::{
        Simulation,
        economy::{configuration::EconomyConfig, parameters::EconomyParameters},
        market::Provisioning,
        storage::{
            flags::{ActorKind, CONTROL_WORDS, FaultFlags},
            layout::{HIGH_WORD, LOW_WORD, TICK_WORDS, WORD_BYTES},
            state::{EconomyView, ReadLedger, ReadLedgerExpand},
            words::Ticks,
        },
        system::AsBufferArg,
    },
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use std::mem::offset_of;

pub(in crate::simulation) const STAPLE_HOUSEHOLDS_PROFILE: &str =
    "BAD_ECON_PROFILE_STAPLE_HOUSEHOLDS";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OpeningOrder {
    living: u32,
    minimum: u32,
    searching: u32,
    bread: [u32; TICK_WORDS],
    wanted: [u32; TICK_WORDS],
    budget: [u32; TICK_WORDS],
    purchased: [u32; TICK_WORDS],
}

impl OpeningOrder {
    const WORDS: usize = size_of::<Self>() / WORD_BYTES;
    const LIVING: usize = offset_of!(Self, living) / WORD_BYTES;
    const MINIMUM: usize = offset_of!(Self, minimum) / WORD_BYTES;
    const SEARCHING: usize = offset_of!(Self, searching) / WORD_BYTES;
    const BREAD: usize = offset_of!(Self, bread) / WORD_BYTES;
    const WANTED: usize = offset_of!(Self, wanted) / WORD_BYTES;
    const BUDGET: usize = offset_of!(Self, budget) / WORD_BYTES;
    const PURCHASED: usize = offset_of!(Self, purchased) / WORD_BYTES;
}

pub(in crate::simulation) struct HouseholdMarketOpen {
    orders: CubeTensor,
    faults: CubeTensor,
}

#[derive(Default)]
struct HouseholdMarketTotals {
    households: usize,
    residents: u128,
    minimum: u128,
    immediate_minimum_gap: u128,
    bread_stock: u128,
    zero_budget_gap: u128,
    positive_budget_gap: u128,
    searching_gap: u128,
    searching_budget: u128,
    searchers: usize,
    bought: u128,
    buyers: usize,
}

impl HouseholdMarketOpen {
    pub(in crate::simulation) fn capture(sim: &Simulation) -> Result<Self> {
        let count = sim.actors().len();
        let parameters = sim.parameters(Phase::ProvisionPurchase, Market::Household, 0, count)?;
        let orders = sim.device.tensor(&vec![0; OpeningOrder::WORDS * count]);
        let faults = sim.device.tensor(&[0; CONTROL_WORDS]);
        capture_orders::launch(
            &sim.device.client,
            sim.device.count(count),
            CubeDim::new_1d(sim.device.workgroup),
            sim.state.buffer_arg(),
            sim.actors.buffer_arg(),
            sim.spatial.buffer_arg(),
            faults.buffer_arg(),
            orders.buffer_arg(),
            sim.config.launch(),
            parameters.launch(),
        );
        Ok(Self { orders, faults })
    }

    pub(in crate::simulation) fn report(self, sim: &mut Simulation) -> Result<()> {
        let count = sim.actors().len();
        let purchased = sim.state_field_range(Field::Purchased);
        let [words, closed_purchases, faults] = sim.device.read_ranges([
            (&self.orders, 0, OpeningOrder::WORDS * count),
            purchased,
            (&self.faults, 0, CONTROL_WORDS),
        ])?;
        sim.readback_bytes +=
            ((words.len() + closed_purchases.len() + faults.len()) * WORD_BYTES) as u64;
        FaultFlags::read(&faults)?.into_result()?;
        let orders: &[OpeningOrder] = bytemuck::cast_slice(&words);
        let totals = orders
            .iter()
            .zip(closed_purchases.chunks_exact(TICK_WORDS))
            .zip(sim.actors().iter())
            .filter(|(_, actor)| actor.kind.is_household())
            .try_fold(
                HouseholdMarketTotals::default(),
                |mut totals, ((order, closed), _)| {
                    let bread = amount(&order.bread);
                    let minimum = u64::from(order.minimum);
                    let wanted = u128::from(amount(&order.wanted));
                    let budget = u128::from(amount(&order.budget));
                    let bought = amount(closed)
                        .checked_sub(amount(&order.purchased))
                        .context("household purchases decreased during bread checkout")?;
                    totals.households += usize::from(order.living > 0);
                    totals.residents += u128::from(order.living);
                    totals.minimum += u128::from(minimum);
                    totals.immediate_minimum_gap += u128::from(minimum.saturating_sub(bread));
                    totals.bread_stock += u128::from(bread);
                    match budget {
                        0 => totals.zero_budget_gap += wanted,
                        _ => totals.positive_budget_gap += wanted,
                    }
                    if order.searching != 0 {
                        totals.searching_gap += wanted;
                        totals.searching_budget += budget;
                        totals.searchers += 1;
                    }
                    totals.bought += u128::from(bought);
                    totals.buyers += usize::from(bought > 0);
                    Ok::<_, anyhow::Error>(totals)
                },
            )?;
        let stage = match sim.provisioning {
            Provisioning::Minimum => "minimum",
            Provisioning::Choice => "choice",
            Provisioning::Standard | Provisioning::Nonfuel { .. } => "standard",
        };
        eprintln!(
            "STAPLE_HOUSEHOLDS day={} stage={stage} households={} residents={} minimum={} immediate_minimum_gap={} bread_stock={} zero_budget_gap={} positive_budget_gap={} searching_gap={} searching_budget={} searchers={} bought={} buyers={}",
            sim.day + 1,
            totals.households,
            totals.residents,
            totals.minimum,
            totals.immediate_minimum_gap,
            totals.bread_stock,
            totals.zero_budget_gap,
            totals.positive_budget_gap,
            totals.searching_gap,
            totals.searching_budget,
            totals.searchers,
            totals.bought,
            totals.buyers,
        );
        Ok(())
    }
}

#[derive(Default)]
struct NutritionTotals {
    minimum: u128,
    desired: u128,
    eaten: u128,
    nutritional_shortfall: u128,
    short_households: usize,
    short_residents: u128,
}

impl Simulation {
    fn state_field_range(&self, field: Field) -> (&CubeTensor, usize, usize) {
        (
            &self.state,
            field as usize * self.config.state_stride as usize * TICK_WORDS,
            self.actors().len() * TICK_WORDS,
        )
    }

    pub(in crate::simulation) fn profile_staple_household_nutrition(&mut self) -> Result<()> {
        if self.market_profiling(STAPLE_HOUSEHOLDS_PROFILE) {
            let [minimum, desired, shortage, living] = self.device.read_ranges(
                [
                    Field::NutritionNeed,
                    Field::FoodNeed,
                    Field::Shortage,
                    Field::LivingMembers,
                ]
                .map(|field| self.state_field_range(field)),
            )?;
            self.readback_bytes += ((minimum.len() + desired.len() + shortage.len() + living.len())
                * WORD_BYTES) as u64;
            let totals = self
                .actors()
                .iter()
                .enumerate()
                .filter(|(_, actor)| actor.kind.is_household())
                .try_fold(NutritionTotals::default(), |mut totals, (row, _)| {
                    let at = row * TICK_WORDS;
                    let field = |words: &[u32]| amount(&words[at..at + TICK_WORDS]);
                    let minimum = field(&minimum);
                    let desired = field(&desired);
                    let eaten = desired
                        .checked_sub(field(&shortage))
                        .context("household bread shortage exceeded desired consumption")?;
                    let shortfall = minimum.saturating_sub(eaten);
                    totals.minimum += u128::from(minimum);
                    totals.desired += u128::from(desired);
                    totals.eaten += u128::from(eaten);
                    totals.nutritional_shortfall += u128::from(shortfall);
                    totals.short_households += usize::from(shortfall > 0);
                    totals.short_residents +=
                        u128::from(field(&living)) * u128::from(shortfall > 0);
                    Ok::<_, anyhow::Error>(totals)
                })?;
            eprintln!(
                "STAPLE_NUTRITION day={} minimum={} desired={} eaten={} nutritional_shortfall={} short_households={} short_residents={}",
                self.day + 1,
                totals.minimum,
                totals.desired,
                totals.eaten,
                totals.nutritional_shortfall,
                totals.short_households,
                totals.short_residents,
            );
        }
        Ok(())
    }
}

fn amount(words: &[u32]) -> u64 {
    u64::from(words[LOW_WORD]) | (u64::from(words[HIGH_WORD]) << u32::BITS)
}

#[cube]
fn write_ticks(output: &mut [u32], at: usize, value: Ticks) {
    output[at + LOW_WORD] = value.extract(LOW_WORD);
    output[at + HIGH_WORD] = value.extract(HIGH_WORD);
}

#[cube(launch)]
fn capture_orders(
    state: &mut [u32],
    actors: &[u32],
    spatial: &[u32],
    faults: &[Atomic<u32>],
    output: &mut [u32],
    config: EconomyConfig,
    parameters: EconomyParameters,
) {
    let actor = grid_position() as u32;
    if actor < parameters.count {
        let mut economy = EconomyView::new(state, actors, &config);
        if economy
            .actors
            .kind(actor)
            .is(comptime!(ActorKind::Household))
        {
            let order = PurchaseRequest::new(
                &mut economy,
                spatial,
                faults,
                &parameters,
                actor,
                comptime!(QuoteSource::FromLedger),
            );
            let at = actor as usize * comptime!(OpeningOrder::WORDS);
            output[at + comptime!(OpeningOrder::LIVING)] =
                economy.ledger.number(Field::LivingMembers, actor);
            output[at + comptime!(OpeningOrder::MINIMUM)] =
                economy.ledger.number(Field::NutritionNeed, actor);
            output[at + comptime!(OpeningOrder::SEARCHING)] = u32::cast_from(order.search);
            write_ticks(
                output,
                at + comptime!(OpeningOrder::BREAD),
                economy.ledger.value(Field::Bread, actor),
            );
            write_ticks(output, at + comptime!(OpeningOrder::WANTED), order.wanted);
            write_ticks(
                output,
                at + comptime!(OpeningOrder::BUDGET),
                order.purchasing_power,
            );
            write_ticks(
                output,
                at + comptime!(OpeningOrder::PURCHASED),
                economy.ledger.value(Field::Purchased, actor),
            );
        }
    }
}
