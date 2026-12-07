use super::*;
use crate::simulation::economy::market::orders::{
    PREFIX_BUYERS, filtered_count, success_filters, success_samples, wide_orders,
};
use crate::simulation::orders::{DispatchShape, DispatchTiles};
use crate::simulation::parallel::scatter::ScatterSlots;
use crate::simulation::storage::scratch::block_slot;
use crate::simulation::system::{Kernel, Partitioning};

#[cube]
fn sample_slots(actors: u32) -> ScatterSlots {
    ScatterSlots::new(
        success_samples(actors),
        min(actors, comptime!(PREFIX_BUYERS)),
    )
}

#[cube]
fn filter_slots(actors: u32) -> ScatterSlots {
    ScatterSlots::new(success_filters(actors), actors)
}

#[cube]
pub(super) fn prefix_slot(successes: &[u32], count: u32, peer: u32) -> usize {
    successes.len() - 2 * (count - peer) as usize
}

#[cube]
pub(super) fn sample_order(
    economy: &EconomyView<'_>,
    successes: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
    seller: u32,
    quantity: Ticks,
) {
    let ledger = &economy.ledger;
    let config = ledger.config;
    let position =
        SettlementRotation::new(parameters.settlement_rotation, config.actors).position(actor);
    let units = quantity.extract(LOW_WORD);
    if position < comptime!(PREFIX_BUYERS)
        && quantity.extract(HIGH_WORD) == 0
        && units > 0
        && units <= u32::MAX / comptime!(PREFIX_BUYERS)
    {
        let cost = times32(
            units,
            pricing::posted_price(economy, seller, parameters.traded_good()),
        );
        if !lt(ledger.value(Field::Cash, actor), cost) {
            sample_slots(config.actors).publish(successes, position, seller, units, units);
        }
    }
}

#[cube]
pub(super) fn stock_limits(input: &mut SearchTiles, members: &Members) {
    let ledger = Ledger::new(&input.state, &input.config);
    let actors = input.config.actors;
    let member = members.item;
    let sellers = SpatialView::new(&input.spatial, &input.config);
    if member < sellers.seller_count() {
        let peer = sellers.seller(member);
        let slot = prefix_slot(&input.successes, actors, peer);
        let demand = input.successes[slot];
        let largest = input.successes[slot + 1];
        let supply = index::Supply::load(&input.scratch, member);
        let stock = supply.available.extract(LOW_WORD);
        let mut limit = max_word();
        if demand > 0
            && supply.available.extract(HIGH_WORD) == 0
            && supply.quote <= i32::MAX as u32
            && ledger.value(Field::Cash, peer).extract(HIGH_WORD) == 0
            && ledger.value(Field::Sales, peer).extract(HIGH_WORD) == 0
        {
            limit = max(stock - min(demand, stock), largest - 1);
        }
        input.successes[slot] = limit;
        input.successes[slot + 1] = 0;
    }
}

#[cube]
fn empty_order(
    economy: &EconomyView<'_>,
    proposals: &Words,
    parameters: &EconomyParameters,
    actor: u32,
    peer: u32,
) -> bool {
    peer != NO_ACTOR
        && !equal(proposal_quantity(proposals, actor), zero())
        && !economy.actors.kind(peer).is_household()
        && equal(
            economy.ledger.value_at(parameters.traded_good(), peer),
            zero(),
        )
        && clearing::empty_seller_safe(economy, parameters, peer)
}

#[cube]
pub(super) fn buyers(input: &mut SearchTiles, members: &Members) {
    let economy = EconomyView::new(&input.state, &input.actors, &input.config);
    let position = members.item;
    let count = input.config.actors;
    let mut kept = false;
    if position < count {
        let actor = SettlementRotation::new(input.parameters.settlement_rotation, count)
            .wrapped_actor(position);
        let demand = Columns::<SearchColumn>::new(&input.searches, count);
        let searching = (demand.get(SearchColumn::WantedLow, actor)
            | demand.get(SearchColumn::WantedHigh, actor))
            != 0;
        let filters = filter_slots(count);
        filters.withdraw(&mut input.successes, position);
        if searching {
            let peer = input
                .proposals
                .get(proposal_word(actor, ProposalLayout::ACTOR));
            kept = peer != NO_ACTOR;
            if kept && wide_orders(&input.control) == 0 {
                let slot = prefix_slot(&input.successes, count, peer);
                let limit = input.successes[slot];
                let units = input
                    .proposals
                    .get(proposal_word(actor, ProposalLayout::QUANTITY_LOW));
                let exhausted = position >= comptime!(PREFIX_BUYERS) && units > limit;
                kept = !exhausted
                    && !empty_order(&economy, &input.proposals, &input.parameters, actor, peer);
                if !kept || limit != u32::MAX {
                    filters.publish(
                        &mut input.successes,
                        position,
                        peer,
                        u32::cast_from(!kept),
                        u32::cast_from(kept),
                    );
                }
            }
        }
        keep_success(&mut input.successes, count, position, u32::cast_from(kept));
    }
}

#[cube]
pub(super) fn orders(input: &mut SearchTiles, members: &Members) {
    let economy = EconomyView::new(&input.state, &input.actors, &input.config);
    let actors = input.config.actors;
    let count = input.parameters.count;
    let filters = filter_slots(actors);
    #[unroll]
    for bit in 0..32u32 {
        let position = members.item * 32 + bit;
        if position < actors {
            filters.withdraw(&mut input.successes, position);
        }
    }
    if comptime!(input.parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
        && wide_orders(&input.control) == 0
        && input.parameters.traded_good() != good_word(Good::Bread)
    {
        let rotation = SettlementRotation::new(input.parameters.settlement_rotation, count);
        let masks = SuccessBitmap::new(&input.successes, count, actors).mask_words();
        let word = members.item;
        if word < masks {
            let mut remaining =
                SuccessBitmap::new(&input.successes, count, actors).marked(word, count);
            while remaining != 0 {
                let bit = remaining.trailing_zeros();
                let position = word * 32 + bit;
                let actor = rotation.actor(position);
                let peer = input
                    .proposals
                    .get(proposal_word(actor, ProposalLayout::ACTOR));
                if empty_order(&economy, &input.proposals, &input.parameters, actor, peer) {
                    keep_success(&mut input.successes, actors, position, 0);
                    filters.publish(&mut input.successes, position, peer, 1u32, 0u32);
                }
                remaining &= remaining - 1;
            }
        }
    }
}

#[cube]
pub(super) fn finish(input: &mut SearchTiles, members: &Members) {
    if comptime!(input.parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
        && wide_orders(&input.control) == 0
        && KernelFaults::load(&input.control).is_empty()
    {
        let actors = input.config.actors;
        let sellers = SpatialView::new(&input.spatial, &input.config);
        let member = members.item;
        let mut count = 0u32;
        let mut kept = 0u32;
        if member < sellers.seller_count() {
            let peer = sellers.seller(member);
            count = input.successes[filtered_count(actors, peer) as usize];
            if comptime!(input.program.options.collection == OrderCollection::ConsumerMask)
                && count > 0
            {
                kept = input.successes[prefix_slot(&input.successes, actors, peer) + 1];
            }
        }
        let total = parallel::reduce::<u32>(count, comptime!(Reduction::Sum), members);
        let maximum = parallel::reduce::<u32>(count + kept, comptime!(Reduction::Maximum), members);
        if members.unit == 0 {
            input
                .scratch
                .set(block_slot(0u32, actors, members.group), total);
            input
                .scratch
                .set(block_slot(1u32, actors, members.group), maximum);
        }
    }
}

#[cube]
pub(super) fn fold_finished(
    config: &EconomyConfig,
    spatial: &Words,
    scratch: &Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    members: &Members,
) {
    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
        && wide_orders(&*control) == 0
        && KernelFaults::load(&*control).is_empty()
    {
        if members.group == 0 {
            let groups = ceildiv(
                SpatialView::new(spatial, config).seller_count(),
                members.width,
            );
            let mut total = 0u32;
            let mut maximum = 0u32;
            let mut group = members.unit;
            while group < groups {
                total += scratch.get(block_slot(0u32, config.actors, group));
                maximum = max(maximum, scratch.get(block_slot(1u32, config.actors, group)));
                group += members.width;
            }
            let total = parallel::reduce::<u32>(total, comptime!(Reduction::Sum), members);
            let maximum = parallel::reduce::<u32>(maximum, comptime!(Reduction::Maximum), members);
            if members.unit == 0 {
                control[COMPLETED_WORD] = control[COMPLETED_WORD] + total;
                control[PROGRESS_WORD] = max(control[PROGRESS_WORD], maximum);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct FilteredBoundaryInput {
    pub config: EconomySettings,
    pub spatial: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[u32]>,
    pub dispatches: Box<[u32]>,
    pub parameters: EconomyParameters,
    pub preparation_resets: u32,
    #[cube(comptime)]
    pub shape: DispatchShape,
}

pub(in crate::simulation) struct FilteredBoundary;

#[cube]
impl Kernel for FilteredBoundary {
    type Input = FilteredBoundaryInput;

    fn execute(input: FilteredBoundaryInput, space: &Partitioning) {
        let mut config = EconomyConfig::of(input.config);
        let mut parameters = input.parameters;
        parameters.refresh(&mut config);
        let spatial = Words::buffer(&input.spatial);
        let scratch = Words::buffer(&input.scratch);
        let mut tiles = DispatchTiles::shaped(
            input.control,
            Words::buffer(&input.dispatches),
            input.preparation_resets,
            comptime!(input.shape),
        );
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if tiles.control[LATCH_WORD] == 0 {
                    fold_finished(
                        &config,
                        &spatial,
                        &scratch,
                        &mut tiles.control,
                        &parameters,
                        &members,
                    );
                }
                if members.unit == 0 && members.group == 0 {
                    tiles.store_dispatches();
                }
            }
        }
    }
}
