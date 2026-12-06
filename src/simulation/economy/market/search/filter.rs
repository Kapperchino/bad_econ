use super::*;
use crate::simulation::economy::market::orders::{
    PREFIX_BUYERS, filtered_count, success_filters, success_samples, wide_orders,
};
use crate::simulation::orders::{DispatchShape, DispatchTiles};
use crate::simulation::parallel::scatter::ScatterSlots;
use crate::simulation::storage::scratch::block_slot;
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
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
    successes: &[u32],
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
pub(super) fn stock_limits(
    ledger: &Ledger<'_>,
    spatial: &Words,
    scratch: &Words,
    successes: &[u32],
    members: &Members,
) {
    let config = ledger.config;
    let member = members.item;
    let sellers = SpatialView::new(spatial, config);
    if member < sellers.seller_count() {
        let peer = sellers.seller(member);
        let slot = prefix_slot(successes, config.actors, peer);
        let demand = successes[slot];
        let largest = successes[slot + 1];
        let supply = index::Supply::load(scratch, member);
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
        successes.store_word(slot, limit);
        successes.store_word(slot + 1, 0);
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
    let base = actor * comptime!(ProposalLayout::WORDS as u32);
    let quantity = ticks(
        proposals.get(base + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
        proposals.get(base + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
    );
    peer != NO_ACTOR
        && !equal(quantity, zero())
        && !economy.actors.kind(peer).is_household()
        && equal(
            economy.ledger.value_at(parameters.traded_good(), peer),
            zero(),
        )
        && clearing::empty_seller_safe(economy, parameters, peer)
}

#[cube]
pub(super) fn buyers(
    economy: &EconomyView<'_>,
    proposals: &Words,
    searches: &Words,
    successes: &[u32],
    control: &[u32],
    parameters: &EconomyParameters,
    members: &Members,
) {
    let config = economy.ledger.config;
    let position = members.item;
    let count = config.actors;
    let mut kept = false;
    if position < count {
        let actor =
            SettlementRotation::new(parameters.settlement_rotation, count).wrapped_actor(position);
        let demand = Columns::<SearchColumn>::new(searches, count);
        let searching = (demand.get(SearchColumn::WantedLow, actor)
            | demand.get(SearchColumn::WantedHigh, actor))
            != 0;
        let filters = filter_slots(count);
        filters.withdraw(successes, position);
        if searching {
            let base = actor * comptime!(ProposalLayout::WORDS as u32);
            let peer = proposals.get(base + comptime!(ProposalLayout::ACTOR as u32));
            kept = peer != NO_ACTOR;
            if kept && wide_orders(control) == 0 {
                let slot = prefix_slot(successes, count, peer);
                let limit = successes[slot];
                let units = proposals.get(base + comptime!(ProposalLayout::QUANTITY_LOW as u32));
                let exhausted = position >= comptime!(PREFIX_BUYERS) && units > limit;
                kept = !exhausted && !empty_order(economy, proposals, parameters, actor, peer);
                if !kept || limit != u32::MAX {
                    filters.publish(
                        successes,
                        position,
                        peer,
                        u32::cast_from(!kept),
                        u32::cast_from(kept),
                    );
                }
            }
        }
        SuccessBitmap::new(successes, count, count).keep(position, u32::cast_from(kept));
    }
}

#[cube]
pub(super) fn orders(
    economy: &EconomyView<'_>,
    proposals: &Words,
    successes: &[u32],
    control: &[u32],
    parameters: &EconomyParameters,
    members: &Members,
) {
    let config = economy.ledger.config;
    let filters = filter_slots(config.actors);
    #[unroll]
    for bit in 0..32u32 {
        let position = members.item * 32 + bit;
        if position < config.actors {
            filters.withdraw(successes, position);
        }
    }
    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
        && wide_orders(control) == 0
        && parameters.traded_good() != good_word(Good::Bread)
    {
        let bitmap = SuccessBitmap::new(successes, parameters.count, config.actors);
        let rotation = SettlementRotation::new(parameters.settlement_rotation, parameters.count);
        let masks = bitmap.mask_words();
        let word = members.item;
        if word < masks {
            let mut remaining = bitmap.marked(word, parameters.count);
            while remaining != 0 {
                let bit = remaining.trailing_zeros();
                let position = word * 32 + bit;
                let actor = rotation.actor(position);
                let base = actor * comptime!(ProposalLayout::WORDS as u32);
                let peer = proposals.get(base + comptime!(ProposalLayout::ACTOR as u32));
                let filtered = empty_order(economy, proposals, parameters, actor, peer);
                if filtered {
                    bitmap.keep(position, 0);
                    filters.publish(successes, position, peer, 1u32, 0u32);
                }
                remaining &= remaining - 1;
            }
        }
    }
}

#[cube]
pub(super) fn finish(
    config: &EconomyConfig,
    spatial: &Words,
    successes: &[u32],
    scratch: &mut Words,
    control: &[u32],
    parameters: &EconomyParameters,
    #[comptime] collection: OrderCollection,
    members: &Members,
) {
    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
        && wide_orders(control) == 0
        && KernelFaults::load(control).is_empty()
    {
        let sellers = SpatialView::new(spatial, config);
        let member = members.item;
        let mut count = 0u32;
        let mut kept = 0u32;
        if member < sellers.seller_count() {
            let peer = sellers.seller(member);
            count = successes[filtered_count(config.actors, peer) as usize];
            if comptime!(collection == OrderCollection::ConsumerMask) && count > 0 {
                kept = successes[prefix_slot(successes, config.actors, peer) + 1];
            }
        }
        let total = parallel::reduce::<u32>(count, comptime!(Reduction::Sum), members);
        let maximum = parallel::reduce::<u32>(count + kept, comptime!(Reduction::Maximum), members);
        if members.unit == 0 {
            scratch.set(block_slot(0u32, config.actors, members.group), total);
            scratch.set(block_slot(1u32, config.actors, members.group), maximum);
        }
    }
}

#[cube]
pub(super) fn fold_finished(
    config: &EconomyConfig,
    spatial: &Words,
    scratch: &Words,
    control: &[u32],
    parameters: &EconomyParameters,
    members: &Members,
) {
    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
        && wide_orders(control) == 0
        && KernelFaults::load(control).is_empty()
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
                control.store_word(COMPLETED_WORD, control[COMPLETED_WORD] + total);
                control.store_word(PROGRESS_WORD, max(control[PROGRESS_WORD], maximum));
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
                        &tiles.control,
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
