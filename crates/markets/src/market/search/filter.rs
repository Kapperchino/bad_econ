use super::*;
use crate::market::orders::{DispatchShape, DispatchTiles};
use crate::market::orders::{
    PREFIX_BUYERS, filtered_count, success_filters, success_samples, wide_orders,
};
use crate::scratch::block_slot;
use bad_econ_compute::parallel::scatter::ScatterSlots;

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

#[derive(CubeType)]
pub struct OrderFilter<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    spatial: Words,
    proposals: Words,
    searches: Words,
    successes: Box<[u32]>,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
    #[cube(comptime)]
    program: SearchProgram,
}

#[cube]
impl<'a> OrderFilter<'a> {
    pub(crate) fn new(input: &'a MarketSearch) -> Self {
        OrderFilter::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            spatial: input.spatial.clone(),
            proposals: input.proposals.clone(),
            searches: input.searches.clone(),
            successes: input.successes.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
            program: comptime!(input.program),
        }
    }

    pub(super) fn stock_limits(&mut self, members: &Members) {
        let ledger = Ledger::new(&self.state, self.config);
        let actors = self.config.actors;
        let member = members.item;
        let sellers = SpatialView::new(&self.spatial, self.config);
        if member < sellers.seller_count() {
            let peer = sellers.seller(member);
            let slot = prefix_slot(&self.successes, actors, peer);
            let demand = self.successes[slot];
            let largest = self.successes[slot + 1];
            let supply = index::Supply::load(&self.scratch, member);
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
            self.successes[slot] = limit;
            self.successes[slot + 1] = 0;
        }
    }

    pub(super) fn buyers(&mut self, members: &Members) {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let position = members.item;
        let count = self.config.actors;
        let mut kept = false;
        if position < count {
            let actor = SettlementRotation::new(self.parameters.settlement_rotation, count)
                .wrapped_actor(position);
            let demand = Columns::<SearchColumn>::new(&self.searches, count);
            let searching = (demand.get(SearchColumn::WantedLow, actor)
                | demand.get(SearchColumn::WantedHigh, actor))
                != 0;
            let filters = filter_slots(count);
            filters.withdraw(&mut self.successes, position);
            if searching {
                let peer = self
                    .proposals
                    .get(proposal_word(actor, ProposalLayout::ACTOR));
                kept = peer != NO_ACTOR;
                if kept && wide_orders(&self.control) == 0 {
                    let slot = prefix_slot(&self.successes, count, peer);
                    let limit = self.successes[slot];
                    let units = self
                        .proposals
                        .get(proposal_word(actor, ProposalLayout::QUANTITY_LOW));
                    let exhausted = position >= comptime!(PREFIX_BUYERS) && units > limit;
                    kept = !exhausted
                        && !empty_order(&economy, &self.proposals, self.parameters, actor, peer);
                    if !kept || limit != u32::MAX {
                        filters.publish(
                            &mut self.successes,
                            position,
                            peer,
                            u32::cast_from(!kept),
                            u32::cast_from(kept),
                        );
                    }
                }
            }
            keep_success(&mut self.successes, count, position, u32::cast_from(kept));
        }
    }

    pub(super) fn orders(&mut self, members: &Members) {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let actors = self.config.actors;
        let count = self.parameters.count;
        let filters = filter_slots(actors);
        #[unroll]
        for bit in 0..32u32 {
            let position = members.item * 32 + bit;
            if position < actors {
                filters.withdraw(&mut self.successes, position);
            }
        }
        if comptime!(self.parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
            && wide_orders(&self.control) == 0
            && self.parameters.traded_good() != good_word(Good::Bread)
        {
            let rotation = SettlementRotation::new(self.parameters.settlement_rotation, count);
            let masks = SuccessBitmap::new(&self.successes, count, actors).mask_words();
            let word = members.item;
            if word < masks {
                let mut remaining =
                    SuccessBitmap::new(&self.successes, count, actors).marked(word, count);
                while remaining != 0 {
                    let bit = remaining.trailing_zeros();
                    let position = word * 32 + bit;
                    let actor = rotation.actor(position);
                    let peer = self
                        .proposals
                        .get(proposal_word(actor, ProposalLayout::ACTOR));
                    if empty_order(&economy, &self.proposals, self.parameters, actor, peer) {
                        keep_success(&mut self.successes, actors, position, 0);
                        filters.publish(&mut self.successes, position, peer, 1u32, 0u32);
                    }
                    remaining &= remaining - 1;
                }
            }
        }
    }

    pub fn finish(&mut self, members: &Members) {
        if comptime!(self.parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
            && wide_orders(&self.control) == 0
            && KernelFaults::load(&self.control).is_empty()
        {
            let actors = self.config.actors;
            let sellers = SpatialView::new(&self.spatial, self.config);
            let member = members.item;
            let mut count = 0u32;
            let mut kept = 0u32;
            if member < sellers.seller_count() {
                let peer = sellers.seller(member);
                count = self.successes[filtered_count(actors, peer) as usize];
                if comptime!(self.program.options.collection == OrderCollection::ConsumerMask)
                    && count > 0
                {
                    kept = self.successes[prefix_slot(&self.successes, actors, peer) + 1];
                }
            }
            let total = parallel::reduce::<u32>(count, comptime!(Reduction::Sum), members);
            let maximum =
                parallel::reduce::<u32>(count + kept, comptime!(Reduction::Maximum), members);
            if members.unit == 0 {
                self.scratch
                    .set(block_slot(0u32, actors, members.group), total);
                self.scratch
                    .set(block_slot(1u32, actors, members.group), maximum);
            }
        }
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
            economy
                .ledger
                .good_value(GoodAccount::Inventory, parameters.traded_good(), peer),
            zero(),
        )
        && clearing::empty_seller_safe(economy, parameters, peer)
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
        && members.group == 0
    {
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
            control[COMPLETED_WORD] += total;
            control[PROGRESS_WORD] = max(control[PROGRESS_WORD], maximum);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct FilteredBoundaryInput {
    pub spatial: Words,
    pub scratch: Words,
    pub dispatches: Words,
    pub parameters: EconomyParameters,
    pub preparation_resets: u32,
    #[cube(comptime)]
    pub shape: DispatchShape,
}

#[system(threads)]
pub fn fold_filtered_orders(
    books: Books,
    control: Control,
    input: Config<FilteredBoundaryInput>,
    members: Members,
) {
    let mut config = books.config;
    let mut parameters = input.value.parameters;
    parameters.refresh(&mut config);
    let mut tiles = DispatchTiles::shaped(
        control.words,
        input.value.dispatches,
        input.value.preparation_resets,
        comptime!(input.value.shape),
    );
    if tiles.control[LATCH_WORD] == 0 {
        fold_finished(
            &config,
            &input.value.spatial,
            &input.value.scratch,
            &mut tiles.control,
            &parameters,
            &members,
        );
    }
    if members.unit == 0 && members.group == 0 {
        tiles.store_dispatches();
    }
}

#[system(threads)]
#[access(reads(Actor::cash, Actor::sales))]
pub(super) fn limit_stocked_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        OrderFilter::new(&search).stock_limits(&members);
    }
}

#[system(threads)]
#[access(reads(
    Actor::cash,
    Actor::grain_quote,
    Actor::grain_sales,
    Actor::inventory,
    Actor::pipeline,
    Actor::price,
    Firm::retail_quote,
    Actor::sales
))]
pub(super) fn filter_stocked_buyers(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        OrderFilter::new(&search).buyers(&members);
    }
}

#[system(threads)]
#[access(reads(
    Actor::cash,
    Actor::grain_quote,
    Actor::grain_sales,
    Actor::inventory,
    Actor::pipeline,
    Actor::price,
    Firm::retail_quote,
    Actor::sales
))]
pub(super) fn filter_empty_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        OrderFilter::new(&search).orders(&members);
    }
}

#[system(threads)]
pub(super) fn count_filtered_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        OrderFilter::new(&search).finish(&members);
    }
}

#[system(threads)]
pub(super) fn fold_filtered_counts(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let mut search = MarketSearch::open(books, control, input.value);
    if search.running() {
        fold_finished(
            &search.config,
            &search.spatial,
            &search.scratch,
            &mut search.control,
            &search.parameters,
            &members,
        );
    }
}
