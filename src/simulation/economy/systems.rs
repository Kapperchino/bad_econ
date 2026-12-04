use super::*;
use crate::simulation::system::Kernel;

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct EconomyInput {
    pub state: Box<[u32]>,
    pub actors: Box<[u32]>,
    pub config: EconomyConfig,
    pub spatial: Box<[u32]>,
    pub proposals: Box<[u32]>,
    pub bundles: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub stage: EconomyStage,
}

pub(in crate::simulation) struct EconomySystem;

#[cube]
impl Kernel for EconomySystem {
    type Input = EconomyInput;

    fn execute(mut input: EconomyInput) {
        input.parameters.refresh(&mut input.config);
        input.dispatch(ABSOLUTE_POS as u32);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct BlockInput {
    pub economy: EconomyInput,
    pub dispatches: Box<[u32]>,
    pub offset: u32,
}

pub(in crate::simulation) struct SettleBlocks;

#[cube]
impl Kernel for SettleBlocks {
    type Input = BlockInput;

    fn execute(mut input: BlockInput) {
        input.economy.parameters.refresh(&mut input.economy.config);
        let groups =
            input.dispatches[input.offset as usize] * input.dispatches[input.offset as usize + 1];
        let mut group = CUBE_POS as u32;
        while group < groups {
            input.economy.dispatch(group * CUBE_DIM + UNIT_POS);
            if comptime!(input.economy.stage == EconomyStage::GroupRanges) {
                sync_cube();
            }
            group += CUBE_COUNT as u32;
        }
    }
}

pub(in crate::simulation) struct FeedbackBlocks;

#[cube]
impl Kernel for FeedbackBlocks {
    type Input = EconomyInput;

    fn execute(mut input: EconomyInput) {
        input.parameters.refresh(&mut input.config);
        let count = input.control[orders::FEEDBACK_EVENTS_WORD].load();
        let mut id = ABSOLUTE_POS as u32;
        while id < count {
            input.dispatch(id);
            id += CUBE_COUNT as u32 * CUBE_DIM;
        }
    }
}

#[cube]
impl EconomyInput {
    fn dispatch(&mut self, id: u32) {
        let mut view = EconomyView::new(&mut self.state, &self.actors, &self.config);
        let economy = &mut view;
        let config = &self.config;
        let spatial: &mut [u32] = &mut self.spatial;
        let proposals: &mut [u32] = &mut self.proposals;
        let bundles: &mut [u32] = &mut self.bundles;
        let control: &[Atomic<u32>] = &self.control;
        let parameters = &self.parameters;

        let market = market::MarketControl::new(control);
        let guarded = comptime!(
            self.parameters.discovery == Discovery::Indexed && self.stage.requires_open_market()
        );
        if !guarded || market.is_open() {
            match comptime!(self.stage) {
                EconomyStage::RetailOrders => market::distribution::record(
                    economy,
                    control,
                    parameters.traded_good(),
                    id + config.first_firm,
                ),
                EconomyStage::IndexStores => {
                    market::distribution::index_stores(&economy.ledger, bundles, id)
                }
                EconomyStage::InputQuotePlanes => {
                    let quote = id / comptime!(pricing::SEARCH_PLANE);
                    let buyer =
                        config.first_firm + quote / comptime!(pricing::REPLACEMENT_QUOTES as u32);
                    let input = quote % comptime!(pricing::REPLACEMENT_QUOTES as u32);
                    if buyer < config.actors {
                        let price =
                            pricing::ReplacementMarket::new(&*spatial, control, parameters.day)
                                .replacement(
                                    &*economy,
                                    buyer,
                                    input,
                                    comptime!(pricing::SearchLanes::Plane),
                                );
                        if UNIT_POS_PLANE == 0 {
                            proposals[quote as usize] = price;
                        }
                    }
                }
                EconomyStage::InputQuotes | EconomyStage::ApplyInputQuotes => {
                    let buyer =
                        config.first_firm + id / comptime!(pricing::REPLACEMENT_QUOTES as u32);
                    let input = id % comptime!(pricing::REPLACEMENT_QUOTES as u32);
                    if buyer < config.actors {
                        if comptime!(self.stage == EconomyStage::InputQuotes) {
                            proposals[id as usize] =
                                pricing::ReplacementMarket::new(&*spatial, control, parameters.day)
                                    .replacement(
                                        &*economy,
                                        buyer,
                                        input,
                                        comptime!(pricing::SearchLanes::Single),
                                    );
                        } else {
                            let quote = proposals[id as usize];
                            if quote > 0 {
                                economy.ledger.set_number_at(
                                    pricing::replacement_field(input),
                                    buyer,
                                    quote,
                                );
                            }
                        }
                    }
                }
                EconomyStage::MarketBoundary => {
                    if id == 0 {
                        control[LATCH_WORD].store(control[FAULT_WORD].load());
                    }
                }
                EconomyStage::ProposeCompact | EconomyStage::ProposeRetainedCompact => {
                    let actor = (id + parameters.settlement_rotation) % max(parameters.count, 1);
                    let peer = proposals::propose(
                        economy,
                        &*spatial,
                        proposals,
                        control,
                        parameters,
                        select(id < parameters.count, actor, config.actors),
                        comptime!(match self.stage {
                            EconomyStage::ProposeRetainedCompact =>
                                employment::LaborRound::Retained,
                            _ => employment::LaborRound::Vacancies,
                        }),
                    );
                    orders::compact_proposal(peer, bundles, parameters, id);
                }
                EconomyStage::GroupCompactFill => {
                    if control[FAULT_WORD].load() == 0 {
                        orders::compact_fill(proposals, bundles, control, parameters, id);
                    }
                }
                EconomyStage::GroupRadixLocal => {
                    orders::radix_local(bundles, control, parameters, id)
                }
                EconomyStage::GroupRadixScatter => {
                    orders::radix_scatter(bundles, control, parameters, id)
                }
                EconomyStage::SupplierRanges => {
                    orders::OrderRanges::new(bundles, control, parameters)
                        .record_supplier(&*spatial, config, id)
                }
                EconomyStage::GroupRanges => {
                    if control[FAULT_WORD].load() == 0 {
                        orders::OrderRanges::new(bundles, control, parameters)
                            .record_order(config, id);
                    }
                }
                EconomyStage::ClearFeedback => {
                    if id < control.len() as u32 {
                        control[id as usize].store(0);
                    }
                }
                EconomyStage::RecordFeedback => feedback::record_feedback(
                    economy, &*spatial, proposals, bundles, control, parameters, id,
                ),
                EconomyStage::ApplyFeedback => {
                    feedback::apply_feedback(&mut economy.ledger, control, id)
                }
                EconomyStage::IndexCount => {
                    indexing::index_count(&*economy, spatial, bundles, parameters, id)
                }
                EconomyStage::IndexOffsets => {
                    indexing::index_offsets(config, spatial, bundles, parameters, id)
                }
                EconomyStage::IndexFill => {
                    indexing::index_fill(config, spatial, bundles, parameters, id)
                }
                EconomyStage::IndexPrices => {
                    indexing::index_prices(&*economy, spatial, parameters.traded_good())
                }
                EconomyStage::FirmRent => rent::collect(economy, control, id, rent::Tenants::Firms),
                EconomyStage::HouseholdRent => {
                    rent::collect(economy, control, id, rent::Tenants::Households)
                }
                EconomyStage::Local => phases::ActorDay::new(id, parameters.day, control).advance(
                    economy,
                    &*bundles,
                    proposals,
                    comptime!(parameters.phase),
                    comptime!(parameters.commercial_metrics),
                ),
                EconomyStage::Propose => {
                    proposals::propose(
                        economy,
                        &*spatial,
                        proposals,
                        control,
                        parameters,
                        id,
                        comptime!(employment::LaborRound::FromClock),
                    );
                }
                EconomyStage::MarketActivity => {
                    market.record_activity(&*proposals, config.actors, id)
                }
                EconomyStage::Construct => construct(
                    economy,
                    proposals,
                    bundles,
                    control,
                    parameters,
                    id,
                    comptime!(EventStorage::Buffer),
                ),
                EconomyStage::GroupInitialize
                | EconomyStage::GroupSort
                | EconomyStage::GroupMerge
                | EconomyStage::SettleInputTile
                | EconomyStage::GroupExecute
                | EconomyStage::GroupRemainder => {
                    let mut orders =
                        groups::GroupedOrders::new(proposals, bundles, control, parameters);
                    orders.dispatch(economy, comptime!(self.stage), id);
                }
                EconomyStage::GroupPrepare => actor_settlement(
                    economy,
                    proposals,
                    bundles,
                    control,
                    parameters,
                    id,
                    comptime!(Posting::CheckActor),
                ),
                EconomyStage::GroupFinalize | EconomyStage::FinalizeFixedWages => {
                    if comptime!(self.stage == EconomyStage::FinalizeFixedWages)
                        && id < orders::active(control, parameters)
                    {
                        let count = self.parameters.count;
                        let peer = WordWindow::at(&*bundles, parameters.sort_source).get(id);
                        if id
                            >= bundles
                                [scratch_slot(ScratchRegion::FILL_CURSORS, count, peer) as usize]
                        {
                            let actor =
                                WordWindow::at(&*bundles, parameters.sort_source).get(count + id);
                            let prior = KernelEventStatus::load(
                                bundles,
                                scratch_slot(ScratchRegion::Statuses, count, actor),
                            );
                            let mut status =
                                KernelEventStatus::new(comptime!(EventStatus::Rejected));
                            if prior.contains(comptime!(EventStatus::Faulted)) {
                                status.set(comptime!(EventStatus::Faulted));
                            }
                            status.store(
                                bundles,
                                scratch_slot(ScratchRegion::Statuses, count, actor),
                            );
                            proposals[(actor + parameters.offset) as usize
                                * ProposalLayout::WORDS
                                + ProposalLayout::QUANTITY_HIGH] = 0;
                        }
                    }
                    actor_settlement(
                        economy,
                        proposals,
                        bundles,
                        control,
                        parameters,
                        id,
                        comptime!(Posting::ApplyActor),
                    );
                }
                EconomyStage::CapFuelOrders => households::consumption::cap_fuel_order(
                    &economy.ledger,
                    proposals,
                    control,
                    parameters,
                    id,
                ),
                EconomyStage::Inspect => economy.ledger.inspect(proposals, parameters, id),
            }
        }
    }
}
