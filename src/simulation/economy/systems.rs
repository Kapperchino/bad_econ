use super::*;
use crate::simulation::system::{Kernel, Partitioning};

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct EconomyInput {
    pub state: Box<[u32]>,
    pub actors: Box<[u32]>,
    pub config: EconomySettings,
    pub tables: MarketTables,
    pub spatial: Box<[u32]>,
    pub proposals: Box<[u32]>,
    pub bundles: Box<[u32]>,
    pub control: Box<[u32]>,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub stage: EconomyStage,
}

#[derive(CubeType)]
pub(in crate::simulation) struct EconomyTiles {
    pub state: Words,
    pub actors: ActorTable,
    pub config: EconomyConfig,
    pub tables: MarketTables,
    pub spatial: Words,
    pub proposals: Words,
    pub bundles: Words,
    pub control: Box<[u32]>,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub stage: EconomyStage,
}

#[cube]
impl EconomyTiles {
    pub fn of(input: EconomyInput) -> EconomyTiles {
        EconomyTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            spatial: Words::buffer(&input.spatial),
            proposals: Words::buffer(&input.proposals),
            bundles: Words::buffer(&input.bundles),
            control: input.control,
            parameters: input.parameters,
            stage: comptime!(input.stage),
        }
    }
}

pub(in crate::simulation) struct EconomySystem;

#[cube]
impl Kernel for EconomySystem {
    type Input = EconomyInput;

    fn execute(input: EconomyInput, space: &Partitioning) {
        let mut economy = EconomyTiles::of(input);
        economy.parameters.refresh(&mut economy.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                economy.dispatch(members.item, &members);
            }
        }
    }
}

#[cube]
impl EconomyTiles {
    fn dispatch(&mut self, id: u32, members: &Members) {
        let mut view = EconomyView::new(&self.state, &self.actors, &self.config);
        let economy = &mut view;
        let config = &self.config;
        let tables = &mut self.tables;
        let spatial = &mut self.spatial;
        let proposals = &mut self.proposals;
        let bundles = &mut self.bundles;
        let control: &mut [u32] = &mut self.control;
        let parameters = &self.parameters;

        let guarded = comptime!(
            self.parameters.discovery == Discovery::Indexed && self.stage.requires_open_market()
        );
        if !guarded || market::is_open(&*control) {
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
                        let price = pricing::ReplacementMarket::new(&*spatial, parameters.day)
                            .replacement(
                                tables,
                                control,
                                &*economy,
                                buyer,
                                input,
                                comptime!(pricing::SearchLanes::Plane),
                            );
                        if UNIT_POS_PLANE == 0 {
                            proposals.set(quote, price);
                        }
                    }
                }
                EconomyStage::InputQuotes | EconomyStage::ApplyInputQuotes => {
                    let buyer =
                        config.first_firm + id / comptime!(pricing::REPLACEMENT_QUOTES as u32);
                    let input = id % comptime!(pricing::REPLACEMENT_QUOTES as u32);
                    if buyer < config.actors {
                        if comptime!(self.stage == EconomyStage::InputQuotes) {
                            proposals.set(
                                id,
                                pricing::ReplacementMarket::new(&*spatial, parameters.day)
                                    .replacement(
                                        tables,
                                        control,
                                        &*economy,
                                        buyer,
                                        input,
                                        comptime!(pricing::SearchLanes::Single),
                                    ),
                            );
                        } else {
                            let quote = proposals.get(id);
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
                        control[LATCH_WORD] = KernelFaults::load(&*control).bits();
                    }
                }
                EconomyStage::ProposeCompact | EconomyStage::ProposeRetainedCompact => {
                    let actor = (id + parameters.settlement_rotation) % max(parameters.count, 1);
                    let peer = proposals::propose(
                        tables,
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
                        members,
                    );
                    orders::compact_proposal(peer, bundles, parameters, id, members);
                }
                EconomyStage::GroupCompactFill => {
                    if KernelFaults::load(&*control).is_empty() {
                        orders::compact_fill(proposals, bundles, control, parameters, id, members);
                    }
                }
                EconomyStage::GroupRadixLocal => {
                    orders::radix_local(bundles, &*control, parameters, id, members)
                }
                EconomyStage::GroupRadixScatter => {
                    orders::radix_scatter(bundles, &*control, parameters, id, members)
                }
                EconomyStage::SupplierRanges => orders::OrderRanges::new(bundles, parameters)
                    .count_ranges(
                        &*control,
                        &*spatial,
                        config,
                        id,
                        comptime!(orders::RangeTable::Suppliers),
                        members,
                    ),
                EconomyStage::ScanSupplierRanges => orders::OrderRanges::new(bundles, parameters)
                    .scan_ranges(
                        control,
                        &*spatial,
                        config,
                        comptime!(orders::RangeTable::Suppliers),
                        members,
                    ),
                EconomyStage::SupplierRangesFill => orders::OrderRanges::new(bundles, parameters)
                    .fill_ranges(
                        &*control,
                        &*spatial,
                        config,
                        id,
                        comptime!(orders::RangeTable::Suppliers),
                        members,
                    ),
                EconomyStage::GroupRanges => {
                    if KernelFaults::load(&*control).is_empty() {
                        orders::OrderRanges::new(bundles, parameters).count_ranges(
                            &*control,
                            &*spatial,
                            config,
                            id,
                            comptime!(orders::RangeTable::Orders),
                            members,
                        );
                    }
                }
                EconomyStage::ScanOrderRanges => {
                    if KernelFaults::load(&*control).is_empty() {
                        orders::OrderRanges::new(bundles, parameters).scan_ranges(
                            control,
                            &*spatial,
                            config,
                            comptime!(orders::RangeTable::Orders),
                            members,
                        );
                    }
                }
                EconomyStage::GroupRangesFill => {
                    if KernelFaults::load(&*control).is_empty() {
                        orders::OrderRanges::new(bundles, parameters).fill_ranges(
                            &*control,
                            &*spatial,
                            config,
                            id,
                            comptime!(orders::RangeTable::Orders),
                            members,
                        );
                    }
                }
                EconomyStage::SupplierRangesJoin => orders::OrderRanges::new(bundles, parameters)
                    .join_ranges(
                        control,
                        &*spatial,
                        config,
                        id,
                        comptime!(orders::RangeTable::Suppliers),
                        members,
                    ),
                EconomyStage::GroupRangesJoin => {
                    if KernelFaults::load(&*control).is_empty() {
                        orders::OrderRanges::new(bundles, parameters).join_ranges(
                            control,
                            &*spatial,
                            config,
                            id,
                            comptime!(orders::RangeTable::Orders),
                            members,
                        );
                    }
                }
                EconomyStage::QueueRangesJoin => orders::OrderRanges::new(bundles, parameters)
                    .join_ranges(
                        control,
                        &*spatial,
                        config,
                        id,
                        comptime!(orders::RangeTable::Queue),
                        members,
                    ),
                EconomyStage::QueueRanges => orders::OrderRanges::new(bundles, parameters)
                    .count_ranges(
                        &*control,
                        &*spatial,
                        config,
                        id,
                        comptime!(orders::RangeTable::Queue),
                        members,
                    ),
                EconomyStage::ScanQueueRanges => orders::OrderRanges::new(bundles, parameters)
                    .scan_ranges(
                        control,
                        &*spatial,
                        config,
                        comptime!(orders::RangeTable::Queue),
                        members,
                    ),
                EconomyStage::QueueRangesFill => orders::OrderRanges::new(bundles, parameters)
                    .fill_ranges(
                        &*control,
                        &*spatial,
                        config,
                        id,
                        comptime!(orders::RangeTable::Queue),
                        members,
                    ),
                EconomyStage::ClearFeedback => {
                    if id < control.len() as u32 {
                        control[id as usize] = 0;
                    }
                }
                EconomyStage::RecordFeedback => {}
                EconomyStage::ApplyFeedback => {
                    feedback::apply_feedback(&mut economy.ledger, &*control, id)
                }
                EconomyStage::IndexCount => indexing::index_count(
                    tables, &*economy, spatial, bundles, parameters, id, members,
                ),
                EconomyStage::IndexOffsets => {
                    indexing::index_offsets(config, spatial, bundles, parameters, id, members)
                }
                EconomyStage::IndexFill => {
                    indexing::index_fill(config, spatial, bundles, parameters, id, members)
                }
                EconomyStage::IndexPrices => {
                    indexing::index_prices(&*economy, spatial, parameters.traded_good(), members)
                }
                EconomyStage::FirmRent => rent::collect(economy, control, id, rent::Tenants::Firms),
                EconomyStage::HouseholdRent => {
                    rent::collect(economy, control, id, rent::Tenants::Households)
                }
                EconomyStage::Local => phases::ActorDay::new(id, parameters.day).advance(
                    tables,
                    control,
                    economy,
                    &*bundles,
                    proposals,
                    comptime!(parameters.phase),
                    comptime!(parameters.commercial_metrics),
                ),
                EconomyStage::Propose => {
                    proposals::propose(
                        tables,
                        economy,
                        &*spatial,
                        proposals,
                        control,
                        parameters,
                        id,
                        comptime!(employment::LaborRound::FromClock),
                        members,
                    );
                }
                EconomyStage::MarketActivity => {
                    market::record_activity(control, &*proposals, 0u32, config.actors, members)
                }
                EconomyStage::ConstructedCount => market::record_activity(
                    control,
                    &*proposals,
                    parameters.offset,
                    parameters.offset + parameters.count,
                    members,
                ),
                EconomyStage::Construct => {
                    let mut event = LocalWords::new(EVENT_WORDS);
                    construct(
                        tables, economy, proposals, &mut event, control, parameters, id,
                    );
                    if id < parameters.count {
                        events::store_event(&event, bundles, id);
                    }
                }
                EconomyStage::GroupInitialize
                | EconomyStage::ScanInitialize
                | EconomyStage::GroupInitializeFill
                | EconomyStage::GroupSort
                | EconomyStage::GroupMerge
                | EconomyStage::SettleInputTile
                | EconomyStage::GroupExecute
                | EconomyStage::GroupRemainder => {
                    let mut orders = groups::GroupedOrders::new(proposals, bundles, parameters);
                    orders.dispatch(control, tables, economy, comptime!(self.stage), id, members);
                }
                EconomyStage::GroupPrepare => actor_settlement(
                    tables,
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
                        && id < orders::active(&*control, parameters)
                    {
                        let count = self.parameters.count;
                        let peer = WordWindow::at(&*bundles, parameters.sort_source).get(id);
                        if id >= bundles.get(scratch_slot(ScratchRegion::FILL_CURSORS, count, peer))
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
                            proposals.set(
                                (actor + parameters.offset)
                                    * comptime!(ProposalLayout::WORDS as u32)
                                    + comptime!(ProposalLayout::QUANTITY_HIGH as u32),
                                0,
                            );
                        }
                    }
                    actor_settlement(
                        tables,
                        economy,
                        proposals,
                        bundles,
                        control,
                        parameters,
                        id,
                        comptime!(Posting::ApplyActor),
                    );
                }
                EconomyStage::FoldRangeEvidence => {
                    let jobs = orders::job_count(&*control, RANGE_SLOTS_WORD);
                    settlement::fold_evidence(bundles, control, parameters.count, jobs, members)
                }
                EconomyStage::FoldOrderEvidence => {
                    let active = orders::active(&*control, parameters);
                    settlement::fold_evidence(bundles, control, parameters.count, active, members)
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
