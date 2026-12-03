use super::{ranking::MatchSelection, *};

#[cube]
impl SearchInput {
    pub(super) fn match_suppliers(&mut self) {
        let source = comptime!(match self.program.stage {
            SearchStage::SearchStapleFirms => index::SupplySource::Listed,
            SearchStage::SearchInputOffers => self.program.input_offers,
            SearchStage::SearchIndexed => index::SupplySource::Index,
            SearchStage::SearchGrain => index::SupplySource::Grain,
            _ => index::SupplySource::State,
        });
        let mut view = EconomyView::new(&mut self.state, &self.actors, &self.config);
        let economy = &mut view;
        let parameters = &self.parameters;
        let spatial: &mut [u32] = &mut self.spatial;
        let proposals: &mut [u32] = &mut self.proposals;
        let searches: &mut [u32] = &mut self.searches;
        let successes: &[Atomic<u32>] = &self.successes;
        let scratch: &[u32] = &self.scratch;
        let control: &[Atomic<u32>] = &self.control;
        let suppliers = comptime!(self.program.suppliers);
        let collection = comptime!(self.program.collection);
        let config = economy.ledger.config;
        let retry = comptime!(self.program.buyers == SearchBuyers::BrokerRetries);
        let jobs = if retry {
            exchange::retries(config)
        } else {
            orders::job_count(
                control,
                comptime!(match self.program.stage {
                    SearchStage::SearchUnmatched | SearchStage::SearchStapleFirms => UNMATCHED_WORD,
                    _ => SEARCHES_WORD,
                }),
            )
        };
        let mut job = grid_cube() as u32;
        while job < jobs {
            let id = if retry {
                exchange::queued(config, job)
            } else {
                match comptime!(self.program.stage) {
                    SearchStage::SearchUnmatched | SearchStage::SearchStapleFirms => {
                        Columns::<InputColumn>::new(&*searches, config.actors)
                            .get(InputColumn::Unmatched, job)
                    }
                    _ => Columns::<SearchColumn>::new(&*searches, config.actors)
                        .get(SearchColumn::Jobs, job),
                }
            };
            let demand = BuyerDemand::load(&*searches, config.actors, id);
            let wanted = demand.wanted;
            let purchasing_power = demand.purchasing_power;
            let mut input_target = zero();
            if comptime!(matches!(parameters.market, MarketFlag::Input(_))) {
                input_target = candidates::input_target(&*economy, parameters, id, wanted);
            }
            let location = BuyerLocation::new(&economy.actors, config, id);
            let buyer_access = location.access;
            let radius = config.search_radius;
            let maximum_delivery_cost = times32(
                max(ceildiv(radius, config.shipment_speed), 1),
                config.delivery_penalty,
            );
            let columns = SearchAxis::for_suppliers(location.x, config, suppliers);
            let rows = SearchAxis::for_suppliers(location.y, config, suppliers);
            let side = config.spatial_side;
            let buyer = MatchingBuyer {
                id,
                demand,
                input_target,
                access: buyer_access,
                maximum_delivery_cost,
            };
            let mut selection =
                MatchSelection::new(comptime!(parameters.market), parameters.supplier_limit());
            let lanes = comptime!(match source {
                index::SupplySource::Index =>
                    crate::simulation::gpu::device::MAX_WORKGROUP_SIZE as usize,
                _ => 32usize,
            });
            let mut candidates = CandidateTile::new(lanes, comptime!(parameters.market));
            let mut y = rows.first;
            if comptime!(matches!(parameters.market, MarketFlag::Input(_)))
                && proposals[id as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR]
                    != NO_ACTOR
            {
                let slot = id as usize * ProposalLayout::WORDS;
                selection.proposal.peer = proposals[slot + ProposalLayout::ACTOR];
                selection.proposal.trip = proposals[slot + ProposalLayout::DISTANCE];
                selection.proposal.quantity = ticks(
                    proposals[slot + ProposalLayout::QUANTITY_LOW],
                    proposals[slot + ProposalLayout::QUANTITY_HIGH],
                );
                if retry {
                    selection.score = exchange::fallback_score(config, id);
                    if equal(selection.score, ticks(u32::MAX, u32::MAX)) {
                        selection.proposal.peer = NO_ACTOR;
                    }
                } else if economy.actors.kind(id).is_household()
                    || pricing::distributor(&economy.ledger, id)
                {
                    selection.score = selection
                        .proposal
                        .input_score(&*economy, parameters, id, wanted);
                } else {
                    if comptime!(matches!(
                        config.commercial_networks,
                        crate::domain::enterprise::CommercialNetworks::Enabled
                            | crate::domain::enterprise::CommercialNetworks::Relationships
                            | crate::domain::enterprise::CommercialNetworks::Information
                    )) {
                        selection.score = selection
                            .proposal
                            .input_score(&*economy, parameters, id, wanted);
                    }
                    let mut complete = true;
                    if exchange::commercial_input(config, parameters, id) {
                        complete = !lt(
                            exchange::congestion::expected(
                                selection.proposal.quantity,
                                exchange::congestion::risk(config, id, selection.proposal.peer),
                            ),
                            wanted,
                        );
                    }
                    y = select(complete, side, y);
                }
            }
            let mut broker = no_actor();
            let mut broker_score = zero();
            let mut compare_market = false;
            if comptime!(
                matches!(
                    config.commercial_networks,
                    crate::domain::enterprise::CommercialNetworks::Enabled
                        | crate::domain::enterprise::CommercialNetworks::Relationships
                        | crate::domain::enterprise::CommercialNetworks::Information
                ) && matches!(
                    parameters.market,
                    MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
                )
            ) {
                let commercial = exchange::consider(&*economy, parameters, &buyer, &mut selection);
                broker = commercial.broker;
                broker_score = commercial.score;
                compare_market = commercial.compare_market;
                if commercial.complete {
                    y = side;
                }
            }
            if y <= rows.last {
                let complete = wholesale::consider(
                    &*economy,
                    control,
                    parameters,
                    id,
                    wanted,
                    purchasing_power,
                    &mut selection.proposal,
                    &mut selection.score,
                    comptime!(wholesale::RegionSearch::Workgroup),
                );
                if complete && !compare_market {
                    y = side;
                }
            }
            if comptime!(source == index::SupplySource::Grain)
                && selection.proposal.peer == NO_ACTOR
            {
                let trade = grain::search(
                    &*economy,
                    &*spatial,
                    &*searches,
                    scratch,
                    control,
                    parameters,
                    id,
                    wanted,
                    purchasing_power,
                    buyer_access,
                );
                selection.proposal.peer = trade.seller;
                selection.proposal.quantity = trade.quantity;
                selection.proposal.trip = trade.trip;
                selection.score = trade.score;
                y = side;
            }
            if comptime!(
                source == index::SupplySource::Index
                    && matches!(parameters.market, MarketFlag::Input(_))
            ) && parameters.traded_good() == Good::Bread as u32
                && lt(
                    purchasing_power,
                    ticks(control[MINIMUM_QUOTE_WORD].load(), 0),
                )
            {
                y = side;
            }
            while y <= rows.last && selection.considered < selection.limit {
                let mut x = columns.first;
                while x <= columns.last && selection.considered < selection.limit {
                    let cell = y * side + x;
                    let begin = supplier_start(&*economy, &*spatial, parameters, cell);
                    let end = spatial[(cell + 1) as usize];
                    let length = end - begin;
                    let limit = begin + supplier_samples(config, parameters, length);
                    let stride = supplier_stride(&economy.actors, parameters, id, length);
                    let mut cursor = (parameters.settlement_rotation + id) % max(length, 1);
                    let mut j = begin;
                    if columns.distance_to(x) + rows.distance_to(y) > radius {
                        j = end;
                    }
                    while j < limit && selection.considered < selection.limit {
                        let previous = j;
                        let mut skipped = 0u32;
                        if comptime!(
                            matches!(
                                parameters.market,
                                MarketFlag::Consumer(_) | MarketFlag::Household
                            ) || source == index::SupplySource::Index
                        ) && stride == 1
                        {
                            let rotated = begin + cursor;
                            let block = rotated / index::BLOCK;
                            let unavailable = index::SupplierBlock::new(scratch, config, block)
                                .skip(
                                    &location,
                                    purchasing_power,
                                    selection.proposal.peer,
                                    selection.fallback_score,
                                    u32::cast_from(
                                        selection.seen_supply
                                            || comptime!(
                                                parameters.market != MarketFlag::Household
                                            ),
                                    ),
                                );
                            skipped = select(
                                unavailable,
                                min(min((block + 1) * index::BLOCK, end) - rotated, end - j),
                                0,
                            );
                        }
                        if comptime!(
                            source == index::SupplySource::Index
                                && matches!(parameters.market, MarketFlag::Input(_))
                        ) && stride == 1
                            && !economy.actors.kind(id).is_household()
                            && selection.proposal.peer != NO_ACTOR
                            && input_target.extract(HIGH_WORD) == 0
                        {
                            let rotated = begin + cursor;
                            let block = rotated / index::BLOCK;
                            let supplier_block = index::SupplierBlock::new(scratch, config, block);
                            let upper = ticks(supplier_block.maximum_available(), 0);
                            let mut inferior = lt(upper, selection.proposal.quantity);
                            if equal(upper, selection.proposal.quantity) {
                                let price_floor = supplier_block
                                    .partial_input_price_floor(&location, maximum_delivery_cost);
                                inferior = price_floor >= selection.score.extract(LOW_WORD);
                            }
                            inferior = inferior && lt(upper, input_target);
                            skipped = max(
                                skipped,
                                select(
                                    inferior,
                                    min(min((block + 1) * index::BLOCK, end) - rotated, limit - j),
                                    0,
                                ),
                            );
                        }
                        if parameters.traded_good() == Good::Bread as u32 && stride == 1 {
                            let rotated = begin + cursor;
                            let block = rotated / DISCOVERY_BLOCK;
                            let quote =
                                spatial[(3 * (side * side + 1 + config.actors) + block) as usize];
                            let unaffordable = select(
                                lt(purchasing_power, ticks(quote, 0)),
                                min(min((block + 1) * DISCOVERY_BLOCK, end) - rotated, end - j),
                                0,
                            );
                            let visibility = select(unaffordable > skipped, unaffordable, 0);
                            skipped = max(skipped, unaffordable);
                            let mut offset = 0u32;
                            while offset < visibility && !selection.seen_supply {
                                let mut offered = 0u32;
                                if offset + UNIT_POS < visibility {
                                    let seller = spatial
                                        [(side * side + 1 + rotated + offset + UNIT_POS) as usize];
                                    let supply = index::Supply::for_search(
                                        &*economy,
                                        scratch,
                                        parameters,
                                        rotated + offset + UNIT_POS,
                                        seller,
                                        source,
                                    );
                                    offered = u32::cast_from(
                                        economy.actors.distance(id, seller) <= radius
                                            && supply.offered,
                                    );
                                }
                                let visible =
                                    parallel::reduce::<u32>(offered, comptime!(Reduction::Sum));
                                sync_cube();
                                selection.seen_supply = visible > 0;
                                offset += CUBE_DIM;
                            }
                        }
                        if skipped == 0 {
                            let initial_width = select(
                                comptime!(matches!(parameters.market, MarketFlag::Input(_)))
                                    && parameters.traded_good() == Good::Grain as u32,
                                32u32,
                                8u32,
                            );
                            let width = select(j == begin, initial_width, CUBE_DIM);
                            let lane = UNIT_POS as usize;
                            candidates.clear_faults(lane, comptime!(parameters.market));
                            let window = CandidateWindow {
                                width,
                                start: j,
                                limit,
                            };
                            let mut offer = Candidate::empty();
                            let mut firm = no_actor();
                            if window.includes_lane() {
                                let rotated = begin + (cursor + UNIT_POS * stride) % max(length, 1);
                                firm = spatial[(side * side + 1 + rotated) as usize];
                                let supply = index::Supply::for_search(
                                    &*economy, scratch, parameters, rotated, firm, source,
                                );
                                offer.replace(candidates.evaluate(
                                    &*economy, parameters, &buyer, &selection, firm, &supply,
                                    source,
                                ));
                            }
                            candidates.store(lane, &offer, firm);
                            if comptime!(source == index::SupplySource::Index) {
                                sync_storage();
                            } else {
                                sync_cube();
                            }
                            let mut cooperative = false;
                            if comptime!(source == index::SupplySource::Index) {
                                cooperative = CUBE_DIM >= 32;
                                if cooperative {
                                    selection.rank_indexed(
                                        &candidates,
                                        &offer,
                                        parameters,
                                        &window,
                                    );
                                }
                            }
                            if comptime!(
                                source != index::SupplySource::Index
                                    && parameters.scan
                                        == crate::simulation::parallel::ScanMode::Plane
                            ) {
                                cooperative = CUBE_DIM <= PLANE_DIM;
                                if cooperative {
                                    selection.rank_plane(
                                        &candidates,
                                        &offer,
                                        firm,
                                        parameters,
                                        control,
                                        &window,
                                    );
                                }
                            }
                            if !cooperative {
                                selection.rank_serial(
                                    &mut candidates,
                                    parameters,
                                    control,
                                    &window,
                                );
                            }
                            sync_cube();
                            j += width;
                        }
                        j += skipped;
                        cursor = (cursor + (j - previous) * stride) % max(length, 1);
                    }
                    x += 1;
                }
                y += 1;
            }
            if UNIT_POS == 0 {
                let mut missing_supply = false;
                if selection.proposal.peer == NO_ACTOR && selection.fallback.peer != NO_ACTOR {
                    selection.proposal.peer = selection.fallback.peer;
                    selection.proposal.quantity = selection.fallback.quantity;
                    selection.proposal.trip = selection.fallback.trip;
                    missing_supply = true;
                }
                if comptime!(matches!(parameters.market, MarketFlag::Consumer(_)))
                    && selection.proposal.peer != NO_ACTOR
                {
                    let supply = index::Supply::new(
                        &*economy,
                        selection.proposal.peer,
                        parameters.traded_good(),
                    );
                    let affordable =
                        minimum(wanted, divide(purchasing_power, max(supply.quote, 1)));
                    selection.proposal.quantity = select(
                        missing_supply,
                        affordable,
                        minimum(affordable, supply.available),
                    );
                }
                if comptime!(parameters.market == MarketFlag::Household) {
                    let result = FoodSearchResult {
                        seller: selection.proposal.peer,
                        seen_supply: selection.seen_supply,
                        used_fallback: missing_supply,
                    };
                    result.record(&mut economy.ledger, id, wanted, purchasing_power);
                }
                let deferred = broker < config.actors
                    && (selection.proposal.peer == NO_ACTOR
                        || missing_supply
                        || lt(broker_score, selection.score));
                let paid = deferred
                    && comptime!(
                        config.commercial_networks
                            == crate::domain::enterprise::CommercialNetworks::Enabled
                    );
                if comptime!(
                    config.commercial_networks
                        == crate::domain::enterprise::CommercialNetworks::Information
                ) && deferred
                {
                    let introduced = exchange::introduction(config, &economy.actors, id, broker);
                    selection.proposal.peer = introduced.peer;
                    selection.proposal.trip = introduced.trip;
                    selection.proposal.quantity = introduced.quantity;
                }
                if paid || retry {
                    exchange::save_fallback(
                        config,
                        id,
                        select(
                            missing_supply || selection.proposal.peer == NO_ACTOR,
                            ticks(u32::MAX, u32::MAX),
                            selection.score,
                        ),
                    );
                }
                if paid {
                    exchange::mark(
                        config,
                        parameters,
                        control,
                        id,
                        broker,
                        comptime!(self.program.buyers),
                        comptime!(self.program.allocation_reference),
                    );
                }
                selection.proposal.store(proposals, id);
                if !retry && !paid && selection.proposal.peer != NO_ACTOR {
                    let delivery = railway::DeliveryRequest {
                        buyer: id,
                        seller: selection.proposal.peer,
                        trip: selection.proposal.trip,
                        buyer_access,
                    };
                    record_purchase(
                        config,
                        &economy.actors,
                        searches,
                        successes,
                        control,
                        parameters,
                        id,
                        &delivery,
                        selection.proposal.quantity,
                        comptime!(collection),
                    );
                }
            }
            sync_cube();
            job += grid_cubes() as u32;
        }
    }
}

#[cube]
pub(super) fn record_purchase(
    config: &EconomyConfig,
    actors: &ActorTable<'_>,
    searches: &mut [u32],
    successes: &[Atomic<u32>],
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    id: u32,
    delivery: &railway::DeliveryRequest,
    quantity: Ticks,
    #[comptime] collection: OrderCollection,
) {
    if comptime!(matches!(
        parameters.market,
        MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
    )) && config.railway.has_routes()
        && !actors.kind(id).is_household()
        && control[INPUT_RAIL_WORD].load() == 0
        && delivery.may_book(config)
    {
        control[INPUT_RAIL_WORD].store(1);
    }
    if comptime!(matches!(
        collection,
        OrderCollection::InputTile | OrderCollection::InputQueue
    )) {
        let slot = control[CONSTRUCTED_EVENTS_WORD].fetch_add(1);
        if comptime!(collection == OrderCollection::InputQueue)
            || slot < comptime!(sorting::INPUT_TILE as u32)
        {
            ColumnsMut::<InputColumn>::new(searches, config.actors).set(
                InputColumn::InputBuyers,
                slot,
                id,
            );
        }
    }
    if comptime!(collection != OrderCollection::InputQueue) {
        record_success(&*searches, successes, parameters, id);
    }
    record_wide_order(control, parameters, quantity);
}
