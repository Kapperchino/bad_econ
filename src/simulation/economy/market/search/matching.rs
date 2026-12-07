use super::{ranking::MatchSelection, *};

#[cube]
impl SearchTiles {
    pub(super) fn match_suppliers(&mut self, #[comptime] plan: MatchPlan, members: &Members) {
        let source = comptime!(plan.source);
        let mut view = EconomyView::new(&self.state, &self.actors, &self.config);
        let economy = &mut view;
        let parameters = &self.parameters;
        let spatial = &mut self.spatial;
        let proposals = &mut self.proposals;
        let searches = &mut self.searches;
        let successes: &mut [u32] = &mut self.successes;
        let scratch = &mut self.scratch;
        let control: &mut [u32] = &mut self.control;
        let suppliers = comptime!(self.program.suppliers);
        let collection = comptime!(self.program.collection);
        let config = economy.ledger.config;
        let retry = comptime!(self.program.buyers == SearchBuyers::BrokerRetries);
        let jobs = if retry {
            exchange::retries(config, &self.tables)
        } else {
            orders::job_count(&*control, comptime!(plan.queue.count_word()))
        };
        let job = members.group;
        if !retry {
            open_purchases(
                scratch,
                &*control,
                config.actors,
                comptime!(collection),
                members,
            );
        }
        if job < jobs {
            let id = if retry {
                exchange::queued(config, &self.tables, job)
            } else {
                queued_buyer(&*searches, config.actors, job, comptime!(plan.queue))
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
            let maximum_delivery_cost = times32(road_days(config, radius), config.delivery_penalty);
            let columns = SearchAxis::for_suppliers(location.x, config, suppliers);
            let rows = SearchAxis::for_suppliers(location.y, config, suppliers);
            let side = config.spatial_side;
            let sellers = SpatialView::new(&*spatial, config);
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
            let slot = id * comptime!(ProposalLayout::WORDS as u32);
            if comptime!(matches!(parameters.market, MarketFlag::Input(_)))
                && proposals.get(slot + comptime!(ProposalLayout::ACTOR as u32)) != NO_ACTOR
            {
                selection.proposal.peer =
                    proposals.get(slot + comptime!(ProposalLayout::ACTOR as u32));
                selection.proposal.trip =
                    proposals.get(slot + comptime!(ProposalLayout::DISTANCE as u32));
                selection.proposal.quantity = ticks(
                    proposals.get(slot + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                    proposals.get(slot + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                );
                if retry {
                    selection.score = exchange::fallback_score(config, &self.tables, id);
                    if equal(selection.score, ticks(u32::MAX, u32::MAX)) {
                        selection.proposal.peer = NO_ACTOR;
                    }
                } else if economy.actors.kind(id).is_household()
                    || pricing::distributor(&economy.ledger, id)
                {
                    selection.score = selection.proposal.input_score(
                        &self.tables,
                        &*economy,
                        parameters,
                        id,
                        wanted,
                    );
                } else {
                    if comptime!(!config.commercial_networks.is_disabled()) {
                        selection.score = selection.proposal.input_score(
                            &self.tables,
                            &*economy,
                            parameters,
                            id,
                            wanted,
                        );
                    }
                    let mut complete = true;
                    if exchange::commercial_input(config, &self.tables, parameters, id) {
                        complete = !lt(
                            exchange::congestion::expected(
                                selection.proposal.quantity,
                                exchange::congestion::risk(
                                    config,
                                    &self.tables,
                                    id,
                                    selection.proposal.peer,
                                ),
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
                !config.commercial_networks.is_disabled()
                    && matches!(
                        parameters.market,
                        MarketFlag::Input(
                            InputMarket::Grain | InputMarket::Flour | InputMarket::Other
                        )
                    )
            ) {
                let commercial =
                    exchange::consider(&self.tables, &*economy, parameters, &buyer, &mut selection);
                broker = commercial.broker;
                broker_score = commercial.score;
                compare_market = commercial.compare_market;
                if commercial.complete {
                    y = side;
                }
            }
            if y <= rows.last {
                let complete = wholesale::consider(
                    &mut self.tables,
                    &*economy,
                    control,
                    parameters,
                    id,
                    wanted,
                    purchasing_power,
                    &mut selection.proposal,
                    &mut selection.score,
                    comptime!(wholesale::RegionSearch::Workgroup),
                    members,
                );
                if complete && !compare_market {
                    y = side;
                }
            }
            if comptime!(source == index::SupplySource::Grain)
                && selection.proposal.peer == NO_ACTOR
            {
                let trade = grain::search(
                    &self.tables,
                    &*economy,
                    &*spatial,
                    &*searches,
                    scratch,
                    control,
                    parameters,
                    &buyer,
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
            ) && parameters.traded_good() == good_word(Good::Bread)
                && lt(purchasing_power, ticks(control[MINIMUM_QUOTE_WORD], 0))
            {
                y = side;
            }
            while y <= rows.last && selection.considered < selection.limit {
                let mut x = columns.first;
                while x <= columns.last && selection.considered < selection.limit {
                    let cell = y * side + x;
                    let begin = supplier_start(&*economy, &*spatial, parameters, cell);
                    let end = sellers.cell_end(cell);
                    let length = end - begin;
                    let limit = begin + supplier_samples(config, parameters, length);
                    let stride = supplier_stride(&economy.actors, parameters, id, length);
                    let scan = CellScan {
                        begin,
                        end,
                        limit,
                        length,
                        stride,
                    };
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
                            let rotated = scan.rotated(cursor);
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
                                scan.block_tail(rotated, block, j, index::BLOCK, SkipBound::End),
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
                            let rotated = scan.rotated(cursor);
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
                                    scan.block_tail(
                                        rotated,
                                        block,
                                        j,
                                        index::BLOCK,
                                        SkipBound::Limit,
                                    ),
                                    0,
                                ),
                            );
                        }
                        if parameters.traded_good() == good_word(Good::Bread) && stride == 1 {
                            let rotated = scan.rotated(cursor);
                            let block = rotated / DISCOVERY_BLOCK;
                            let quote = sellers.discovery_quote(block);
                            let unaffordable = select(
                                lt(purchasing_power, ticks(quote, 0)),
                                scan.block_tail(rotated, block, j, DISCOVERY_BLOCK, SkipBound::End),
                                0,
                            );
                            let visibility = select(unaffordable > skipped, unaffordable, 0);
                            skipped = max(skipped, unaffordable);
                            let mut offset = 0u32;
                            while offset < visibility && !selection.seen_supply {
                                let mut offered = 0u32;
                                if offset + members.unit < visibility {
                                    let seller = sellers.seller(rotated + offset + members.unit);
                                    let supply = index::Supply::for_search(
                                        &self.tables,
                                        &*economy,
                                        scratch,
                                        parameters,
                                        rotated + offset + members.unit,
                                        seller,
                                        source,
                                    );
                                    offered = u32::cast_from(
                                        economy.actors.distance(id, seller) <= radius
                                            && supply.offered,
                                    );
                                }
                                let visible = parallel::reduce::<u32>(
                                    offered,
                                    comptime!(Reduction::Sum),
                                    members,
                                );
                                sync_cube();
                                selection.seen_supply = visible > 0;
                                offset += members.width;
                            }
                        }
                        if skipped == 0 {
                            let initial_width = select(
                                comptime!(matches!(parameters.market, MarketFlag::Input(_)))
                                    && parameters.traded_good() == good_word(Good::Grain),
                                32u32,
                                8u32,
                            );
                            let width = select(j == begin, initial_width, members.width);
                            let lane = members.unit as usize;
                            candidates.clear_faults(lane, comptime!(parameters.market));
                            let window = CandidateWindow {
                                width,
                                start: j,
                                limit,
                            };
                            let mut offer = Candidate::empty();
                            let mut firm = no_actor();
                            if window.includes_lane(members) {
                                let rotated = scan.strided(cursor, members.unit);
                                firm = sellers.seller(rotated);
                                let supply = index::Supply::for_search(
                                    &self.tables,
                                    &*economy,
                                    scratch,
                                    parameters,
                                    rotated,
                                    firm,
                                    source,
                                );
                                offer.replace(candidates.evaluate(
                                    &self.tables,
                                    &*economy,
                                    parameters,
                                    &buyer,
                                    &selection,
                                    firm,
                                    &supply,
                                    source,
                                    members,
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
                                cooperative = members.width >= 32;
                                if cooperative {
                                    selection.rank_indexed(
                                        &candidates,
                                        &offer,
                                        parameters,
                                        &window,
                                        members,
                                    );
                                }
                            }
                            if comptime!(
                                source != index::SupplySource::Index
                                    && parameters.scan
                                        == crate::simulation::parallel::ScanMode::Plane
                            ) {
                                cooperative = members.width <= PLANE_DIM;
                                if cooperative {
                                    selection.rank_plane(
                                        &candidates,
                                        &offer,
                                        firm,
                                        parameters,
                                        control,
                                        &window,
                                        members,
                                    );
                                }
                            }
                            if !cooperative {
                                selection.rank_serial(
                                    &mut candidates,
                                    parameters,
                                    control,
                                    &window,
                                    members,
                                );
                            }
                            sync_cube();
                            j += width;
                        }
                        j += skipped;
                        scan.advance(&mut cursor, j - previous, comptime!(CursorWrap::Modulo));
                    }
                    x += 1;
                }
                y += 1;
            }
            if members.unit == 0 {
                let mut missing_supply = false;
                if selection.proposal.peer == NO_ACTOR && selection.fallback.peer != NO_ACTOR {
                    selection.proposal.assign(&selection.fallback);
                    missing_supply = true;
                }
                if comptime!(matches!(parameters.market, MarketFlag::Consumer(_)))
                    && selection.proposal.peer != NO_ACTOR
                {
                    let supply = index::Supply::new(
                        &self.tables,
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
                    && comptime!(config.commercial_networks == CommercialNetworks::Enabled);
                if comptime!(config.commercial_networks == CommercialNetworks::Information)
                    && deferred
                {
                    let introduced = exchange::introduction(
                        config,
                        &mut self.tables,
                        &economy.actors,
                        id,
                        broker,
                    );
                    selection.proposal.assign(&introduced);
                }
                if paid || retry {
                    exchange::save_fallback(
                        config,
                        &mut self.tables,
                        id,
                        select(
                            missing_supply || selection.proposal.peer == NO_ACTOR,
                            ticks(u32::MAX, u32::MAX),
                            selection.score,
                        ),
                    );
                }
                if !retry {
                    exchange::list_request(config, &mut self.tables, parameters, job, jobs, id);
                }
                if paid {
                    exchange::mark(config, &mut self.tables, id, broker);
                }
                selection.proposal.store(proposals, id);
                let purchased = !retry && !paid && selection.proposal.peer != NO_ACTOR;
                if !retry {
                    stage_purchase(
                        scratch,
                        config.actors,
                        job,
                        select(purchased, id, ABSENT),
                        comptime!(collection),
                    );
                }
                if purchased {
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
        }
    }
}

#[cube]
pub(super) fn record_purchase(
    config: &EconomyConfig,
    actors: &ActorTable,
    searches: &mut Words,
    successes: &mut [u32],
    control: &mut [u32],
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
        && control[INPUT_RAIL_WORD] == 0
        && delivery.may_book(config)
    {
        control[INPUT_RAIL_WORD] = 1;
    }
    if comptime!(collection != OrderCollection::InputQueue) {
        record_success(config.actors, &*searches, successes, parameters, id);
    }
    record_wide_order(control, parameters, quantity);
}
