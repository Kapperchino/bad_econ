use super::{ranking::MatchSelection, *};

#[cube]
impl SearchInput {
    pub(super) fn match_suppliers(&mut self, #[comptime] plan: MatchPlan, members: &Members) {
        let source = comptime!(plan.source);
        let economy = EconomyView::new(&self.state, &self.actors, &self.config);
        let suppliers = comptime!(self.program.suppliers);
        let collection = comptime!(self.program.options.collection);
        let retry = comptime!(self.program.options.buyers == SearchBuyers::BrokerRetries);
        let jobs = if retry {
            exchange::retries(&self.config, &self.tables)
        } else {
            orders::job_count(&self.control, comptime!(plan.queue.count_word()))
        };
        let job = members.group;
        if !retry {
            open_purchases(
                &mut self.scratch,
                &self.control,
                self.config.actors,
                comptime!(collection),
                members,
            );
        }
        if job < jobs {
            let id = if retry {
                exchange::queued(&self.config, &self.tables, job)
            } else {
                queued_buyer(
                    &self.searches,
                    self.config.actors,
                    job,
                    comptime!(plan.queue),
                )
            };
            let demand = BuyerDemand::load(&self.searches, self.config.actors, id);
            let wanted = demand.wanted;
            let purchasing_power = demand.purchasing_power;
            let mut input_target = zero();
            if comptime!(matches!(self.parameters.market, MarketFlag::Input(_))) {
                input_target = candidates::input_target(&economy, &self.parameters, id, wanted);
            }
            let location = BuyerLocation::new(&economy.actors, &self.config, id);
            let buyer_access = location.access;
            let radius = self.config.search_radius;
            let maximum_delivery_cost = times32(
                road_days(&self.config, radius),
                self.config.delivery_penalty,
            );
            let columns = SearchAxis::for_suppliers(location.x, &self.config, suppliers);
            let rows = SearchAxis::for_suppliers(location.y, &self.config, suppliers);
            let side = self.config.spatial_side;
            let sellers = SpatialView::new(&self.spatial, &self.config);
            let buyer = MatchingBuyer {
                id,
                demand,
                input_target,
                access: buyer_access,
                maximum_delivery_cost,
            };
            let mut selection = MatchSelection::new(self.parameters.supplier_limit());
            let lanes = comptime!(match source {
                index::SupplySource::Index =>
                    crate::simulation::gpu::device::MAX_WORKGROUP_SIZE as usize,
                _ => 32usize,
            });
            let mut candidates = CandidateTile::new(lanes);
            let mut y = rows.first;
            if comptime!(matches!(self.parameters.market, MarketFlag::Input(_)))
                && self.proposals.get(proposal_word(id, ProposalLayout::ACTOR)) != NO_ACTOR
            {
                selection.proposal.peer =
                    self.proposals.get(proposal_word(id, ProposalLayout::ACTOR));
                selection.proposal.trip = self
                    .proposals
                    .get(proposal_word(id, ProposalLayout::DISTANCE));
                selection.proposal.quantity = proposal_quantity(&self.proposals, id);
                if retry {
                    selection.score = exchange::fallback_score(&self.config, &self.tables, id);
                    if equal(selection.score, ticks(u32::MAX, u32::MAX)) {
                        selection.proposal.peer = NO_ACTOR;
                    }
                } else if economy.actors.kind(id).is_household()
                    || pricing::distributor(&economy.ledger, id)
                {
                    selection.score = selection.proposal.input_score(
                        &self.tables,
                        &economy,
                        &self.parameters,
                        id,
                        wanted,
                    );
                } else {
                    if comptime!(!self.config.commercial_networks.is_disabled()) {
                        selection.score = selection.proposal.input_score(
                            &self.tables,
                            &economy,
                            &self.parameters,
                            id,
                            wanted,
                        );
                    }
                    let mut complete = true;
                    if exchange::commercial_input(&self.config, &self.tables, &self.parameters, id)
                    {
                        complete = !lt(
                            exchange::congestion::expected(
                                selection.proposal.quantity,
                                exchange::congestion::risk(
                                    &self.config,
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
                !self.config.commercial_networks.is_disabled()
                    && exchange::brokered(self.parameters.market)
            ) {
                let commercial = exchange::consider(
                    &self.tables,
                    &economy,
                    &self.parameters,
                    &buyer,
                    &mut selection,
                );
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
                    &economy,
                    &mut self.control,
                    &self.parameters,
                    &buyer,
                    &mut selection,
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
                    &economy,
                    &self.spatial,
                    &self.searches,
                    &self.scratch,
                    &mut self.control,
                    &self.parameters,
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
                    && matches!(self.parameters.market, MarketFlag::Input(_))
            ) && self.parameters.traded_good() == good_word(Good::Bread)
                && lt(purchasing_power, ticks(self.control[MINIMUM_QUOTE_WORD], 0))
            {
                y = side;
            }
            while y <= rows.last && selection.considered < selection.limit {
                let mut x = columns.first;
                while x <= columns.last && selection.considered < selection.limit {
                    let cell = y * side + x;
                    let begin = supplier_start(&economy, &self.spatial, &self.parameters, cell);
                    let end = sellers.cell_end(cell);
                    let length = end - begin;
                    let limit = begin + supplier_samples(&self.config, &self.parameters, length);
                    let stride = supplier_stride(&economy.actors, &self.parameters, id, length);
                    let scan = CellScan {
                        begin,
                        end,
                        limit,
                        length,
                        stride,
                    };
                    let mut cursor = (self.parameters.settlement_rotation + id) % max(length, 1);
                    let mut j = begin;
                    if columns.distance_to(x) + rows.distance_to(y) > radius {
                        j = end;
                    }
                    while j < limit && selection.considered < selection.limit {
                        let previous = j;
                        let mut skipped = 0u32;
                        if comptime!(source == index::SupplySource::Index) && stride == 1 {
                            let rotated = scan.rotated(cursor);
                            let block = rotated / index::BLOCK;
                            let unavailable =
                                index::SupplierBlock::new(&self.scratch, &self.config, block).skip(
                                    &location,
                                    purchasing_power,
                                    selection.proposal.peer,
                                    selection.fallback_score,
                                    1u32,
                                );
                            skipped = select(
                                unavailable,
                                scan.block_tail(rotated, block, j, index::BLOCK, SkipBound::End),
                                0,
                            );
                        }
                        if comptime!(
                            source == index::SupplySource::Index
                                && matches!(self.parameters.market, MarketFlag::Input(_))
                        ) && stride == 1
                            && !economy.actors.kind(id).is_household()
                            && selection.proposal.peer != NO_ACTOR
                            && input_target.extract(HIGH_WORD) == 0
                        {
                            let rotated = scan.rotated(cursor);
                            let block = rotated / index::BLOCK;
                            let supplier_block =
                                index::SupplierBlock::new(&self.scratch, &self.config, block);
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
                        if self.parameters.traded_good() == good_word(Good::Bread) && stride == 1 {
                            let rotated = scan.rotated(cursor);
                            let block = rotated / DISCOVERY_BLOCK;
                            let quote = sellers.discovery_quote(block);
                            let unaffordable = select(
                                lt(purchasing_power, ticks(quote, 0)),
                                scan.block_tail(rotated, block, j, DISCOVERY_BLOCK, SkipBound::End),
                                0,
                            );
                            skipped = max(skipped, unaffordable);
                        }
                        if skipped == 0 {
                            let initial_width = select(
                                comptime!(matches!(self.parameters.market, MarketFlag::Input(_)))
                                    && self.parameters.traded_good() == good_word(Good::Grain),
                                32u32,
                                8u32,
                            );
                            let width = select(j == begin, initial_width, members.width);
                            let lane = members.unit as usize;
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
                                    &economy,
                                    &self.scratch,
                                    &self.parameters,
                                    rotated,
                                    firm,
                                    source,
                                );
                                offer.replace(candidates.evaluate(
                                    &self.tables,
                                    &economy,
                                    &self.parameters,
                                    &buyer,
                                    &selection,
                                    firm,
                                    &supply,
                                    source,
                                    lane,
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
                                        &self.parameters,
                                        &mut self.control,
                                        &window,
                                        members,
                                    );
                                }
                            }
                            if comptime!(
                                source != index::SupplySource::Index
                                    && self.parameters.scan
                                        == crate::simulation::parallel::ScanMode::Plane
                            ) {
                                cooperative = members.width <= PLANE_DIM;
                                if cooperative {
                                    selection.rank_plane(
                                        &candidates,
                                        &offer,
                                        firm,
                                        &mut self.control,
                                        &window,
                                        members,
                                    );
                                }
                            }
                            if !cooperative {
                                selection.rank_serial(
                                    &mut candidates,
                                    &mut self.control,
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
                let deferred = broker < self.config.actors
                    && (selection.proposal.peer == NO_ACTOR
                        || missing_supply
                        || lt(broker_score, selection.score));
                let paid = deferred
                    && comptime!(self.config.commercial_networks == CommercialNetworks::Enabled);
                if comptime!(self.config.commercial_networks == CommercialNetworks::Information)
                    && deferred
                {
                    let introduced = exchange::introduction(
                        &self.config,
                        &mut self.tables,
                        &economy.actors,
                        id,
                        broker,
                    );
                    selection.proposal.assign(&introduced);
                }
                if paid || retry {
                    exchange::save_fallback(
                        &self.config,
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
                    exchange::list_request(
                        &self.config,
                        &mut self.tables,
                        &self.parameters,
                        job,
                        jobs,
                        id,
                    );
                }
                if paid {
                    exchange::mark(&self.config, &mut self.tables, id, broker);
                }
                selection.proposal.store(&mut self.proposals, id);
                let purchased = !retry && !paid && selection.proposal.peer != NO_ACTOR;
                if !retry {
                    stage_purchase(
                        &mut self.scratch,
                        self.config.actors,
                        job,
                        select(purchased, id, NO_ACTOR),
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
                        &self.config,
                        &economy.actors,
                        &mut self.searches,
                        &mut self.successes,
                        &mut self.control,
                        &self.parameters,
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
    if comptime!(exchange::brokered(parameters.market))
        && config.railway.has_routes()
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
