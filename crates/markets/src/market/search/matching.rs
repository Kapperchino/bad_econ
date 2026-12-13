use super::{ranking::MatchSelection, *};

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SearchProgress {
    Scanning = 0,
    Settled = 1,
}
}

#[derive(CubeType)]
struct SupplierSearch {
    buyer: MatchingBuyer,
    location: BuyerLocation,
    columns: SearchAxis,
    rows: SearchAxis,
    selection: MatchSelection,
    progress: Code<SearchProgress>,
}

#[cube]
impl SupplierSearch {
    fn settle(&mut self) {
        self.progress.set(SearchProgress::Settled);
    }

    fn open(&self) -> bool {
        self.progress.is(SearchProgress::Scanning) && self.rows.first <= self.rows.last
    }
}

#[derive(CubeType)]
struct LaneOffer {
    offer: Candidate,
    firm: u32,
}

#[derive(CubeType)]
struct BrokerChoice {
    broker: u32,
    score: Ticks,
    compare_market: bool,
}

#[derive(CubeType)]
pub struct SupplierMatching<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    tables: MarketTables,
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
impl<'a> SupplierMatching<'a> {
    pub(super) fn new(input: &'a MarketSearch) -> Self {
        SupplierMatching::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            tables: input.tables.clone(),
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

    pub(super) fn match_suppliers(&mut self, #[comptime] plan: MatchPlan, members: &Members) {
        let collection = comptime!(self.program.options.collection);
        let retry = comptime!(self.program.options.buyers == SearchBuyers::BrokerRetries);
        let jobs = if retry {
            exchange::retries(self.config, &self.tables)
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
            let mut search = self.begin(plan, job);
            self.seed(&mut search);
            let broker = self.consult_brokers(&mut search);
            self.consult_wholesale(&mut search, broker.compare_market, members);
            self.consult_grain(&mut search, plan);
            self.screen_bread(&mut search, plan);
            self.scan(&mut search, plan, members);
            if members.unit == 0 {
                self.settle(&mut search, &broker, job, jobs);
            }
            sync_cube();
        }
    }

    fn begin(&self, #[comptime] plan: MatchPlan, job: u32) -> SupplierSearch {
        let retry = comptime!(self.program.options.buyers == SearchBuyers::BrokerRetries);
        let suppliers = comptime!(self.program.suppliers);
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let id = if retry {
            exchange::queued(self.config, &self.tables, job)
        } else {
            queued_buyer(
                &self.searches,
                self.config.actors,
                job,
                comptime!(plan.queue),
            )
        };
        let demand = BuyerDemand::load(&self.searches, self.config.actors, id);
        let mut input_target = zero();
        if comptime!(matches!(self.parameters.market, MarketFlag::Input(_))) {
            input_target = candidates::input_target(&economy, self.parameters, id, demand.wanted);
        }
        let location = BuyerLocation::new(&economy.actors, self.config, id);
        let maximum_delivery_cost = times32(
            road_days(self.config, self.config.search_radius),
            self.config.delivery_penalty,
        );
        SupplierSearch {
            buyer: MatchingBuyer {
                id,
                demand,
                input_target,
                access: location.access,
                maximum_delivery_cost,
            },
            columns: SearchAxis::for_suppliers(location.x, self.config, suppliers),
            rows: SearchAxis::for_suppliers(location.y, self.config, suppliers),
            location,
            selection: MatchSelection::new(self.parameters.supplier_limit()),
            progress: Code::<SearchProgress>::of(SearchProgress::Scanning),
        }
    }

    fn seed(&self, search: &mut SupplierSearch) {
        let id = search.buyer.id;
        if comptime!(matches!(self.parameters.market, MarketFlag::Input(_)))
            && self.proposals.get(proposal_word(id, ProposalLayout::ACTOR)) != NO_ACTOR
        {
            search.selection.proposal.peer =
                self.proposals.get(proposal_word(id, ProposalLayout::ACTOR));
            search.selection.proposal.trip = self
                .proposals
                .get(proposal_word(id, ProposalLayout::DISTANCE));
            search.selection.proposal.quantity = proposal_quantity(&self.proposals, id);
            self.seed_score(search);
        }
    }

    fn seed_score(&self, search: &mut SupplierSearch) {
        let retry = comptime!(self.program.options.buyers == SearchBuyers::BrokerRetries);
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let id = search.buyer.id;
        let wanted = search.buyer.demand.wanted;
        if retry {
            search.selection.score = exchange::fallback_score(self.config, &self.tables, id);
            if equal(search.selection.score, ticks(u32::MAX, u32::MAX)) {
                search.selection.proposal.peer = NO_ACTOR;
            }
        } else if economy.actors.kind(id).is_household()
            || pricing::distributor(&economy.ledger, id)
        {
            search.selection.score = search.selection.proposal.input_score(
                &self.tables,
                &economy,
                self.parameters,
                id,
                wanted,
            );
        } else {
            if comptime!(!self.config.commercial_networks.is_disabled()) {
                search.selection.score = search.selection.proposal.input_score(
                    &self.tables,
                    &economy,
                    self.parameters,
                    id,
                    wanted,
                );
            }
            let mut complete = true;
            if exchange::commercial_input(self.config, &self.tables, self.parameters, id) {
                complete = !lt(
                    exchange::congestion::expected(
                        search.selection.proposal.quantity,
                        exchange::congestion::risk(
                            self.config,
                            &self.tables,
                            id,
                            search.selection.proposal.peer,
                        ),
                    ),
                    wanted,
                );
            }
            if complete {
                search.settle();
            }
        }
    }

    fn consult_brokers(&self, search: &mut SupplierSearch) -> BrokerChoice {
        let mut choice = BrokerChoice {
            broker: no_actor(),
            score: zero(),
            compare_market: false,
        };
        if comptime!(
            !self.config.commercial_networks.is_disabled()
                && exchange::brokered(self.parameters.market)
        ) {
            let economy = EconomyView::new(&self.state, &self.actors, self.config);
            let commercial = exchange::consider(
                &self.tables,
                &economy,
                self.parameters,
                &search.buyer,
                &mut search.selection,
            );
            choice.broker = commercial.broker;
            choice.score = commercial.score;
            choice.compare_market = commercial.compare_market;
            if commercial.complete {
                search.settle();
            }
        }
        choice
    }

    fn consult_wholesale(
        &mut self,
        search: &mut SupplierSearch,
        compare_market: bool,
        members: &Members,
    ) {
        if search.open() {
            let economy = EconomyView::new(&self.state, &self.actors, self.config);
            let complete = wholesale::consider(
                &mut self.tables,
                &economy,
                &mut self.control,
                self.parameters,
                &search.buyer,
                &mut search.selection,
                members,
            );
            if complete && !compare_market {
                search.settle();
            }
        }
    }

    fn consult_grain(&mut self, search: &mut SupplierSearch, #[comptime] plan: MatchPlan) {
        if comptime!(plan.source == index::SupplySource::Grain)
            && search.selection.proposal.peer == NO_ACTOR
        {
            let economy = EconomyView::new(&self.state, &self.actors, self.config);
            let trade = grain::search(
                &self.tables,
                &economy,
                &self.spatial,
                &self.searches,
                &self.scratch,
                &mut self.control,
                self.parameters,
                &search.buyer,
            );
            search.selection.proposal.peer = trade.seller;
            search.selection.proposal.quantity = trade.quantity;
            search.selection.proposal.trip = trade.trip;
            search.selection.score = trade.score;
            search.settle();
        }
    }

    fn screen_bread(&self, search: &mut SupplierSearch, #[comptime] plan: MatchPlan) {
        if comptime!(
            plan.source == index::SupplySource::Index
                && matches!(self.parameters.market, MarketFlag::Input(_))
        ) && self.parameters.traded_good() == good_word(Good::Bread)
            && lt(
                search.buyer.demand.purchasing_power,
                ticks(self.control[MINIMUM_QUOTE_WORD], 0),
            )
        {
            search.settle();
        }
    }

    fn scan(
        &mut self,
        search: &mut SupplierSearch,
        #[comptime] plan: MatchPlan,
        members: &Members,
    ) {
        let source = comptime!(plan.source);
        let lanes = comptime!(match source {
            index::SupplySource::Index =>
                bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE as usize,
            _ => 32usize,
        });
        let mut candidates = CandidateTile::new(lanes);
        let mut y = search.rows.first;
        while search.progress.is(SearchProgress::Scanning)
            && y <= search.rows.last
            && search.selection.considered < search.selection.limit
        {
            let mut x = search.columns.first;
            while x <= search.columns.last && search.selection.considered < search.selection.limit {
                self.scan_cell(search, &mut candidates, x, y, plan, members);
                x += 1;
            }
            y += 1;
        }
    }

    fn scan_cell(
        &mut self,
        search: &mut SupplierSearch,
        candidates: &mut CandidateTile,
        x: u32,
        y: u32,
        #[comptime] plan: MatchPlan,
        members: &Members,
    ) {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let sellers = SpatialView::new(&self.spatial, self.config);
        let id = search.buyer.id;
        let cell = y * self.config.spatial_side + x;
        let begin = supplier_start(&economy, &self.spatial, self.parameters, cell);
        let end = sellers.cell_end(cell);
        let length = end - begin;
        let limit = begin + supplier_samples(self.config, self.parameters, length);
        let stride = supplier_stride(&economy.actors, self.parameters, id, length);
        let scan = CellScan {
            begin,
            end,
            limit,
            length,
            stride,
        };
        let mut cursor = (self.parameters.settlement_rotation + id) % max(length, 1);
        let mut j = begin;
        if search.columns.distance_to(x) + search.rows.distance_to(y) > self.config.search_radius {
            j = end;
        }
        while j < limit && search.selection.considered < search.selection.limit {
            let previous = j;
            let skipped = self.skip(&*search, &sellers, &scan, cursor, j, stride, plan);
            if skipped == 0 {
                j += self.evaluate(
                    search, candidates, &sellers, &scan, cursor, j, plan, members,
                );
            }
            j += skipped;
            scan.advance(&mut cursor, j - previous, comptime!(CursorWrap::Modulo));
        }
    }

    fn skip(
        &self,
        search: &SupplierSearch,
        sellers: &SpatialView,
        scan: &CellScan,
        cursor: u32,
        j: u32,
        stride: u32,
        #[comptime] plan: MatchPlan,
    ) -> u32 {
        let unavailable = self.skip_unavailable(search, scan, cursor, j, stride, plan);
        let inferior = self.skip_inferior(search, scan, cursor, j, stride, plan);
        let unaffordable = self.skip_unaffordable(search, sellers, scan, cursor, j, stride);
        max(max(unavailable, inferior), unaffordable)
    }

    fn skip_unavailable(
        &self,
        search: &SupplierSearch,
        scan: &CellScan,
        cursor: u32,
        j: u32,
        stride: u32,
        #[comptime] plan: MatchPlan,
    ) -> u32 {
        let mut skipped = 0u32;
        if comptime!(plan.source == index::SupplySource::Index) && stride == 1 {
            let rotated = scan.rotated(cursor);
            let block = rotated / index::BLOCK;
            let unavailable = index::SupplierBlock::new(&self.scratch, self.config, block).skip(
                &search.location,
                search.buyer.demand.purchasing_power,
                search.selection.proposal.peer,
                search.selection.fallback_score,
                1u32,
            );
            skipped = select(
                unavailable,
                scan.block_tail(rotated, block, j, index::BLOCK, SkipBound::End),
                0,
            );
        }
        skipped
    }

    fn skip_inferior(
        &self,
        search: &SupplierSearch,
        scan: &CellScan,
        cursor: u32,
        j: u32,
        stride: u32,
        #[comptime] plan: MatchPlan,
    ) -> u32 {
        let mut skipped = 0u32;
        if comptime!(
            plan.source == index::SupplySource::Index
                && matches!(self.parameters.market, MarketFlag::Input(_))
        ) && stride == 1
            && !self.actors.kind(search.buyer.id).is_household()
            && search.selection.proposal.peer != NO_ACTOR
            && search.buyer.input_target.extract(HIGH_WORD) == 0
        {
            let rotated = scan.rotated(cursor);
            let block = rotated / index::BLOCK;
            let supplier_block = index::SupplierBlock::new(&self.scratch, self.config, block);
            let upper = ticks(supplier_block.maximum_available(), 0);
            let mut inferior = lt(upper, search.selection.proposal.quantity);
            if equal(upper, search.selection.proposal.quantity) {
                let price_floor = supplier_block.partial_input_price_floor(
                    &search.location,
                    search.buyer.maximum_delivery_cost,
                );
                inferior = price_floor >= search.selection.score.extract(LOW_WORD);
            }
            inferior = inferior && lt(upper, search.buyer.input_target);
            skipped = select(
                inferior,
                scan.block_tail(rotated, block, j, index::BLOCK, SkipBound::Limit),
                0,
            );
        }
        skipped
    }

    fn skip_unaffordable(
        &self,
        search: &SupplierSearch,
        sellers: &SpatialView,
        scan: &CellScan,
        cursor: u32,
        j: u32,
        stride: u32,
    ) -> u32 {
        let mut skipped = 0u32;
        if self.parameters.traded_good() == good_word(Good::Bread) && stride == 1 {
            let rotated = scan.rotated(cursor);
            let block = rotated / DISCOVERY_BLOCK;
            let quote = sellers.discovery_quote(block);
            skipped = select(
                lt(search.buyer.demand.purchasing_power, ticks(quote, 0)),
                scan.block_tail(rotated, block, j, DISCOVERY_BLOCK, SkipBound::End),
                0,
            );
        }
        skipped
    }

    fn evaluate(
        &mut self,
        search: &mut SupplierSearch,
        candidates: &mut CandidateTile,
        sellers: &SpatialView,
        scan: &CellScan,
        cursor: u32,
        j: u32,
        #[comptime] plan: MatchPlan,
        members: &Members,
    ) -> u32 {
        let initial_width = select(
            comptime!(matches!(self.parameters.market, MarketFlag::Input(_)))
                && self.parameters.traded_good() == good_word(Good::Grain),
            32u32,
            8u32,
        );
        let width = select(j == scan.begin, initial_width, members.width);
        let window = CandidateWindow {
            width,
            start: j,
            limit: scan.limit,
        };
        let lane = self.offer(
            &*search, candidates, sellers, scan, cursor, &window, plan, members,
        );
        self.rank(search, candidates, &lane, &window, plan, members);
        sync_cube();
        width
    }

    fn offer(
        &self,
        search: &SupplierSearch,
        candidates: &mut CandidateTile,
        sellers: &SpatialView,
        scan: &CellScan,
        cursor: u32,
        window: &CandidateWindow,
        #[comptime] plan: MatchPlan,
        members: &Members,
    ) -> LaneOffer {
        let source = comptime!(plan.source);
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let lane = members.unit as usize;
        let mut offer = Candidate::empty();
        let mut firm = no_actor();
        if window.includes_lane(members) {
            let rotated = scan.strided(cursor, members.unit);
            firm = sellers.seller(rotated);
            let supply = index::Supply::for_search(
                &self.tables,
                &economy,
                &self.scratch,
                self.parameters,
                rotated,
                firm,
                source,
            );
            offer.replace(candidates.evaluate(
                &self.tables,
                &economy,
                self.parameters,
                &search.buyer,
                &search.selection,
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
        LaneOffer { offer, firm }
    }

    fn rank(
        &mut self,
        search: &mut SupplierSearch,
        candidates: &mut CandidateTile,
        lane: &LaneOffer,
        window: &CandidateWindow,
        #[comptime] plan: MatchPlan,
        members: &Members,
    ) {
        let source = comptime!(plan.source);
        let mut cooperative = false;
        if comptime!(source == index::SupplySource::Index) {
            cooperative = members.width >= 32;
            if cooperative {
                search.selection.rank_indexed(
                    &*candidates,
                    &lane.offer,
                    self.parameters,
                    &mut self.control,
                    window,
                    members,
                );
            }
        }
        if comptime!(
            source != index::SupplySource::Index
                && self.parameters.scan == bad_econ_compute::parallel::ScanMode::Plane
        ) {
            cooperative = members.width <= PLANE_DIM;
            if cooperative {
                search.selection.rank_plane(
                    &*candidates,
                    &lane.offer,
                    lane.firm,
                    &mut self.control,
                    window,
                    members,
                );
            }
        }
        if !cooperative {
            search
                .selection
                .rank_serial(candidates, &mut self.control, window, members);
        }
    }

    fn settle(&mut self, search: &mut SupplierSearch, broker: &BrokerChoice, job: u32, jobs: u32) {
        let missing_supply = self.adopt_fallback(search);
        let paid = self.defer_to_broker(search, broker, missing_supply, job, jobs);
        self.record_proposal(&*search, job, paid);
    }

    fn adopt_fallback(&self, search: &mut SupplierSearch) -> bool {
        let mut missing_supply = false;
        if search.selection.proposal.peer == NO_ACTOR && search.selection.fallback.peer != NO_ACTOR
        {
            search.selection.proposal.assign(&search.selection.fallback);
            missing_supply = true;
        }
        missing_supply
    }

    fn defer_to_broker(
        &mut self,
        search: &mut SupplierSearch,
        broker: &BrokerChoice,
        missing_supply: bool,
        job: u32,
        jobs: u32,
    ) -> bool {
        let retry = comptime!(self.program.options.buyers == SearchBuyers::BrokerRetries);
        let id = search.buyer.id;
        let deferred = broker.broker < self.config.actors
            && (search.selection.proposal.peer == NO_ACTOR
                || missing_supply
                || lt(broker.score, search.selection.score));
        let paid =
            deferred && comptime!(self.config.commercial_networks == CommercialNetworks::Enabled);
        if comptime!(self.config.commercial_networks == CommercialNetworks::Information) && deferred
        {
            let introduced = exchange::introduction(
                self.config,
                &mut self.tables,
                &self.actors,
                id,
                broker.broker,
            );
            search.selection.proposal.assign(&introduced);
        }
        if paid || retry {
            exchange::save_fallback(
                self.config,
                &mut self.tables,
                id,
                select(
                    missing_supply || search.selection.proposal.peer == NO_ACTOR,
                    ticks(u32::MAX, u32::MAX),
                    search.selection.score,
                ),
            );
        }
        if !retry {
            exchange::list_request(
                self.config,
                &mut self.tables,
                self.parameters,
                job,
                jobs,
                id,
            );
        }
        if paid {
            exchange::mark(self.config, &mut self.tables, id, broker.broker);
        }
        paid
    }

    fn record_proposal(&mut self, search: &SupplierSearch, job: u32, paid: bool) {
        let collection = comptime!(self.program.options.collection);
        let retry = comptime!(self.program.options.buyers == SearchBuyers::BrokerRetries);
        let id = search.buyer.id;
        search.selection.proposal.store(&mut self.proposals, id);
        let purchased = !retry && !paid && search.selection.proposal.peer != NO_ACTOR;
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
            let delivery = routing::Delivery {
                buyer: id,
                seller: search.selection.proposal.peer,
                trip: search.selection.proposal.trip,
            };
            record_purchase(
                self.config,
                &self.actors,
                &mut self.searches,
                &mut self.successes,
                &mut self.control,
                self.parameters,
                id,
                &delivery,
                search.selection.proposal.quantity,
                comptime!(collection),
            );
        }
    }
}

#[cube]
pub fn record_purchase(
    config: &EconomyConfig,
    actors: &ActorTable,
    searches: &mut Words,
    successes: &mut [u32],
    control: &mut [u32],
    parameters: &EconomyParameters,
    id: u32,
    delivery: &routing::Delivery,
    quantity: Ticks,
    #[comptime] collection: OrderCollection,
) {
    if comptime!(exchange::brokered(parameters.market))
        && routing::networked(config)
        && !actors.kind(id).is_household()
        && control[NETWORK_BOOKING_WORD] == 0
        && routing::may_book(config, delivery)
    {
        control[NETWORK_BOOKING_WORD] = 1;
    }
    if comptime!(collection != OrderCollection::InputQueue) {
        record_success(config.actors, &*searches, successes, parameters, id);
    }
    record_wide_order(control, parameters, quantity);
}

#[system(raw)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::cartage_payable,
    Actor::delivery_escrow,
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::first_input,
    Actor::food_need,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::occupied_plots,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::stock_coverage,
    Actor::wage
))]
pub(super) fn match_suppliers(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    space: &Partitioning,
) {
    let search = MarketSearch::open(books, control, input.value);
    match comptime!(search.program.stage) {
        SearchStage::Match(plan) => {
            let active = match comptime!(search.program.options.buyers) {
                SearchBuyers::BrokerRetries => exchange::retries(&search.config, &search.tables),
                SearchBuyers::Prepared => {
                    orders::job_count(&search.control, comptime!(plan.queue.count_word()))
                }
            };
            for group in active_walk(space, active) {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    if search.running() {
                        SupplierMatching::new(&search).match_suppliers(plan, &members);
                    }
                }
                sync_cube();
            }
        }
        _ => (),
    }
}
