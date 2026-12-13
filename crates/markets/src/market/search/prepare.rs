use super::*;
use crate::market::demand::ConsumerQuotes;
use bad_econ_domain::{enterprise::EnterpriseModel, property::ProjectStatus};

#[cube]
fn bread_priority(actor: u32, count: u32, seed: u32, day: u32) -> u32 {
    let bits = max(32 - (count - 1).leading_zeros(), 1);
    let mask = u32::MAX >> (32 - bits);
    let shift = ceildiv(bits, 2);
    let key = seed ^ (day * 0x9e3779b9u32);
    let mut rank = actor;
    let mut drawing = true;
    while drawing {
        rank = (rank + key) & mask;
        rank = ((rank ^ (rank >> shift)) * 0x85ebca6bu32) & mask;
        rank = ((rank ^ (rank >> shift)) + (key >> 16)) & mask;
        rank = ((rank ^ (rank >> shift)) * 0xc2b2ae35u32) & mask;
        rank ^= rank >> shift;
        drawing = rank >= count;
    }
    rank + 1
}

#[derive(CubeType)]
pub(super) struct PreparedBuyer {
    pub(super) job: u32,
    pub(super) candidate: u32,
}

#[derive(CubeType)]
struct BuyerRequest {
    searching: bool,
    wanted: Ticks,
    purchasing_power: Ticks,
}

#[derive(CubeType)]
pub struct BuyerPreparation<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    market_table: Words,
    tables: MarketTables,
    spatial: Words,
    proposals: Words,
    searches: Words,
    successes: Box<[u32]>,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
    #[cube(comptime)]
    status_reset: StatusReset,
    #[cube(comptime)]
    program: SearchProgram,
}

#[cube]
impl<'a> BuyerPreparation<'a> {
    pub(super) fn new(input: &'a MarketSearch) -> Self {
        BuyerPreparation::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            market_table: input.config.market_table.clone(),
            tables: input.tables.clone(),
            spatial: input.spatial.clone(),
            proposals: input.proposals.clone(),
            searches: input.searches.clone(),
            successes: input.successes.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
            status_reset: comptime!(input.status_reset),
            program: comptime!(input.program),
        }
    }

    pub(super) fn prepare_buyer(
        &mut self,
        invocation: u32,
        span: u32,
        #[comptime] round: PreparationRound,
    ) -> PreparedBuyer {
        self.capture_reserve(invocation);
        self.clear_successes(invocation, span);
        let mut prepared = PreparedBuyer {
            job: no_actor(),
            candidate: no_actor(),
        };
        let count = match comptime!(round) {
            PreparationRound::Selected => self.control[flags::PREPARATION_ACTORS_WORD],
            _ => self.config.actors,
        };
        if invocation < count {
            let id = self.queued_buyer(invocation, round);
            self.reset_columns(invocation, id, round);
            match self.classify(id, round).bits() {
                Preparation::DEMAND_WORD => {
                    let request = self.request(id, round);
                    let eligible = self.eligible(id, &request, round);
                    self.publish(id, &request);
                    prepared.job = select(request.searching, id, NO_ACTOR);
                    prepared.candidate = select(eligible, id, NO_ACTOR);
                }
                _ => self.check_transit(id, round),
            }
        }
        prepared
    }

    fn capture_reserve(&mut self, invocation: u32) {
        let reserves = comptime!(self.program.options.consumer_reserves);
        if comptime!(reserves == ConsumerReserves::Capture) && invocation < self.config.actors {
            let reserve = consumption::ConsumerFoodReserve::capture(
                &Ledger::new(&self.state, self.config),
                &self.actors.clone(),
                &mut self.control,
                invocation,
                self.parameters.day,
            );
            consumption::ConsumerFoodReserve::store(
                &mut self.market_table,
                self.config.actors,
                invocation,
                reserve,
            );
        }
    }

    fn clear_successes(&mut self, invocation: u32, span: u32) {
        let masks = ceildiv(self.config.actors, 32);
        if invocation < masks + ceildiv(self.config.actors, orders::COMPACTION_BLOCK) {
            self.successes[invocation as usize] = 0;
        }
        let flags = orders::success_flag(self.config.actors, 0u32);
        let cleared =
            self.config.actors + min(comptime!(orders::PREFIX_BUYERS), self.config.actors);
        let mut word = select(invocation < span, invocation, cleared);
        while word < cleared {
            self.successes[(flags + word) as usize] = 0;
            word += span;
        }
    }

    fn queued_buyer(&self, invocation: u32, #[comptime] round: PreparationRound) -> u32 {
        let mut id = invocation;
        if comptime!(round == PreparationRound::Selected) {
            id = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                .get(SearchColumn::Prepared, invocation);
        }
        id
    }

    fn reset_columns(&mut self, invocation: u32, id: u32, #[comptime] round: PreparationRound) {
        let market = comptime!(self.parameters.market);
        if comptime!(self.status_reset == StatusReset::Full) {
            KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                &mut self.scratch,
                scratch_slot(ScratchRegion::Statuses, self.config.actors, invocation),
            );
        }
        if comptime!(
            matches!(market, MarketFlag::Consumer(_)) && round == PreparationRound::Capture
        ) {
            ColumnsMut::<ConsumerColumn>::new(&self.searches, self.config.actors).set(
                ConsumerColumn::CacheSummary,
                id,
                0,
            );
        }
        if comptime!(matches!(
            market,
            MarketFlag::Consumer(_) | MarketFlag::Household
        )) {
            let mut demand = ColumnsMut::<SearchColumn>::new(&self.searches, self.config.actors);
            demand.set(SearchColumn::WantedLow, id, 0);
            demand.set(SearchColumn::WantedHigh, id, 0);
        }
    }

    fn classify(&self, id: u32, #[comptime] round: PreparationRound) -> Code<Preparation> {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        match comptime!(round) {
            PreparationRound::Selected => Code::<Preparation>::of(Preparation::Demand),
            _ => Code::<Preparation>::select(
                self.household_demand(id) == 0
                    && economy.actors.kind(id).is_household()
                    && economy
                        .ledger
                        .code::<EnterpriseModel>(id)
                        .is(EnterpriseModel::Producer),
                Code::<Preparation>::of(Preparation::Inventory),
                Code::<Preparation>::of(Preparation::Demand),
            ),
        }
    }

    fn household_demand(&self, id: u32) -> u32 {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let good = self.parameters.traded_good();
        match comptime!(self.parameters.market) {
            MarketFlag::Input(_) => {
                let farm_inputs = (good == good_word(Good::Grain)
                    || good == good_word(Good::Flour))
                    && food::HomeKitchen::available(&economy.ledger, id)
                    && economy.ledger.number(Field::LivingMembers, id) > 0;
                let construction = good == good_word(Good::Construction)
                    && economy
                        .ledger
                        .code::<ProjectStatus>(id)
                        .is(ProjectStatus::Building);
                u32::cast_from(farm_inputs || construction)
            }
            _ => u32::new(1),
        }
    }

    fn request(&mut self, id: u32, #[comptime] round: PreparationRound) -> BuyerRequest {
        let reserves = comptime!(self.program.options.consumer_reserves);
        let market = comptime!(self.parameters.market);
        let mut economy = EconomyView::new(&self.state, &self.actors, self.config);
        let mut request = BuyerRequest {
            searching: false,
            wanted: ticks(0u32, 0u32),
            purchasing_power: economy.ledger.value(Field::Cash, id),
        };
        match market {
            MarketFlag::Input(_) | MarketFlag::Consumer(_) | MarketFlag::Household => {
                let order = PurchaseRequest::with_quotes(
                    &self.tables,
                    &mut economy,
                    &self.spatial,
                    &mut self.control,
                    self.parameters,
                    id,
                    comptime!(ConsumerQuotes {
                        source: self.program.options.quote_source,
                        reserves,
                    }),
                );
                request.searching = order.search;
                if comptime!(market == MarketFlag::Household) {
                    request.searching = self.bread_search(
                        id,
                        order.search,
                        order.wanted,
                        order.purchasing_power,
                        round,
                    );
                }
                request.wanted = order.wanted;
                request.purchasing_power = order.purchasing_power;
            }
            _ => (),
        }
        request
    }

    fn bread_search(
        &mut self,
        id: u32,
        searching: bool,
        wanted: Ticks,
        purchasing_power: Ticks,
        #[comptime] round: PreparationRound,
    ) -> bool {
        let slot = column_word::<BreadColumn>(BreadColumn::Priority, self.config.actors, id);
        let misses = column_word::<BreadColumn>(BreadColumn::Misses, self.config.actors, id);
        let mut search = searching;
        if comptime!(round.priority() == BreadPriority::Continue) {
            search = self.searches.get(slot) != 0
                && self.searches.get(misses) < comptime!(CHECKOUT_MISSES)
                && !equal(wanted, zero())
                && !equal(purchasing_power, zero());
        } else {
            self.searches.set(misses, 0u32);
            self.searches.set(
                slot,
                select(
                    searching,
                    bread_priority(
                        id,
                        self.config.actors,
                        self.config.checkout_seed,
                        self.parameters.day,
                    ),
                    0,
                ),
            );
        }
        search
    }

    fn eligible(
        &mut self,
        id: u32,
        request: &BuyerRequest,
        #[comptime] round: PreparationRound,
    ) -> bool {
        let market = comptime!(self.parameters.market);
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let k = economy.actors.kind(id);
        let good = self.parameters.traded_good();
        let mut eligible = false;
        if comptime!(round == PreparationRound::Capture) {
            eligible = true;
        }
        if comptime!(
            round == PreparationRound::Capture
                && matches!(
                    market,
                    MarketFlag::Input(InputMarket::Grain | InputMarket::Flour)
                )
        ) {
            let firm = economy.ledger.number(Field::FirstInput, id) == good
                || economy.ledger.number(Field::SecondInput, id) == good
                || k.bits() == good
                || k.bits() == good_word(Good::Railway)
                || pricing::merchant(&economy.ledger, id);
            eligible = select(k.is_household(), request.searching, firm);
        }
        if comptime!(round == PreparationRound::Capture && market == MarketFlag::Household) {
            eligible = request.searching || pricing::shop(&economy.ledger, id);
        }
        if comptime!(
            round == PreparationRound::Capture && matches!(market, MarketFlag::Consumer(_))
        ) {
            eligible = request.searching;
        }
        if comptime!(
            round == PreparationRound::Capture
                && matches!(market, MarketFlag::Consumer(ConsumerMarket::Fuel))
                && self.config.food.income == FoodIncome::PurchasingPower
        ) && !request.searching
            && k.is_household()
        {
            eligible = self.heating_eligible(id, request);
        }
        eligible
    }

    fn heating_eligible(&mut self, id: u32, request: &BuyerRequest) -> bool {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let good = self.parameters.traded_good();
        let comfort = consumption::HeatingDemand::new(&economy.ledger, id).reserve(
            &economy.ledger,
            &mut self.control,
            good,
        );
        let held = economy
            .ledger
            .stock_with_transit(good, id)
            .record(&mut self.control);
        economy.ledger.number(Field::LivingMembers, id) > 0
            && !lt(
                economy.ledger.value(Field::Bread, id),
                ticks(food::HouseholdRation::new(&economy.ledger, id).minimum(), 0),
            )
            && !equal(request.purchasing_power, zero())
            && lt(held, comfort)
    }

    fn publish(&mut self, id: u32, request: &BuyerRequest) {
        let market = comptime!(self.parameters.market);
        let mut economy = EconomyView::new(&self.state, &self.actors, self.config);
        if request.searching {
            if comptime!(matches!(market, MarketFlag::Input(_))) {
                let mut candidates = max_word();
                if comptime!(self.program.options.local_shops == StapleShops::Indexed)
                    && economy.actors.kind(id).is_household()
                {
                    candidates = local::pickup_mask(&economy, &self.searches, id);
                }
                local::staple(
                    &self.tables,
                    &economy,
                    &self.spatial,
                    &mut self.control,
                    self.parameters,
                    id,
                    request.wanted,
                    request.purchasing_power,
                    candidates,
                )
                .store(&mut self.proposals, id);
            }
            BuyerDemand::new(request.wanted, request.purchasing_power).store(
                &mut self.searches,
                self.config.actors,
                id,
            );
        }
        if comptime!(market == MarketFlag::Household) {
            let result = FoodSearchResult {
                seller: NO_ACTOR,
                seen_supply: false,
                used_fallback: false,
            };
            result.record(
                &mut economy.ledger,
                id,
                request.wanted,
                request.purchasing_power,
            );
        }
    }

    fn check_transit(&mut self, id: u32, #[comptime] round: PreparationRound) {
        if comptime!(round != PreparationRound::Selected) {
            let economy = EconomyView::new(&self.state, &self.actors, self.config);
            let good = self.parameters.traded_good();
            let transit = economy.ledger.good_value(GoodAccount::Transit, good, id);
            if !equal(transit, zero()) {
                plus(
                    economy.ledger.good_value(GoodAccount::Inventory, good, id),
                    transit,
                )
                .faults
                .record(&mut self.control);
            }
        }
    }
}

#[system(raw)]
#[access(
    reads(
        Actor::active_method,
        Actor::baking_remainder,
        Actor::basic_labor_minutes,
        Actor::basic_output_ticks,
        Firm::brokerage,
        Actor::cartage_payable,
        Actor::cash,
        Actor::construction_remaining,
        Actor::crop_work,
        Actor::delivery_escrow,
        Actor::demand,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::farm_hectares,
        Actor::first_input,
        Actor::first_input_cost,
        Actor::food_need,
        Actor::food_price,
        Actor::goods_transit,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::grain_sales,
        Actor::heating_need,
        Actor::hours,
        Actor::household_budget,
        Actor::income_forecast,
        Actor::input_ticks,
        Actor::inventory,
        Actor::labor_minutes,
        Actor::land_plots,
        Actor::landlord,
        Actor::living_members,
        Actor::maintenance_days,
        Actor::maintenance_work,
        Actor::mill_steam_access,
        Actor::nutrition_need,
        Actor::occupied_plots,
        Actor::output_ticks,
        Actor::pipeline,
        Actor::plan,
        Actor::price,
        Actor::project_status,
        Actor::rail_built,
        Actor::rail_ledger,
        Actor::rent_arrears,
        Actor::replacement_cost,
        Firm::retail_cost,
        Firm::retail_demand,
        Firm::retail_earmarked,
        Actor::retail_open,
        Firm::retail_position,
        Firm::retail_quote,
        Actor::sales,
        Actor::second_input,
        Actor::second_input_cost,
        Actor::slots,
        Actor::stock_coverage,
        Actor::wage
    ),
    writes(Actor::bread_shop, Actor::food_access)
)]
pub(super) fn prepare_buyers(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    space: &Partitioning,
) {
    let mut search = MarketSearch::open(books, control, input.value);
    match comptime!(search.program.stage) {
        SearchStage::Prepare(round) => {
            let active = active_buyers(&search, round, space);
            for group in active_walk(space, active) {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    if search.running() {
                        prepare_round(&search, round, &members);
                    }
                }
                sync_cube();
            }
        }
        _ => (),
    }
}

#[cube]
fn active_buyers(
    search: &MarketSearch,
    #[comptime] round: PreparationRound,
    space: &Partitioning,
) -> u32 {
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
    match comptime!(round) {
        PreparationRound::Selected => selected_groups(search, width),
        _ => u32::MAX.runtime(),
    }
}

#[cube]
fn selected_groups(search: &MarketSearch, width: u32) -> u32 {
    let cleared =
        ceildiv(search.config.actors, 32) + ceildiv(search.config.actors, orders::COMPACTION_BLOCK);
    ceildiv(
        max(cleared, search.control[flags::PREPARATION_ACTORS_WORD]),
        width,
    )
}

#[cube]
fn prepare_round(search: &MarketSearch, #[comptime] round: PreparationRound, members: &Members) {
    match comptime!(round) {
        PreparationRound::Selected => {
            let groups = selected_groups(search, members.width);
            if members.group < groups {
                prepare_appended(search, round, groups * members.width, members);
            }
        }
        _ => prepare_appended(search, round, search.config.actors, members),
    }
}

#[cube]
fn prepare_appended(
    search: &MarketSearch,
    #[comptime] round: PreparationRound,
    span: u32,
    members: &Members,
) {
    let prepared = BuyerPreparation::new(search).prepare_buyer(members.item, span, round);
    let actors = search.config.actors;
    AppendLists::of(search).append_item(
        comptime!(AppendList::Jobs),
        comptime!(round.append_block()),
        members.item,
        actors,
        prepared.job,
        members,
    );
    if comptime!(round == PreparationRound::Capture) {
        AppendLists::of(search).append_item(
            comptime!(AppendList::Candidates),
            comptime!(AppendBlock::Group),
            members.item,
            actors,
            prepared.candidate,
            members,
        );
    }
}
