use super::super::routing::RouteWalk;
use super::booking::{BookingQueue, BookingRecords};
use super::compaction::Staging;
use super::dispatch::ResourceIndex;
use super::owners::ShareTotal;
use super::*;
use crate::railway::freight::owners::accrue_demand;
use bad_econ_core::{system, system::Config};
use bad_econ_world::{
    host::{Books, Control},
    tables::actor,
};

#[system(threads)]
#[access(reads(Actor::cash))]
pub(super) fn snapshot_freight_budgets(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        BalanceSnapshot::new(&settlement).run(members.item);
    }
}

#[system(threads)]
#[access(reads(Actor::cash, Actor::inventory, Actor::rail_ledger))]
pub(super) fn open_freight_bookings(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        Initialization::new(&settlement).run(members.item, &members);
    }
}

#[system(threads)]
#[access(reads(Actor::inventory), writes(Actor::rail_ledger))]
pub(super) fn release_freight_capacity(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let mut settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        Release::new(&settlement).run(members.item);
    }
    match comptime!((settlement.market.fusion, settlement.market.execution.wave())) {
        (DispatchFusion::Fused, Wave::Initial) => {
            if members.item == 0 {
                queue_bookings(
                    &mut settlement.market.progress,
                    &settlement.control.words,
                    members.width,
                    settlement.market.share_chunks,
                    comptime!(Execution::Buffered(Wave::Retry)),
                );
            }
        }
        _ => {}
    }
}

#[system(threads)]
#[access(writes(
    Actor::cash,
    Actor::goods_used,
    Actor::inventory,
    Actor::outbound_freight,
    Actor::rail_revenue,
    Actor::sales,
    Actor::used
))]
pub(super) fn settle_freight_accounts(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        AccountSettlement::new(&settlement).run(members.item);
    }
}

#[derive(CubeType)]
pub struct WordBalance<'a> {
    words: &'a mut [u32],
    offset: usize,
}

#[cube]
impl<'a> WordBalance<'a> {
    pub(super) fn at(words: &'a mut [u32], offset: usize) -> Self {
        WordBalance::<'a> { words, offset }
    }

    pub(super) fn load(&self) -> Ticks {
        ticks(self.words[self.offset], self.words[self.offset + 1])
    }

    pub(super) fn store(&mut self, amount: Ticks) {
        self.words[self.offset] = amount.extract(LOW_WORD);
        self.words[self.offset + 1] = amount.extract(HIGH_WORD);
    }

    pub(super) fn accrue(&mut self, total: &ShareTotal, control: &mut [u32]) {
        let sum = plus(self.load(), total.value);
        self.store(sum.value);
        if (total.overflow | u32::cast_from(!sum.faults.is_empty())) != 0 {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
    }
}

const TRACKED_REGIONS: u32 = 16;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FreightFit { Tracking = 0, Allowed = 1, Denied = 2, Exhaustive = 3 }
}

#[derive(CubeType)]
pub struct CapacityRequest<'a> {
    config: &'a EconomyConfig,
    resources: &'a [u32],
    path: &'a FreightRoute,
    quantity: Ticks,
    sender: u32,
    deposit: Ticks,
}

#[cube]
impl<'a> CapacityRequest<'a> {
    pub fn new(
        config: &'a EconomyConfig,
        resources: &'a [u32],
        path: &'a FreightRoute,
        quantity: Ticks,
        sender: u32,
        deposit: Ticks,
    ) -> Self {
        CapacityRequest::<'a> {
            config,
            resources,
            path,
            quantity,
            sender,
            deposit,
        }
    }

    fn available(&self, resource: u32) -> Ticks {
        load_tick_pair(
            self.resources,
            resource as usize * RESOURCE_WORDS,
            comptime!(ResourceWords::BALANCE),
        )
    }

    fn funded(&self, control: &mut [u32]) -> bool {
        !lt(
            self.available(self.sender),
            positive(
                times(self.quantity, self.path.fee).record(control),
                self.deposit,
            ),
        )
    }

    fn walk_regions(&self, initial: u32, upper: Ticks) -> u32 {
        let mut state = initial;
        let mut walk = RouteWalk::new(self.path);
        let mut record = u32::new(comptime!(i64::from(u32::MAX)));
        if state == code_word::<FreightFit>(FreightFit::Tracking) {
            record = walk.next_region(&self.config.transport.rail);
        }
        while record < self.config.transport.rail.region_count
            && state == code_word::<FreightFit>(FreightFit::Tracking)
        {
            let stock = self.available(self.config.actors + record);
            state = select(
                lt(stock, self.quantity),
                code_word::<FreightFit>(FreightFit::Denied),
                select(
                    lt(stock, upper),
                    code_word::<FreightFit>(FreightFit::Exhaustive),
                    code_word::<FreightFit>(FreightFit::Tracking),
                ),
            );
            record = walk.next_region(&self.config.transport.rail);
        }
        state
    }

    pub fn fits_tracked(&self, control: &mut [u32]) -> bool {
        let funded = self.funded(control);
        let upper = times(self.quantity, self.config.transport.rail.nodes).record(control);
        let mut state = select(
            funded,
            select(
                self.quantity.extract(HIGH_WORD) == 0,
                code_word::<FreightFit>(FreightFit::Tracking),
                code_word::<FreightFit>(FreightFit::Exhaustive),
            ),
            code_word::<FreightFit>(FreightFit::Denied),
        );
        let mut records = Array::<u32>::new(comptime!(TRACKED_REGIONS as usize));
        let mut counts = Array::<u32>::new(comptime!(TRACKED_REGIONS as usize));
        let mut tracked = 0u32;
        let mut walk = RouteWalk::new(self.path);
        let mut record = u32::new(comptime!(i64::from(u32::MAX)));
        if state == code_word::<FreightFit>(FreightFit::Tracking) {
            record = walk.next_region(&self.config.transport.rail);
        }
        while record < self.config.transport.rail.region_count
            && state == code_word::<FreightFit>(FreightFit::Tracking)
        {
            let mut slot = tracked;
            for index in 0..tracked {
                if records[index as usize] == record {
                    slot = index;
                }
            }
            state = select(
                slot < TRACKED_REGIONS,
                code_word::<FreightFit>(FreightFit::Tracking),
                code_word::<FreightFit>(FreightFit::Exhaustive),
            );
            if state == code_word::<FreightFit>(FreightFit::Tracking) {
                if slot == tracked {
                    records[slot as usize] = record;
                    counts[slot as usize] = 0;
                    tracked += 1;
                }
                counts[slot as usize] += 1;
                let required = times(self.quantity, counts[slot as usize]).record(control);
                let stock = self.available(self.config.actors + record);
                state = select(
                    lt(stock, upper) && lt(stock, required),
                    code_word::<FreightFit>(FreightFit::Denied),
                    code_word::<FreightFit>(FreightFit::Tracking),
                );
                record = walk.next_region(&self.config.transport.rail);
            }
        }
        state = select(
            state == code_word::<FreightFit>(FreightFit::Tracking),
            code_word::<FreightFit>(FreightFit::Allowed),
            state,
        );
        let mut allowed = state == code_word::<FreightFit>(FreightFit::Allowed);
        if state == code_word::<FreightFit>(FreightFit::Exhaustive) {
            allowed = self.fits_exhaustive(control);
        }
        allowed
    }

    pub fn fits(&self, control: &mut [u32]) -> bool {
        let nodes = self.config.transport.rail.nodes;
        let mut state = code_word::<FreightFit>(FreightFit::Exhaustive);
        if self.quantity.extract(HIGH_WORD) == 0
            && self.path.carrier < self.config.transport.rail.company_count
            && self.path.origin < nodes
            && self.path.destination < nodes
        {
            let funded = self.funded(control);
            let original_upper = times(self.quantity, nodes).record(control);
            let base = rail_network::route_cell(
                &self.config.transport.rail,
                self.path.carrier,
                self.path.origin,
                self.path.destination,
            );
            let visits = self
                .config
                .transport
                .rail
                .routes
                .get(base + RouteCell::VISITS as u32);
            let upper = minimum(original_upper, times(self.quantity, visits).record(control));
            state = self.walk_regions(
                select(
                    funded,
                    select(
                        visits > 0,
                        code_word::<FreightFit>(FreightFit::Tracking),
                        code_word::<FreightFit>(FreightFit::Exhaustive),
                    ),
                    code_word::<FreightFit>(FreightFit::Denied),
                ),
                upper,
            );
        }
        let mut allowed = state == code_word::<FreightFit>(FreightFit::Tracking);
        if state == code_word::<FreightFit>(FreightFit::Exhaustive) {
            allowed = self.fits_tracked(control);
        }
        allowed
    }

    pub fn fits_exhaustive(&self, control: &mut [u32]) -> bool {
        let mut allowed = self.funded(control);
        let mut walk = RouteWalk::new(self.path);
        let mut record = walk.next_region(&self.config.transport.rail);
        let upper = times(self.quantity, self.config.transport.rail.nodes).record(control);
        while record < self.config.transport.rail.region_count && allowed {
            let stock = self.available(self.config.actors + record);
            if lt(stock, upper) {
                let required = times(
                    self.quantity,
                    self.path.visits(&self.config.transport.rail, record),
                )
                .record(control);
                allowed = !lt(stock, required);
            }
            record = walk.next_region(&self.config.transport.rail);
        }
        allowed
    }
}
#[derive(CubeType)]
pub struct ResourceTable {
    resources: Box<[u32]>,
}

#[cube]
impl ResourceTable {
    pub(super) fn of(input: &FreightSettlement) -> ResourceTable {
        ResourceTable {
            resources: input.market.resources.clone(),
        }
    }

    pub(super) fn budget(&self, resource: u32) -> Ticks {
        load_tick_pair(
            &self.resources,
            resource as usize * RESOURCE_WORDS,
            comptime!(ResourceWords::BALANCE),
        )
    }

    fn consumed(&self, resource: u32) -> Ticks {
        load_tick_pair(
            &self.resources,
            resource as usize * RESOURCE_WORDS,
            comptime!(ResourceWords::CONSUMED),
        )
    }

    pub(super) fn contested(&self, resource: u32) -> bool {
        let base = resource as usize * RESOURCE_WORDS;
        self.resources[base + ResourceWords::REQUEST_OVERFLOW] != 0
            || lt(
                self.budget(resource),
                load_tick_pair(&self.resources, base, comptime!(ResourceWords::REQUESTED)),
            )
    }

    pub fn claims(&self, resource: u32) -> u32 {
        self.resources[resource as usize * RESOURCE_WORDS + ResourceWords::CLAIMS]
    }

    fn demand(&self, resource: u32) -> Ticks {
        let base = resource as usize * RESOURCE_WORDS;
        maximum(
            claims::demand(
                &self.resources,
                base + ResourceWords::REQUESTED,
                base + ResourceWords::REQUEST_OVERFLOW,
            ),
            claims::demand(
                &self.resources,
                base + ResourceWords::PREFERRED,
                base + ResourceWords::PREFERRED_OVERFLOW,
            ),
        )
    }

    pub(super) fn reset(&mut self, resource: u32, resources: u32) {
        if resource < resources {
            for offset in ResourceWords::REQUESTED..RESOURCE_WORDS {
                self.resources[resource as usize * RESOURCE_WORDS + offset] = 0;
            }
        }
    }

    pub(super) fn store_balance(&mut self, resource: u32, balance: Ticks) {
        WordBalance::at(
            &mut self.resources,
            resource as usize * RESOURCE_WORDS + ResourceWords::BALANCE,
        )
        .store(balance);
    }

    pub(super) fn accrue_requested(&mut self, resource: u32, total: &ShareTotal) {
        let base = resource as usize * RESOURCE_WORDS;
        accrue_demand(
            &mut self.resources,
            base + ResourceWords::REQUESTED,
            base + ResourceWords::REQUEST_OVERFLOW,
            total,
        );
    }

    pub(super) fn accrue_preferred(&mut self, resource: u32, total: &ShareTotal) {
        let base = resource as usize * RESOURCE_WORDS;
        accrue_demand(
            &mut self.resources,
            base + ResourceWords::PREFERRED,
            base + ResourceWords::PREFERRED_OVERFLOW,
            total,
        );
    }

    pub(super) fn add_claims(&mut self, resource: u32, count: u32) {
        let word = resource as usize * RESOURCE_WORDS + ResourceWords::CLAIMS;
        let claims = self.resources[word];
        self.resources[word] = claims + count;
    }

    pub(super) fn accrue_consumed(
        &mut self,
        resource: u32,
        total: &ShareTotal,
        control: &mut [u32],
    ) {
        WordBalance::at(
            &mut self.resources,
            resource as usize * RESOURCE_WORDS + ResourceWords::CONSUMED,
        )
        .accrue(total, control);
    }

    pub(super) fn fits(
        &self,
        config: &EconomyConfig,
        path: &FreightRoute,
        quantity: Ticks,
        sender: u32,
        deposit: Ticks,
        control: &mut [u32],
    ) -> bool {
        CapacityRequest::new(config, &self.resources, path, quantity, sender, deposit).fits(control)
    }
}

#[derive(CubeType)]
pub struct AccountTable {
    accounts: Box<[u32]>,
}

#[cube]
impl AccountTable {
    pub(super) fn of(input: &FreightSettlement) -> AccountTable {
        AccountTable {
            accounts: input.market.accounts.clone(),
        }
    }

    pub(super) fn allowed(&self, buyer: u32) -> bool {
        self.accounts[buyer as usize * ACCOUNT_WORDS + AccountWords::DENIED] == 0
    }

    pub(super) fn allow(&mut self, buyer: u32) {
        self.accounts[buyer as usize * ACCOUNT_WORDS + AccountWords::DENIED] = 0;
    }

    pub(super) fn deny(&mut self, buyer: u32) {
        self.accounts[buyer as usize * ACCOUNT_WORDS + AccountWords::DENIED] |= 1;
    }

    fn clear(&mut self, actor: u32) {
        for field in 0..ACCOUNT_WORDS {
            self.accounts[actor as usize * ACCOUNT_WORDS + field] = 0;
        }
    }

    fn amount(&self, actor: u32, #[comptime] word: usize) -> Ticks {
        load_tick_pair(&self.accounts, actor as usize * ACCOUNT_WORDS, word)
    }

    pub(super) fn accrue(
        &mut self,
        actor: u32,
        #[comptime] word: usize,
        total: &ShareTotal,
        control: &mut [u32],
    ) {
        WordBalance::at(&mut self.accounts, actor as usize * ACCOUNT_WORDS + word)
            .accrue(total, control);
    }
}

#[derive(CubeType)]
pub struct BalanceSnapshot<'a> {
    config: &'a EconomyConfig,
    state: Words,
    progress: Box<[u32]>,
    index: ResourceIndex<'a>,
    resources: ResourceTable,
}

#[cube]
impl<'a> BalanceSnapshot<'a> {
    pub(super) fn new(input: &'a FreightSettlement) -> Self {
        BalanceSnapshot::<'a> {
            config: &input.books.config,
            state: input.books.words.clone(),
            progress: input.market.progress.clone(),
            index: ResourceIndex::of(input),
            resources: ResourceTable::of(input),
        }
    }

    pub(super) fn run(&mut self, invocation: u32) {
        let id = self.index.resource(invocation);
        if invocation == 0 {
            self.progress[comptime!(Wave::Initial.progress())] = 0;
            self.progress[comptime!(Wave::Retry.progress())] = 0;
        }
        if id < self.config.actors {
            self.resources.store_balance(
                id,
                Ledger::new(&self.state, self.config).value(Field::Cash, id),
            );
        }
    }
}

#[derive(CubeType)]
pub struct Initialization<'a> {
    config: &'a EconomyConfig,
    parameters: &'a FreightParameters,
    control: Box<[u32]>,
    state: Words,
    actors: ActorTable,
    statuses: Words,
    index: ResourceIndex<'a>,
    resources: ResourceTable,
    accounts: AccountTable,
    records: BookingRecords,
    queue: BookingQueue,
    staging: Staging,
}

#[cube]
impl<'a> Initialization<'a> {
    pub(super) fn new(input: &'a FreightSettlement) -> Self {
        Initialization::<'a> {
            config: &input.books.config,
            parameters: &input.market.parameters,
            control: input.control.words.clone(),
            state: input.books.words.clone(),
            actors: input.books.actors.clone(),
            statuses: input.market.scratch.clone(),
            index: ResourceIndex::of(input),
            resources: ResourceTable::of(input),
            accounts: AccountTable::of(input),
            records: BookingRecords::of(input),
            queue: BookingQueue::of(input),
            staging: Staging::of(input),
        }
    }

    pub(super) fn run(&mut self, invocation: u32, members: &Members) {
        let id = self.index.resource(invocation);
        let actors = self.config.actors;
        let resources = actors + self.config.transport.rail.region_count;
        self.resources.reset(id, resources);
        if id < actors {
            let cash = Ledger::new(&self.state, self.config).value(Field::Cash, id);
            let available = minimum(cash, self.resources.budget(id));
            self.resources.store_balance(id, available);
            self.accounts.clear(id);
        }
        let queued = self.open_booking(invocation);
        if id >= actors && id < resources {
            let capacity = RegionalCapacity::new(&self.config.transport.rail, id - actors);
            let stock = capacity.value(
                &Ledger::new(&self.state, self.config),
                comptime!(RailCapacityField::Available),
            );
            self.resources.store_balance(id, stock);
        }
        let limit = self.parameters.active(&self.control);
        self.staging.count_queue(invocation, queued, limit, members);
    }

    fn open_booking(&mut self, invocation: u32) -> u32 {
        let mut queued = max_word();
        if invocation < self.parameters.active(&self.control) {
            let buyer = self.queue.buyer(invocation);
            let status = KernelEventStatus::load(
                &self.statuses,
                scratch_slot(ScratchRegion::Statuses, self.parameters.count, buyer),
            );
            let shipment = status.contains(comptime!(EventStatus::Accepted))
                && !self.actors.kind(buyer).is_household();
            self.records.set_state(
                buyer,
                Code::select(
                    shipment,
                    Code::of(BookingState::Pending),
                    Code::of(BookingState::Complete),
                ),
            );
            queued = select(shipment, invocation, u32::MAX);
        }
        queued
    }
}

#[derive(CubeType)]
pub struct Release<'a> {
    config: &'a EconomyConfig,
    state: Words,
    index: ResourceIndex<'a>,
    resources: ResourceTable,
}

#[cube]
impl<'a> Release<'a> {
    pub(super) fn new(input: &'a FreightSettlement) -> Self {
        Release::<'a> {
            config: &input.books.config,
            state: input.books.words.clone(),
            index: ResourceIndex::of(input),
            resources: ResourceTable::of(input),
        }
    }

    pub(super) fn run(&mut self, invocation: u32) {
        let id = self.index.resource(invocation);
        let actors = self.config.actors;
        let resources = actors + self.config.transport.rail.region_count;
        if id < resources {
            let available = self.resources.budget(id);
            let used = self.resources.consumed(id);
            self.resources.store_balance(id, minus(available, used));
        }
        if id >= actors && id < resources {
            let region = id - actors;
            let capacity = RegionalCapacity::new(&self.config.transport.rail, region);
            let available = self.resources.budget(id);
            let mut ledger = Ledger::new(&self.state, self.config);
            capacity.set(
                &mut ledger,
                comptime!(RailCapacityField::Available),
                available,
            );
            let level = capacity.level(&ledger);
            let before = plus(available, self.resources.consumed(id)).value;
            let used = minus(
                times32(level, self.config.transport.rail.units_per_level),
                before,
            );
            let wanted = claims::saturated_sum(used, self.resources.demand(id));
            let previous = capacity.value(&ledger, comptime!(RailCapacityField::Demand));
            capacity.set(
                &mut ledger,
                comptime!(RailCapacityField::Demand),
                maximum(previous, wanted),
            );
        }
        self.resources.reset(id, resources);
    }
}

#[derive(CubeType)]
pub struct AccountSettlement<'a> {
    config: &'a EconomyConfig,
    control: Box<[u32]>,
    state: Words,
    index: ResourceIndex<'a>,
    accounts: AccountTable,
}

#[cube]
impl<'a> AccountSettlement<'a> {
    pub(super) fn new(input: &'a FreightSettlement) -> Self {
        AccountSettlement::<'a> {
            config: &input.books.config,
            control: input.control.words.clone(),
            state: input.books.words.clone(),
            index: ResourceIndex::of(input),
            accounts: AccountTable::of(input),
        }
    }

    pub(super) fn run(&mut self, invocation: u32) {
        let id = self.index.resource(invocation);
        let mut ledger = Ledger::new(&self.state, self.config);
        if id < self.config.actors {
            let cost = self.accounts.amount(id, comptime!(AccountWords::COST));
            let revenue = self.accounts.amount(id, comptime!(AccountWords::REVENUE));
            let used = self.accounts.amount(id, comptime!(AccountWords::USED));
            let sold = self.accounts.amount(id, comptime!(AccountWords::SOLD));
            let cash = ledger.value(Field::Cash, id);
            let refund = self.accounts.amount(id, comptime!(AccountWords::REFUND));
            let cash = plus(
                minus(cash, cost),
                plus(revenue, refund).record(&mut self.control),
            )
            .record(&mut self.control);
            ledger.set(Field::Cash, id, cash);
            let freight =
                plus(ledger.value(Field::OutboundFreight, id), cost).record(&mut self.control);
            ledger.set(Field::OutboundFreight, id, minus(freight, refund));
            ledger.increase(&mut self.control, Field::RailRevenue, id, revenue);
            record_use(&mut ledger, &mut self.control, id, used);
            let stock = ledger.value(Field::Railway, id);
            ledger.set(Field::Railway, id, minus(stock, sold));
            ledger.increase(&mut self.control, Field::Sales, id, sold);
        }
    }
}
