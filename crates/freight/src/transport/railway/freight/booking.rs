use super::super::layout::StationAccess;
use super::super::routing::{RouteEvent, RouteWalk, TrackAccess};
use super::capacity::{AccountTable, ResourceTable};
use super::compaction::RetryQueue;
use super::owners::{RegionShare, ShareLane, ShareTable};
use super::*;
use crate::columns::InputGoods;
use bad_econ_core::{system, system::Config};
use bad_econ_world::{
    host::{Books, Control},
    tables::{actor, firm},
};

#[system(threads)]
#[access(reads(Actor::cartage_payable, Actor::delivery_escrow))]
pub(super) fn choose_freight_carriers(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        BookingRound::new(&settlement, SharePhase::Claims).run(&members);
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::first_input,
        Actor::grain_quote,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::price,
        Firm::retail_quote,
        Actor::sales,
        Actor::second_input
    ),
    writes(
        Actor::awaiting_cartage,
        Actor::cartage_payable,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::first_input_cost,
        Actor::goods_used,
        Actor::replacement_cost,
        Firm::retail_cost,
        Actor::road_freight,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::used
    )
)]
pub(super) fn commit_freight_bookings(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        BookingRound::new(&settlement, SharePhase::Commit).run(&members);
    }
}

#[cube]
pub(super) fn booking_word(order: u32, #[comptime] word: usize) -> u32 {
    order * BookingWords::WORDS as u32 + word as u32
}

#[derive(CubeType)]
pub struct ReadyBooking {
    pub(super) priority: u32,
    pub(super) order: u32,
    pub(super) buyer: u32,
    pub(super) seller: u32,
    pub(super) quantity: Ticks,
    pub(super) path: FreightRoute,
    road_days: u32,
    pub(super) deposit: Ticks,
}

#[derive(CubeType)]
pub(super) struct BookingRecords {
    words: Words,
}

#[cube]
impl BookingRecords {
    pub(super) fn of(input: &FreightSettlement) -> BookingRecords {
        BookingRecords {
            words: input.market.bookings.clone(),
        }
    }

    pub(super) fn state(&self, buyer: u32) -> Code<BookingState> {
        Code::<BookingState>::load(self.words.get(booking_word(buyer, BookingWords::STATE)))
    }

    pub(super) fn set_state(&mut self, buyer: u32, state: Code<BookingState>) {
        self.words
            .set(booking_word(buyer, BookingWords::STATE), state.bits());
    }

    pub(super) fn word(&self, buyer: u32, #[comptime] word: usize) -> u32 {
        self.words.get(booking_word(buyer, word))
    }

    fn set_word(&mut self, buyer: u32, #[comptime] word: usize, value: u32) {
        self.words.set(booking_word(buyer, word), value);
    }

    pub(super) fn amount(&self, buyer: u32, #[comptime] word: usize) -> Ticks {
        self.words.amount(booking_word(buyer, word))
    }

    fn set_amount(&mut self, buyer: u32, #[comptime] word: usize, amount: Ticks) {
        self.words.set_amount(booking_word(buyer, word), amount);
    }

    fn clear(&mut self, buyer: u32, #[comptime] phase: SharePhase) {
        match comptime!(phase) {
            SharePhase::Claims => {
                self.set_word(buyer, BookingWords::PREFERRED, u32::MAX);
                self.set_amount(buyer, BookingWords::CLAIM, zero());
            }
            SharePhase::Commit => {
                self.set_word(buyer, BookingWords::COMMITTED, 0u32);
                self.set_amount(buyer, BookingWords::DUE, zero());
                self.set_amount(buyer, BookingWords::REFUND, zero());
                self.set_amount(buyer, BookingWords::USED, zero());
            }
        }
    }
}

#[derive(CubeType)]
pub(super) struct Orders {
    proposals: Words,
    bookings: Words,
    good: u32,
    #[cube(comptime)]
    indexing: OrderIndexing,
}

#[cube]
impl Orders {
    pub(super) fn of(input: &FreightSettlement) -> Orders {
        Orders {
            proposals: input.market.proposals.clone(),
            bookings: input.market.bookings.clone(),
            good: input.market.parameters.good,
            indexing: comptime!(input.market.indexing),
        }
    }

    pub(super) fn quantity(&self, order: u32) -> Ticks {
        proposal_quantity(&self.proposals, order)
    }

    pub(super) fn seller(&self, order: u32) -> u32 {
        self.proposals
            .get(proposal_word(order, ProposalLayout::ACTOR))
    }

    pub(super) fn buyer(&self, order: u32) -> u32 {
        match comptime!(self.indexing) {
            OrderIndexing::Buyers => order,
            OrderIndexing::Consignments => {
                self.bookings.get(booking_word(order, BookingWords::BUYER))
            }
        }
    }

    fn good(&self, order: u32) -> u32 {
        match comptime!(self.indexing) {
            OrderIndexing::Buyers => self.good,
            OrderIndexing::Consignments => {
                self.bookings.get(booking_word(order, BookingWords::GOOD))
            }
        }
    }

    fn bought(&self, order: u32) -> u32 {
        self.bookings.get(booking_word(order, BookingWords::BOUGHT))
    }
}

#[derive(CubeType)]
pub struct BookingQueue {
    queue: Words,
    sorted: Words,
    progress: Box<[u32]>,
    actors: u32,
    sort_source: u32,
    count: u32,
    #[cube(comptime)]
    wave: Wave,
}

#[cube]
impl BookingQueue {
    pub(super) fn of(input: &FreightSettlement) -> BookingQueue {
        BookingQueue {
            queue: input.market.queue.clone(),
            sorted: input.market.scratch.clone(),
            progress: input.market.progress.clone(),
            actors: input.books.config.actors,
            sort_source: input.market.parameters.sort_source,
            count: input.market.parameters.count,
            wave: comptime!(input.market.execution.wave()),
        }
    }

    pub(super) fn active(&self) -> u32 {
        self.progress[comptime!(self.wave.progress())]
    }

    fn word(&self, #[comptime] wave: Wave, slot: u32) -> u32 {
        let offset = match comptime!(wave) {
            Wave::Initial => 0u32,
            Wave::Retry => self.actors,
        };
        offset + slot
    }

    pub(super) fn priority(&self, slot: u32) -> u32 {
        self.queue.get(self.word(comptime!(self.wave), slot))
    }

    pub(super) fn buyer(&self, priority: u32) -> u32 {
        let sorted = SortedOrders::new(self.sort_source, self.count);
        self.sorted.get(sorted.buyer(priority))
    }

    pub(super) fn slot_buyer(&self, slot: u32) -> u32 {
        self.buyer(self.priority(slot))
    }

    pub(super) fn enqueue(&mut self, #[comptime] wave: Wave, slot: u32, priority: u32) {
        let word = self.word(wave, slot);
        self.queue.set(word, priority);
    }
}

#[derive(CubeType)]
pub struct Bookings {
    pub(super) orders: Orders,
    pub(super) records: BookingRecords,
    state: Words,
    actors: ActorTable,
}

#[cube]
impl Bookings {
    pub(super) fn of(input: &FreightSettlement) -> Bookings {
        Bookings {
            orders: Orders::of(input),
            records: BookingRecords::of(input),
            state: input.books.words.clone(),
            actors: input.books.actors.clone(),
        }
    }

    pub(super) fn request(&self, config: &EconomyConfig, order: u32) -> FreightRequest {
        FreightRequest::new(
            &self.actors,
            config,
            self.orders.buyer(order),
            self.orders.seller(order),
        )
    }

    fn deposit(
        &self,
        config: &EconomyConfig,
        control: &mut [u32],
        buyer: u32,
        seller: u32,
        quantity: Ticks,
    ) -> Ticks {
        let economy = EconomyView::new(&self.state, &self.actors, config);
        let payment =
            cartage::FreightPayment::new(&economy, buyer, economy.actors.distance(buyer, seller));
        minimum(
            economy.ledger.value(Field::DeliveryEscrow, buyer),
            times(quantity, payment.buyer_rate).record(control),
        )
    }

    pub(super) fn ready(
        &self,
        config: &EconomyConfig,
        control: &mut [u32],
        order: u32,
        priority: u32,
    ) -> ReadyBooking {
        let buyer = self.orders.buyer(order);
        let seller = self.orders.seller(order);
        let request = FreightRequest::new(&self.actors, config, buyer, seller);
        let quantity = self.orders.quantity(order);
        let deposit = self.deposit(config, control, buyer, seller, quantity);
        ReadyBooking {
            deposit,
            priority,
            order,
            buyer,
            seller,
            quantity,
            path: request.candidate(config, self.records.word(order, BookingWords::CARRIER)),
            road_days: request.animal_days,
        }
    }
}

#[derive(CubeType)]
struct CarrierChoice {
    request: FreightRequest,
    selected: FreightRoute,
    preferred: FreightRoute,
    seller: u32,
    amount: Ticks,
    deposit: Ticks,
    start: u32,
    end: u32,
}

#[derive(CubeType)]
struct DeliveryCharges {
    due: Ticks,
    refund: Ticks,
    used: Ticks,
    pickup: bool,
}

#[derive(CubeType)]
struct Deliveries<'a> {
    config: &'a EconomyConfig,
    control: Box<[u32]>,
    state: Words,
    actors: ActorTable,
    day: u32,
}

#[cube]
impl<'a> Deliveries<'a> {
    fn price_input(&mut self, booking: &ReadyBooking, good: u32) {
        let trip = self.actors.distance(booking.buyer, booking.seller);
        let fare = cartage::FreightPayment::fare(
            self.config,
            trip,
            &booking.path.route(&self.config.transport.rail),
        );
        let mut ledger = Ledger::new(&self.state, self.config);
        let terms =
            crate::columns::TradeFields::new(&self.actors, self.config, booking.seller, good);
        let price = plus(ledger.value_at(terms.price, booking.seller), ticks(fare, 0))
            .record(&mut self.control);
        InputGoods::record_cost(&mut ledger, &self.actors, booking.buyer, good, price);
    }

    fn charges(&mut self, booking: &ReadyBooking) -> DeliveryCharges {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let payment = cartage::FreightPayment::new(
            &economy,
            booking.buyer,
            economy.actors.distance(booking.buyer, booking.seller),
        );
        let cost = times(booking.quantity, booking.path.fee).record(&mut self.control);
        DeliveryCharges {
            due: positive(cost, booking.deposit),
            refund: positive(booking.deposit, cost),
            used: times(
                booking.quantity,
                booking.path.units(&self.config.transport.rail),
            )
            .record(&mut self.control),
            pickup: payment.buyer_rate > 0,
        }
    }

    fn convert(&mut self, booking: &ReadyBooking, good: u32, charges: &DeliveryCharges) {
        self.release_fare(booking);
        self.schedule(booking, good);
        if charges.pickup {
            let mut ledger = Ledger::new(&self.state, self.config);
            ledger.increase(
                &mut self.control,
                Field::Cash,
                booking.buyer,
                charges.refund,
            );
            record_use(&mut ledger, &mut self.control, booking.buyer, charges.used);
        }
    }

    fn release_fare(&mut self, booking: &ReadyBooking) {
        let buyer = booking.buyer;
        let mut ledger = Ledger::new(&self.state, self.config);
        let payable = ledger.value(Field::CartagePayable, buyer);
        let waived = times(
            booking.quantity,
            cartage::rate(self.config, booking.road_days),
        )
        .record(&mut self.control);
        ledger.set(
            Field::CartagePayable,
            buyer,
            minus(payable, minus(waived, booking.deposit)),
        );
        let reserved = ledger.value(Field::DeliveryEscrow, buyer);
        ledger.set(
            Field::DeliveryEscrow,
            buyer,
            minus(reserved, booking.deposit),
        );
    }

    fn schedule(&mut self, booking: &ReadyBooking, good: u32) {
        let buyer = booking.buyer;
        let amount = booking.quantity;
        let mut ledger = Ledger::new(&self.state, self.config);
        let old_field = cartage::waiting_field(self.config, good, booking.road_days);
        let waiting = ledger.value(Field::RoadFreight, buyer);
        ledger.set(Field::RoadFreight, buyer, minus(waiting, amount));
        let new_field = LedgerField::shipment(
            self.config,
            good - 1,
            (self.day + booking.path.days) % self.config.ring,
        );
        let old = ledger.value_at(old_field, buyer);
        let new = plus(ledger.value_at(new_field, buyer), amount).record(&mut self.control);
        ledger.set_at(old_field, buyer, minus(old, amount));
        ledger.set_at(new_field, buyer, new);
    }
}

#[system(threads)]
#[access(
    reads(Actor::enterprise_model, Actor::first_input, Actor::second_input),
    writes(
        Actor::awaiting_cartage,
        Actor::cartage_payable,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::first_input_cost,
        Actor::goods_used,
        Actor::inventory,
        Actor::replacement_cost,
        Firm::retail_cost,
        Actor::road_freight,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::used
    )
)]
pub(super) fn deliver_consignments(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        ConsignmentRun::new(&settlement).deliver(members.item);
    }
}

#[derive(CubeType)]
struct ConsignmentRun<'a> {
    bookings: Bookings,
    deliveries: Deliveries<'a>,
    active: u32,
}

#[cube]
impl<'a> ConsignmentRun<'a> {
    fn new(input: &'a FreightSettlement) -> Self {
        ConsignmentRun::<'a> {
            bookings: Bookings::of(input),
            deliveries: Deliveries::<'a> {
                config: &input.books.config,
                control: input.control.words.clone(),
                state: input.books.words.clone(),
                actors: input.books.actors.clone(),
                day: input.market.parameters.day,
            },
            active: input.market.parameters.active(&input.control.words),
        }
    }

    fn opens(&self, order: u32) -> bool {
        order == 0
            || self.bookings.orders.buyer(max(order, 1) - 1) != self.bookings.orders.buyer(order)
    }

    fn deliver(&mut self, first: u32) {
        if first < self.active && self.opens(first) {
            let buyer = self.bookings.orders.buyer(first);
            let mut saved = zero();
            let mut order = first;
            let mut delivering = true;
            while delivering {
                saved = plus(saved, self.deliver_order(order)).value;
                let next = order + 1;
                let mut same_good = false;
                delivering = next < self.active;
                if delivering {
                    delivering = self.bookings.orders.buyer(next) == buyer;
                    same_good = delivering
                        && self.bookings.orders.good(next) == self.bookings.orders.good(order);
                }
                if !same_good {
                    self.pass_on(order, saved);
                    saved = zero();
                }
                order = next;
            }
        }
    }

    fn deliver_order(&mut self, order: u32) -> Ticks {
        let mut refund = zero();
        if self.bookings.records.word(order, BookingWords::COMMITTED) == 1 {
            let booking = self.bookings.ready(
                self.deliveries.config,
                &mut self.deliveries.control,
                order,
                0u32,
            );
            let good = self.bookings.orders.good(order);
            let charges = self.deliveries.charges(&booking);
            self.deliveries.convert(&booking, good, &charges);
            refund = charges.refund;
        }
        refund
    }

    fn pass_on(&mut self, order: u32, saved: Ticks) {
        let saving = divide(saved, max(self.bookings.orders.bought(order), 1));
        let mut ledger = Ledger::new(&self.deliveries.state, self.deliveries.config);
        InputGoods::lower_cost(
            &mut ledger,
            &self.deliveries.actors,
            self.bookings.orders.buyer(order),
            self.bookings.orders.good(order),
            saving,
        );
    }
}

#[derive(CubeType)]
pub struct BookingRound<'a> {
    config: &'a EconomyConfig,
    parameters: &'a FreightParameters,
    control: Box<[u32]>,
    queue: BookingQueue,
    retries: RetryQueue,
    bookings: Bookings,
    resources: ResourceTable,
    accounts: AccountTable,
    shares: ShareTable,
    #[cube(comptime)]
    phase: SharePhase,
    #[cube(comptime)]
    execution: Execution,
}

#[cube]
impl<'a> BookingRound<'a> {
    pub(super) fn new(input: &'a FreightSettlement, #[comptime] phase: SharePhase) -> Self {
        BookingRound::<'a> {
            config: &input.books.config,
            parameters: &input.market.parameters,
            control: input.control.words.clone(),
            queue: BookingQueue::of(input),
            retries: RetryQueue::of(
                input,
                comptime!(RetryRole::booking(phase, input.market.execution)),
            ),
            bookings: Bookings::of(input),
            resources: ResourceTable::of(input),
            accounts: AccountTable::of(input),
            shares: ShareTable::of(input),
            phase,
            execution: comptime!(input.market.execution),
        }
    }

    pub(super) fn run(&mut self, members: &Members) {
        let active = self.queue.active();
        let chunks = self.shares.used_chunks(active);
        if members.item == 0 {
            self.retries.open();
        }
        if members.group < chunks {
            let span = self.shares.span(active);
            let start = min(members.group * span, active);
            let end = min(start + span, active);
            let mut retries = 0u32;
            let mut shared = 0u32;
            let mut slot = start + members.unit;
            while slot < end {
                let queued = self.process(slot);
                retries += self.retries.stage(slot, queued);
                shared += u32::cast_from(self.shares_booking(self.queue.slot_buyer(slot)));
                slot += members.width;
            }
            self.retries.count(retries, members);
            let tally = self.shares.group_sum(shared, members);
            if members.unit == 0 {
                self.shares.set_tally(members.group, tally);
            }
            if tally > 0 {
                sync_storage();
                sync_cube();
                let lane = ShareLane {
                    chunk: members.group,
                    unit: members.unit,
                    width: members.width,
                };
                self.shares.clear(&lane);
                for slot in start..end {
                    let buyer = self.queue.slot_buyer(slot);
                    match comptime!(self.phase) {
                        SharePhase::Claims => self.claim_shares(&lane, buyer),
                        SharePhase::Commit => self.commit_shares(&lane, buyer),
                    }
                }
            }
        }
    }

    fn process(&mut self, slot: u32) -> u32 {
        let mut queued = max_word();
        let priority = self.queue.priority(slot);
        let buyer = self.queue.buyer(priority);
        let state = self.bookings.records.state(buyer);
        self.bookings.records.clear(buyer, comptime!(self.phase));
        match comptime!(self.phase) {
            SharePhase::Claims => self.propose(buyer, state),
            SharePhase::Commit => {
                self.settle_ready(buyer, priority, state);
                queued = select(
                    self.bookings
                        .records
                        .state(buyer)
                        .is(BookingState::Retrying),
                    priority,
                    u32::MAX,
                );
            }
        }
        queued
    }

    fn propose(&mut self, buyer: u32, booking: Code<BookingState>) {
        if booking.is_not(BookingState::Complete) {
            self.accounts.allow(buyer);
            let mut choice = self.open_choice(buyer);
            self.retry_previous(&mut choice, buyer, booking);
            let tested = self.test_preferred(&mut choice, booking);
            self.scan_carriers(&mut choice, tested);
            self.record_choice(&choice, buyer);
        }
    }

    fn open_choice(&mut self, order: u32) -> CarrierChoice {
        let buyer = self.bookings.orders.buyer(order);
        let seller = self.bookings.orders.seller(order);
        let amount = self.bookings.orders.quantity(order);
        let deposit = self
            .bookings
            .deposit(self.config, &mut self.control, buyer, seller, amount);
        let request = FreightRequest::new(&self.bookings.actors, self.config, buyer, seller);
        let quoted = request.quoted_carrier(self.config);
        let preferred = request.candidate(self.config, quoted);
        self.bookings.records.set_word(
            order,
            BookingWords::PREFERRED,
            select(
                preferred.carrier < self.config.transport.rail.company_count,
                preferred.carrier,
                u32::MAX,
            ),
        );
        let origin = rail_network::station_access(
            &self.config.transport.rail,
            seller,
            StationAccess::STATION,
        );
        let mut start = 0u32;
        let mut end = 0u32;
        if (quoted < self.config.transport.rail.company_count
            || request.animal_days > self.config.ring)
            && origin < self.config.transport.rail.nodes
        {
            let carriers = rail_network::station_carriers(&self.config.transport.rail, origin);
            start = carriers.start;
            end = carriers.end;
        }
        CarrierChoice {
            selected: request.animal(),
            preferred,
            request,
            seller,
            amount,
            deposit,
            start,
            end,
        }
    }

    fn retry_previous(
        &mut self,
        choice: &mut CarrierChoice,
        buyer: u32,
        booking: Code<BookingState>,
    ) {
        if booking.is(BookingState::Retrying) {
            let previous = choice.request.candidate(
                self.config,
                self.bookings.records.word(buyer, BookingWords::CARRIER),
            );
            if self.resources.fits(
                self.config,
                &previous,
                choice.amount,
                choice.seller,
                choice.deposit,
                &mut self.control,
            ) {
                choice.selected.replace(&previous);
                choice.start = choice.end;
            }
        }
    }

    fn test_preferred(&mut self, choice: &mut CarrierChoice, booking: Code<BookingState>) -> u32 {
        let tested = select(
            booking.is(BookingState::Pending)
                && choice.amount.extract(HIGH_WORD) == 0
                && choice.request.animal_days <= self.config.ring
                && choice.preferred.carrier < self.config.transport.rail.company_count,
            choice.preferred.carrier,
            ROAD,
        );
        if tested < self.config.transport.rail.company_count
            && self.resources.fits(
                self.config,
                &choice.preferred,
                choice.amount,
                choice.seller,
                choice.deposit,
                &mut self.control,
            )
        {
            choice.selected.replace(&choice.preferred);
            choice.start = choice.end;
        }
        tested
    }

    fn scan_carriers(&mut self, choice: &mut CarrierChoice, tested: u32) {
        for entry in choice.start..choice.end {
            let company = rail_network::table_entry(&self.config.transport.rail, entry);
            let path = choice.request.candidate(self.config, company);
            if company != tested
                && path.carrier < self.config.transport.rail.company_count
                && path.preferred_to(&choice.selected)
                && self.resources.fits(
                    self.config,
                    &path,
                    choice.amount,
                    choice.seller,
                    choice.deposit,
                    &mut self.control,
                )
            {
                choice.selected.replace(&path);
            }
        }
    }

    fn record_choice(&mut self, choice: &CarrierChoice, buyer: u32) {
        self.bookings
            .records
            .set_state(buyer, Code::of(BookingState::Complete));
        if choice.selected.carrier < self.config.transport.rail.company_count {
            self.bookings
                .records
                .set_state(buyer, Code::of(BookingState::Ready));
            self.bookings
                .records
                .set_word(buyer, BookingWords::CARRIER, choice.selected.carrier);
            let cost = times(choice.amount, choice.selected.fee).record(&mut self.control);
            self.bookings.records.set_amount(
                buyer,
                BookingWords::CLAIM,
                positive(cost, choice.deposit),
            );
        }
    }

    fn settle_ready(&mut self, order: u32, priority: u32, state: Code<BookingState>) {
        if state.is(BookingState::Ready) {
            let booking = self
                .bookings
                .ready(self.config, &mut self.control, order, priority);
            self.commit(&booking);
        }
    }

    fn commit(&mut self, booking: &ReadyBooking) {
        let order = booking.order;
        let allowed = self.accounts.allowed(order);
        self.bookings
            .records
            .set_state(order, Code::of(BookingState::Retrying));
        if allowed {
            let mut delivery = Deliveries::<'a> {
                config: self.config,
                control: self.control.clone(),
                state: self.bookings.state.clone(),
                actors: self.bookings.actors.clone(),
                day: self.parameters.day,
            };
            let good = self.bookings.orders.good(order);
            let charges = delivery.charges(booking);
            match comptime!(self.bookings.orders.indexing) {
                OrderIndexing::Buyers => {
                    delivery.price_input(booking, good);
                    delivery.convert(booking, good, &charges);
                }
                OrderIndexing::Consignments => (),
            }
            self.record_commit(order, &charges);
        } else if comptime!(self.execution.wave() == Wave::Retry) {
            self.bookings
                .records
                .set_state(order, Code::of(BookingState::Complete));
        }
    }

    fn record_commit(&mut self, buyer: u32, charges: &DeliveryCharges) {
        self.bookings
            .records
            .set_word(buyer, BookingWords::COMMITTED, 1u32);
        self.bookings
            .records
            .set_amount(buyer, BookingWords::DUE, charges.due);
        self.bookings.records.set_amount(
            buyer,
            BookingWords::REFUND,
            select(charges.pickup, zero(), charges.refund),
        );
        self.bookings.records.set_amount(
            buyer,
            BookingWords::USED,
            select(charges.pickup, zero(), charges.used),
        );
        self.bookings
            .records
            .set_state(buyer, Code::of(BookingState::Complete));
    }

    fn shares_booking(&self, buyer: u32) -> bool {
        match comptime!(self.phase) {
            SharePhase::Claims => {
                self.bookings.records.word(buyer, BookingWords::PREFERRED)
                    < self.config.transport.rail.company_count
                    || self.bookings.records.state(buyer).is(BookingState::Ready)
            }
            SharePhase::Commit => self.bookings.records.word(buyer, BookingWords::COMMITTED) == 1,
        }
    }

    fn region_shares(
        &mut self,
        lane: &ShareLane,
        path: &FreightRoute,
        amount: Ticks,
        #[comptime] share: RegionShare,
    ) {
        let mut walk = RouteWalk::new(path);
        let mut record = walk.next_region(&self.config.transport.rail);
        while record < self.config.transport.rail.region_count {
            self.shares
                .add(lane, record, comptime!(share.word()), amount);
            if comptime!(share == RegionShare::Claimed) {
                self.shares.count(lane, record);
            }
            record = walk.next_region(&self.config.transport.rail);
        }
    }

    fn claim_shares(&mut self, lane: &ShareLane, buyer: u32) {
        let request = self.bookings.request(self.config, buyer);
        let amount = self.bookings.orders.quantity(buyer);
        let preferred = self.bookings.records.word(buyer, BookingWords::PREFERRED);
        if preferred < self.config.transport.rail.company_count {
            let path = request.candidate(self.config, preferred);
            self.region_shares(lane, &path, amount, comptime!(RegionShare::Preferred));
        }
        let claimed =
            self.bookings.records.state(buyer).is(BookingState::Ready) && !equal(amount, zero());
        if claimed {
            let path = request.candidate(
                self.config,
                self.bookings.records.word(buyer, BookingWords::CARRIER),
            );
            self.region_shares(lane, &path, amount, comptime!(RegionShare::Claimed));
        }
    }

    fn toll_share(
        &mut self,
        lane: &ShareLane,
        carrier: u32,
        access: &TrackAccess,
        quantity: Ticks,
    ) {
        let key = self.config.transport.rail.region_count + access.owner;
        let fee = access.fare(&self.config.transport.rail, carrier);
        if fee > 0 && lane.owns(key) {
            let toll = times(quantity, fee).record(&mut self.control);
            self.shares.add(lane, key, ShareWords::SECONDARY, toll);
        }
    }

    fn commit_shares(&mut self, lane: &ShareLane, buyer: u32) {
        if self.bookings.records.word(buyer, BookingWords::COMMITTED) == 1 {
            let request = self.bookings.request(self.config, buyer);
            let path = request.candidate(
                self.config,
                self.bookings.records.word(buyer, BookingWords::CARRIER),
            );
            let amount = self.bookings.orders.quantity(buyer);
            let regions = self.config.transport.rail.region_count;
            let mut units = 0u32;
            let mut walk = RouteWalk::new(&path);
            let mut event = walk.step(&self.config.transport.rail);
            while event != RouteEvent::DONE {
                if event == RouteEvent::REGION {
                    let record = walk.record;
                    self.shares.add(lane, record, ShareWords::PRIMARY, amount);
                    let owner = rail_network::region(
                        &self.config.transport.rail,
                        record,
                        RegionRecord::COMPANY,
                    );
                    self.shares
                        .add(lane, regions + owner, ShareWords::PRIMARY, amount);
                    units += 1;
                }
                if event == RouteEvent::TOLL {
                    self.toll_share(lane, path.carrier, &walk.closed, amount);
                }
                event = walk.step(&self.config.transport.rail);
            }
            let carrier = regions + path.carrier;
            if lane.owns(carrier) {
                let total = times(amount, units).value;
                let rate = rail_network::company(
                    &self.config.transport.rail,
                    path.carrier,
                    CompanyRecord::FREIGHT_RATE,
                );
                let revenue = times(total, rate).record(&mut self.control);
                self.shares
                    .add(lane, carrier, ShareWords::SECONDARY, revenue);
            }
        }
    }
}
