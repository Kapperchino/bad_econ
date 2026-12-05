use super::super::layout::StationAccess;
use super::super::routing::{RouteCursor, TrackAccess};
use super::*;
use crate::simulation::economy::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};

#[cube]
fn booking_word(buyer: u32, #[comptime] word: usize) -> u32 {
    buyer * BookingWords::WORDS as u32 + word as u32
}

#[derive(CubeType)]
pub(super) struct ReadyBooking {
    pub(super) priority: u32,
    pub(super) buyer: u32,
    pub(super) seller: u32,
    pub(super) quantity: Ticks,
    pub(super) path: FreightRoute,
    road_days: u32,
    pub(super) deposit: Ticks,
}

#[cube]
impl FreightSettlementTiles {
    fn account(&self, actor: u32, amount: Ticks, #[comptime] word: usize) {
        AtomicBalance::at(&self.accounts, actor as usize * ACCOUNT_WORDS + word)
            .add(amount, &self.control);
    }

    fn proposal_word(&self, buyer: u32, #[comptime] word: usize) -> u32 {
        self.proposals
            .get(buyer * ProposalLayout::WORDS as u32 + word as u32)
    }

    fn quantity(&self, buyer: u32) -> Ticks {
        ticks(
            self.proposal_word(buyer, ProposalLayout::QUANTITY_LOW),
            self.proposal_word(buyer, ProposalLayout::QUANTITY_HIGH),
        )
    }

    fn seller(&self, buyer: u32) -> u32 {
        self.proposal_word(buyer, ProposalLayout::ACTOR)
    }

    fn deposit(&mut self, buyer: u32, seller: u32, quantity: Ticks) -> Ticks {
        let economy = EconomyView::new(&self.state, &self.actors, &self.config);
        let payment = cartage::FreightPayment::new(
            &economy,
            buyer,
            seller,
            economy.actors.distance(buyer, seller),
        );
        minimum(
            economy.ledger.value(Field::DeliveryEscrow, buyer),
            times(quantity, max(payment.buyer_rate, payment.seller_rate)).record(&self.control),
        )
    }

    fn active_bookings(&self) -> u32 {
        self.progress[comptime!(self.execution.wave().progress())].load()
    }

    fn queue_word(&self, #[comptime] wave: Wave, slot: u32) -> u32 {
        let offset = match comptime!(wave) {
            Wave::Initial => 0u32,
            Wave::Retry => self.config.actors,
        };
        offset + slot
    }

    fn booking_priority(&self, slot: u32) -> u32 {
        self.queue
            .get(self.queue_word(comptime!(self.execution.wave()), slot))
    }

    fn booking_buyer(&self, priority: u32) -> u32 {
        let sorted = SortedOrders::new(self.parameters.sort_source, self.parameters.count);
        self.scratch.get(sorted.buyer(priority)) + self.parameters.offset
    }

    pub(super) fn process_booking(&mut self, invocation: u32) {
        if invocation < self.active_bookings() {
            let priority = self.booking_priority(invocation);
            let buyer = self.booking_buyer(priority);
            let state = self.bookings.get(booking_word(buyer, BookingWords::STATE));
            match comptime!(self.stage) {
                KernelStage::Propose => self.propose(buyer, state),
                _ => self.settle_ready(buyer, priority, state),
            }
        }
    }

    fn settle_ready(&mut self, buyer: u32, priority: u32, state: u32) {
        if state == code_word::<BookingState>(BookingState::Ready) {
            let booking = self.ready_booking(buyer, priority);
            match comptime!(self.stage) {
                KernelStage::EmitClaims => self.emit_claims(&booking),
                KernelStage::Commit => self.commit(&booking),
                _ => (),
            }
        }
    }

    fn ready_booking(&mut self, buyer: u32, priority: u32) -> ReadyBooking {
        let seller = self.seller(buyer);
        let request = FreightRequest::new(&self.actors, &self.config, buyer, seller);
        let quantity = self.quantity(buyer);
        let deposit = self.deposit(buyer, seller, quantity);
        ReadyBooking {
            deposit,
            priority,
            buyer,
            seller,
            quantity,
            path: request.candidate(
                &self.config,
                self.bookings
                    .get(booking_word(buyer, BookingWords::CARRIER)),
            ),
            road_days: request.animal_days,
        }
    }

    fn propose(&mut self, buyer: u32, booking: u32) {
        if booking != code_word::<BookingState>(BookingState::Complete) {
            self.accounts[buyer as usize * ACCOUNT_WORDS + AccountWords::DENIED].store(0);
            let seller = self.seller(buyer);
            let amount = self.quantity(buyer);
            let deposit = self.deposit(buyer, seller, amount);
            let request = FreightRequest::new(&self.actors, &self.config, buyer, seller);
            let mut selected = request.animal();
            let quoted = request.quoted_carrier(&self.config);
            let preferred = request.candidate(&self.config, quoted);
            if preferred.carrier < self.config.railway.company_count {
                let mut cursor = RegionCursor::new(&preferred);
                let mut record = cursor.next(&self.config);
                while record < self.config.railway.region_count {
                    claims::add_demand(
                        &self.resources,
                        (self.config.actors + record) as usize * RESOURCE_WORDS
                            + ResourceWords::PREFERRED,
                        (self.config.actors + record) as usize * RESOURCE_WORDS
                            + ResourceWords::PREFERRED_OVERFLOW,
                        amount,
                    );
                    record = cursor.next(&self.config);
                }
            }
            let origin = self
                .config
                .railway
                .station_access(seller, StationAccess::STATION);
            let mut start = 0u32;
            let mut end = 0u32;
            if (quoted < self.config.railway.company_count
                || request.animal_days > self.config.ring)
                && origin < self.config.railway.nodes
            {
                let carriers = self.config.railway.station_carriers(origin);
                start = carriers.start;
                end = carriers.end;
            }
            if booking == code_word::<BookingState>(BookingState::Retrying) {
                let previous = request.candidate(
                    &self.config,
                    self.bookings
                        .get(booking_word(buyer, BookingWords::CARRIER)),
                );
                if CapacityRequest::new(&*self, &previous, amount, seller, deposit).fits() {
                    selected.replace(&previous);
                    start = end;
                }
            }
            let tested_carrier = select(
                booking == code_word::<BookingState>(BookingState::Pending)
                    && amount.extract(HIGH_WORD) == 0
                    && request.animal_days <= self.config.ring
                    && preferred.carrier < self.config.railway.company_count,
                preferred.carrier,
                ROAD,
            );
            if tested_carrier < self.config.railway.company_count
                && CapacityRequest::new(&*self, &preferred, amount, seller, deposit).fits()
            {
                selected.replace(&preferred);
                start = end;
            }
            for entry in start..end {
                let company = self.config.railway.table_entry(entry);
                let path = request.candidate(&self.config, company);
                if company != tested_carrier
                    && path.carrier < self.config.railway.company_count
                    && path.preferred_to(&selected)
                    && CapacityRequest::new(&*self, &path, amount, seller, deposit).fits()
                {
                    selected.replace(&path);
                }
            }
            self.bookings.set(
                booking_word(buyer, BookingWords::STATE),
                code_word::<BookingState>(BookingState::Complete),
            );
            if selected.carrier < self.config.railway.company_count {
                self.bookings.set(
                    booking_word(buyer, BookingWords::STATE),
                    code_word::<BookingState>(BookingState::Ready),
                );
                self.bookings
                    .set(booking_word(buyer, BookingWords::CARRIER), selected.carrier);
                let cost = times(amount, selected.fee).record(&self.control);
                self.claim(seller, positive(cost, deposit));
                let mut cursor = RegionCursor::new(&selected);
                let mut record = cursor.next(&self.config);
                while record < self.config.railway.region_count {
                    self.claim(self.config.actors + record, amount);
                    record = cursor.next(&self.config);
                }
            }
        }
    }

    fn toll(&self, carrier: u32, access: &TrackAccess, quantity: Ticks) {
        let railway = &self.config.railway;
        let fee = railway.access_fare(access.owner, carrier, access.units);
        if fee > 0 {
            self.account(
                railway.company(access.owner, CompanyRecord::FIRM),
                times(quantity, fee).record(&self.control),
                AccountWords::REVENUE,
            );
        }
    }

    fn credit_tolls(&self, path: &FreightRoute, quantity: Ticks) {
        let railway = &self.config.railway;
        let mut cursor = RouteCursor::new(path);
        let mut access = TrackAccess::new();
        while cursor.has_next(railway) {
            if cursor.advance(railway) {
                if cursor.owner != access.owner {
                    self.toll(path.carrier, &access, quantity);
                    access.start_on(cursor.owner);
                }
                for entry in 0..cursor.length {
                    let record = cursor.record(railway, entry);
                    access.visit(railway.region(record, RegionRecord::REGION));
                }
            }
        }
        self.toll(path.carrier, &access, quantity);
    }

    fn commit(&mut self, booking: &ReadyBooking) {
        let buyer = booking.buyer;
        let seller = booking.seller;
        let path = &booking.path;
        let amount = booking.quantity;
        let allowed =
            self.accounts[buyer as usize * ACCOUNT_WORDS + AccountWords::DENIED].load() == 0;
        self.bookings.set(
            booking_word(buyer, BookingWords::STATE),
            code_word::<BookingState>(BookingState::Retrying),
        );
        if allowed {
            let good = self.parameters.good;
            let old_field = cartage::waiting_field(&self.config, good, booking.road_days);
            let actors = &self.actors;
            let economy = EconomyView::new(&self.state, &self.actors, &self.config);
            let trip = actors.distance(buyer, seller);
            let payment = cartage::FreightPayment::new(&economy, buyer, seller, trip);
            let allocation = payment.allocation(trip, &self.config, path);
            let pickup = payment.buyer_rate > 0;
            let mut ledger = economy.ledger;
            let terms = household_production::TradeFields::new(actors, &self.config, seller, good);
            let price = plus(
                ledger.value_at(terms.price, seller),
                ticks(allocation.buyer_rate, 0),
            )
            .record(&self.control);
            for input in 0u32..INPUT_SLOTS {
                if ledger.number_at(input_good_field(input), buyer) == good {
                    ledger.set_at(input_cost_field(input), buyer, price);
                }
            }
            if pricing::merchant(&ledger, buyer) {
                let field = pricing::cost_field(&self.config, actors.kind(buyer).output(), good);
                ledger.set_at(field, buyer, price);
            }
            let payable = ledger.value(Field::CartagePayable, buyer);
            let waived =
                times(amount, cartage::rate(&self.config, booking.road_days)).record(&self.control);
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
            let waiting = ledger.value(Field::RoadFreight, buyer);
            ledger.set(Field::RoadFreight, buyer, minus(waiting, amount));
            let new_field = self.config.delivery_column(
                good - 1,
                (self.parameters.day + path.days) % self.config.ring,
            );
            let old = ledger.value_at(old_field, buyer);
            let new = plus(ledger.value_at(new_field, buyer), amount).record(&self.control);
            ledger.set_at(old_field, buyer, minus(old, amount));
            ledger.set_at(new_field, buyer, new);
            let cost = times(amount, path.fee).record(&self.control);
            let due = positive(cost, booking.deposit);
            let refund = positive(booking.deposit, cost);
            if pickup {
                ledger.increase(&self.control, Field::Cash, buyer, refund);
            }
            self.consume_resource(seller, due);
            self.account(seller, due, AccountWords::COST);
            if !pickup {
                self.account(seller, refund, AccountWords::REFUND);
            }
            let mut cursor = RegionCursor::new(path);
            let mut record = cursor.next(&self.config);
            let mut units = 0u32;
            while record < self.config.railway.region_count {
                self.consume_resource(self.config.actors + record, amount);
                let owner = self.config.railway.region(record, RegionRecord::COMPANY);
                let firm = self.config.railway.company(owner, CompanyRecord::FIRM);
                self.account(firm, amount, AccountWords::SOLD);
                units += 1;
                record = cursor.next(&self.config);
            }
            let total = times(amount, units).record(&self.control);
            let carrier = self
                .config
                .railway
                .company(path.carrier, CompanyRecord::FIRM);
            let rate = self
                .config
                .railway
                .company(path.carrier, CompanyRecord::FREIGHT_RATE);
            if pickup {
                record_use(
                    &mut Ledger::new(&self.state, &self.config),
                    &self.control,
                    buyer,
                    total,
                );
            } else {
                self.account(seller, total, AccountWords::USED);
            }
            self.account(
                carrier,
                times(total, rate).record(&self.control),
                AccountWords::REVENUE,
            );
            self.credit_tolls(path, amount);
            self.bookings.set(
                booking_word(buyer, BookingWords::STATE),
                code_word::<BookingState>(BookingState::Complete),
            );
        } else {
            match comptime!(self.execution.wave()) {
                Wave::Initial => {
                    let next = self.progress[comptime!(Wave::Retry.progress())].fetch_add(1);
                    let word = self.queue_word(Wave::Retry, next);
                    self.queue.set(word, booking.priority);
                }
                _ => self.bookings.set(
                    booking_word(buyer, BookingWords::STATE),
                    code_word::<BookingState>(BookingState::Complete),
                ),
            }
        }
    }

    pub(super) fn initialize_booking(&mut self, invocation: u32) {
        if invocation < self.parameters.active(&self.control) {
            let buyer = self.booking_buyer(invocation);
            let status = KernelEventStatus::load(
                &self.scratch,
                scratch_slot(ScratchRegion::Statuses, self.parameters.count, buyer)
                    - self.parameters.offset,
            );
            let shipment = status.contains(comptime!(EventStatus::Accepted))
                && !self.actors.kind(buyer).is_household();
            self.bookings.set(
                booking_word(buyer, BookingWords::STATE),
                select(
                    shipment,
                    code_word::<BookingState>(BookingState::Pending),
                    code_word::<BookingState>(BookingState::Complete),
                ),
            );
            if shipment {
                let slot = self.progress[comptime!(Wave::Initial.progress())].fetch_add(1);
                let word = self.queue_word(Wave::Initial, slot);
                self.queue.set(word, invocation);
            }
        }
    }

    pub(super) fn settle_account(&mut self, id: u32) {
        let mut ledger = Ledger::new(&self.state, &self.config);
        let actors = self.config.actors;
        if id < actors {
            let offset = id as usize * ACCOUNT_WORDS;
            let cost = AtomicBalance::at(&self.accounts, offset + AccountWords::COST).load();
            let revenue = AtomicBalance::at(&self.accounts, offset + AccountWords::REVENUE).load();
            let used = AtomicBalance::at(&self.accounts, offset + AccountWords::USED).load();
            let sold = AtomicBalance::at(&self.accounts, offset + AccountWords::SOLD).load();
            let cash = ledger.value(Field::Cash, id);
            let refund = AtomicBalance::at(&self.accounts, offset + AccountWords::REFUND).load();
            let cash = plus(
                minus(cash, cost),
                plus(revenue, refund).record(&self.control),
            )
            .record(&self.control);
            ledger.set(Field::Cash, id, cash);
            let freight =
                plus(ledger.value(Field::OutboundFreight, id), cost).record(&self.control);
            ledger.set(Field::OutboundFreight, id, minus(freight, refund));
            ledger.increase(&self.control, Field::RailRevenue, id, revenue);
            record_use(&mut ledger, &self.control, id, used);
            let stock = ledger.value(Field::Railway, id);
            ledger.set(Field::Railway, id, minus(stock, sold));
            ledger.increase(&self.control, Field::Sales, id, sold);
        }
    }
}
