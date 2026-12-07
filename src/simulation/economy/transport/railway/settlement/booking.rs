use super::super::layout::StationAccess;
use super::owners::units;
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
    fn proposal_word(&self, buyer: u32, #[comptime] word: usize) -> u32 {
        self.proposals
            .get(buyer * ProposalLayout::WORDS as u32 + word as u32)
    }

    pub(super) fn quantity(&self, buyer: u32) -> Ticks {
        ticks(
            self.proposal_word(buyer, ProposalLayout::QUANTITY_LOW),
            self.proposal_word(buyer, ProposalLayout::QUANTITY_HIGH),
        )
    }

    pub(super) fn seller(&self, buyer: u32) -> u32 {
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
            times(quantity, max(payment.buyer_rate, payment.seller_rate)).record(&mut self.control),
        )
    }

    pub(super) fn booking_state(&self, buyer: u32) -> u32 {
        self.bookings.get(booking_word(buyer, BookingWords::STATE))
    }

    pub(super) fn active_bookings(&self) -> u32 {
        self.progress[comptime!(self.execution.wave().progress())]
    }

    pub(super) fn queue_word(&self, #[comptime] wave: Wave, slot: u32) -> u32 {
        let offset = match comptime!(wave) {
            Wave::Initial => 0u32,
            Wave::Retry => self.config.actors,
        };
        offset + slot
    }

    pub(super) fn booking_priority(&self, slot: u32) -> u32 {
        self.queue
            .get(self.queue_word(comptime!(self.execution.wave()), slot))
    }

    pub(super) fn booking_buyer(&self, priority: u32) -> u32 {
        let sorted = SortedOrders::new(self.parameters.sort_source, self.parameters.count);
        self.scratch.get(sorted.buyer(priority)) + self.parameters.offset
    }

    pub(super) fn process_booking(&mut self, invocation: u32) -> u32 {
        let mut queued = max_word();
        if invocation < self.active_bookings() {
            let priority = self.booking_priority(invocation);
            let buyer = self.booking_buyer(priority);
            let state = self.booking_state(buyer);
            self.clear_records(buyer);
            match comptime!(self.stage) {
                KernelStage::Propose => self.propose(buyer, state),
                _ => {
                    self.settle_ready(buyer, priority, state);
                    queued = select(
                        self.booking_state(buyer)
                            == code_word::<BookingState>(BookingState::Retrying),
                        priority,
                        u32::MAX,
                    );
                }
            }
        }
        queued
    }

    fn settle_ready(&mut self, buyer: u32, priority: u32, state: u32) {
        if state == code_word::<BookingState>(BookingState::Ready) {
            let booking = self.ready_booking(buyer, priority);
            self.commit(&booking);
        }
    }

    pub(super) fn ready_booking(&mut self, buyer: u32, priority: u32) -> ReadyBooking {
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
            self.accounts[buyer as usize * ACCOUNT_WORDS + AccountWords::DENIED] = 0;
            let seller = self.seller(buyer);
            let amount = self.quantity(buyer);
            let deposit = self.deposit(buyer, seller, amount);
            let request = FreightRequest::new(&self.actors, &self.config, buyer, seller);
            let mut selected = request.animal();
            let quoted = request.quoted_carrier(&self.config);
            let preferred = request.candidate(&self.config, quoted);
            self.bookings.set(
                booking_word(buyer, BookingWords::PREFERRED),
                select(
                    preferred.carrier < self.config.railway.company_count,
                    preferred.carrier,
                    u32::MAX,
                ),
            );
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
                if CapacityRequest::new(
                    &self.config,
                    &self.resources,
                    &previous,
                    amount,
                    seller,
                    deposit,
                )
                .fits(&mut self.control)
                {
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
                && CapacityRequest::new(
                    &self.config,
                    &self.resources,
                    &preferred,
                    amount,
                    seller,
                    deposit,
                )
                .fits(&mut self.control)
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
                    && CapacityRequest::new(
                        &self.config,
                        &self.resources,
                        &path,
                        amount,
                        seller,
                        deposit,
                    )
                    .fits(&mut self.control)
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
                let cost = times(amount, selected.fee).record(&mut self.control);
                self.set_record(buyer, BookingWords::CLAIM, positive(cost, deposit));
            }
        }
    }

    pub(super) fn record_amount(&self, buyer: u32, #[comptime] word: usize) -> Ticks {
        ticks(
            self.bookings.get(booking_word(buyer, word)),
            self.bookings.get(booking_word(buyer, word + 1)),
        )
    }

    pub(super) fn record_word(&self, buyer: u32, #[comptime] word: usize) -> u32 {
        self.bookings.get(booking_word(buyer, word))
    }

    fn set_record(&mut self, buyer: u32, #[comptime] word: usize, amount: Ticks) {
        self.bookings
            .set(booking_word(buyer, word), amount.extract(LOW_WORD));
        self.bookings
            .set(booking_word(buyer, word + 1), amount.extract(HIGH_WORD));
    }

    fn clear_records(&mut self, buyer: u32) {
        match comptime!(self.stage) {
            KernelStage::Propose => {
                self.bookings
                    .set(booking_word(buyer, BookingWords::PREFERRED), u32::MAX);
                self.set_record(buyer, BookingWords::CLAIM, zero());
            }
            _ => {
                self.bookings
                    .set(booking_word(buyer, BookingWords::COMMITTED), 0u32);
                self.set_record(buyer, BookingWords::DUE, zero());
                self.set_record(buyer, BookingWords::REFUND, zero());
                self.set_record(buyer, BookingWords::USED, zero());
            }
        }
    }

    fn commit(&mut self, booking: &ReadyBooking) {
        let buyer = booking.buyer;
        let seller = booking.seller;
        let path = &booking.path;
        let amount = booking.quantity;
        let allowed = self.accounts[buyer as usize * ACCOUNT_WORDS + AccountWords::DENIED] == 0;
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
            .record(&mut self.control);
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
            let waived = times(amount, cartage::rate(&self.config, booking.road_days))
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
            let waiting = ledger.value(Field::RoadFreight, buyer);
            ledger.set(Field::RoadFreight, buyer, minus(waiting, amount));
            let new_field = self.config.delivery_column(
                good - 1,
                (self.parameters.day + path.days) % self.config.ring,
            );
            let old = ledger.value_at(old_field, buyer);
            let new = plus(ledger.value_at(new_field, buyer), amount).record(&mut self.control);
            ledger.set_at(old_field, buyer, minus(old, amount));
            ledger.set_at(new_field, buyer, new);
            let cost = times(amount, path.fee).record(&mut self.control);
            let due = positive(cost, booking.deposit);
            let refund = positive(booking.deposit, cost);
            if pickup {
                ledger.increase(&mut self.control, Field::Cash, buyer, refund);
            }
            let total = times(amount, units(&self.config, path)).record(&mut self.control);
            if pickup {
                record_use(
                    &mut Ledger::new(&self.state, &self.config),
                    &mut self.control,
                    buyer,
                    total,
                );
            }
            self.bookings
                .set(booking_word(buyer, BookingWords::COMMITTED), 1u32);
            self.set_record(buyer, BookingWords::DUE, due);
            self.set_record(buyer, BookingWords::REFUND, select(pickup, zero(), refund));
            self.set_record(buyer, BookingWords::USED, select(pickup, zero(), total));
            self.bookings.set(
                booking_word(buyer, BookingWords::STATE),
                code_word::<BookingState>(BookingState::Complete),
            );
        } else {
            if comptime!(self.execution.wave() == Wave::Retry) {
                self.bookings.set(
                    booking_word(buyer, BookingWords::STATE),
                    code_word::<BookingState>(BookingState::Complete),
                );
            }
        }
    }

    pub(super) fn initialize_booking(&mut self, invocation: u32) -> u32 {
        let mut queued = max_word();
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
            queued = select(shipment, invocation, u32::MAX);
        }
        queued
    }

    pub(super) fn settle_account(&mut self, id: u32) {
        let mut ledger = Ledger::new(&self.state, &self.config);
        let actors = self.config.actors;
        if id < actors {
            let offset = id as usize * ACCOUNT_WORDS;
            let cost = load_tick_pair(&self.accounts, offset, comptime!(AccountWords::COST));
            let revenue = load_tick_pair(&self.accounts, offset, comptime!(AccountWords::REVENUE));
            let used = load_tick_pair(&self.accounts, offset, comptime!(AccountWords::USED));
            let sold = load_tick_pair(&self.accounts, offset, comptime!(AccountWords::SOLD));
            let cash = ledger.value(Field::Cash, id);
            let refund = load_tick_pair(&self.accounts, offset, comptime!(AccountWords::REFUND));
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
