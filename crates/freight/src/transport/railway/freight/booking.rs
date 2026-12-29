use super::{
    super::routing::{RouteEvent, RouteWalk},
    accounts::{purse, track},
    capacity::room,
    *,
};
use crate::transport::Consignment;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::{
    gift::Give,
    list::{List, Listed},
    parameters, system, table,
    table::{At, ColumnMarker, Reading, Unique},
};
use bad_econ_domain::measures::GRAMS_PER_KILOGRAM;
use bad_econ_world::posting::{RailPayment, release_delivery};
use bad_econ_world::{
    business::lower_input_cost,
    host::Control,
    stock::each_good,
    tables::{ActorView, Firms, RingSlot},
};

const STIR: u32 = 0x9E37_79B1;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BookingState { Waiting = 0, Ready = 1, Road = 2, Retrying = 3, Carried = 4 }
}

#[table]
pub struct Booking {
    buyer: Ref<Actor>,
    seller: Ref<Actor>,
    good: u32,
    bought: u32,
    quantity: Ticks,
    place: u32,
    state: Code<BookingState>,
    stop: u32,
    refused: u32,
    carried: Ticks,
}

pub(super) struct Consigned;

impl List for Consigned {
    type Row = Consignment;
}

#[parameters]
pub(super) struct Lot {
    pub first: u32,
    pub seller_bits: u32,
    pub rotation: u32,
}

#[cube]
impl Lot {
    fn place_in_line(&self, seller: u32, order: u32, day: u32) -> u32 {
        let bits = self.seller_bits;
        let mask = (1u32 << bits) - 1;
        let seed = mix(self.rotation ^ mix(day));
        let stirred = (((seller ^ seed) & mask) * comptime!(STIR)) & mask;
        let shuffled = ((stirred ^ (stirred >> (bits / 2 + 1))) * comptime!(STIR)) & mask;
        let spare = comptime!(PLACE_BITS) - bits;
        shuffled << spare | mix(seed ^ mix(order)) >> (32 - spare)
    }
}

#[system(over = Booking)]
pub(super) fn open_bookings(
    mut booking: BookingRow,
    consigned: Listed<Consigned>,
    lot: Lot,
    clock: Clock,
) {
    let order = booking.id().row();
    let consignment = consigned.at(lot.first + order);
    booking.set_buyer(Ref::<Actor>::new(consignment.buyer));
    booking.set_seller(Ref::<Actor>::new(consignment.seller));
    booking.set_good(consignment.good);
    booking.set_bought(consignment.bought);
    booking.set_quantity(consignment.amount);
    booking.set_place(lot.place_in_line(consignment.seller, order, clock.day()));
}

#[derive(CubeType)]
pub(super) struct Shipment {
    pub buyer: u32,
    pub seller: u32,
    pub good: u32,
    pub quantity: Ticks,
    pub load: Ticks,
    pub path: FreightRoute,
    road_days: u32,
    reserved: Ticks,
}

#[derive(CubeType)]
struct Charges {
    due: Ticks,
    refund: Ticks,
    used: Ticks,
    fare_reserved: bool,
}

#[cube]
fn reserved_fare(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    buyer: &ActorView,
    seller: u32,
    good: u32,
    quantity: Ticks,
    control: &mut [u32],
) -> Ticks {
    let buyer_at = profiles.at(Ref::beside(buyer.id())).location();
    let trip = buyer_at.distance(&profiles.at(Ref::new(seller)).location());
    let fare = cartage::trip_prepaid(config, good, trip);
    minimum(
        buyer.delivery_escrow(),
        times(quantity, fare).record(control),
    )
}

#[cube]
impl Shipment {
    pub(super) fn of(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        rail: &Rail,
        buyer: &ActorView,
        booking: &BookingView,
        quantity: Ticks,
        control: &mut [u32],
    ) -> Shipment {
        let seller = booking.seller().row();
        let good = booking.good();
        let request = FreightRequest::new(
            profiles,
            config,
            &rail.timetable,
            buyer.id().row(),
            seller,
            good,
        );
        Shipment {
            buyer: buyer.id().row(),
            seller,
            good,
            quantity,
            load: cartage::rail_load(config, good, quantity, control),
            path: rail.candidate(config, &request, booking.stop()),
            road_days: request.animal_days,
            reserved: reserved_fare(config, profiles, buyer, seller, good, quantity, control),
        }
    }

    pub(super) fn offered(&self) -> Ticks {
        minimum(self.load, ticks(u32::MAX, 0))
    }

    fn quantity_within(&self, config: &EconomyConfig, load: Ticks) -> Ticks {
        let fitting = ratio(
            load,
            comptime!(GRAMS_PER_KILOGRAM),
            cartage::wagon_grams(config, self.good),
        );
        select(
            lt(load, self.load),
            minimum(fitting.value, self.quantity),
            self.quantity,
        )
    }

    pub(super) fn due(&self, control: &mut [u32]) -> Ticks {
        positive(self.cost(control), self.reserved)
    }

    fn cost(&self, control: &mut [u32]) -> Ticks {
        times(self.load, self.path.fee).record(control)
    }

    fn charges(
        &self,
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        map: &RailMap,
        control: &mut [u32],
    ) -> Charges {
        let buyer_at = profiles.at(Ref::new(self.buyer)).location();
        let distance = buyer_at.distance(&profiles.at(Ref::new(self.seller)).location());
        let cost = self.cost(control);
        Charges {
            due: positive(cost, self.reserved),
            refund: positive(self.reserved, cost),
            used: times(self.load, self.path.units(map)).record(control),
            fare_reserved: cartage::trip_rate(config, self.good, distance) > 0,
        }
    }

    fn deliver(
        &self,
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        map: &RailMap,
        buyer: &mut ActorRow,
        day: u32,
        control: &mut [u32],
    ) -> Ticks {
        let charges = self.charges(config, profiles, map, control);
        self.release_fare(config, buyer, control);
        self.schedule(config, buyer, day);
        let refund = select(charges.fare_reserved, charges.refund, zero());
        let payment = RailPayment {
            amount: minus(self.reserved, refund),
        };
        payment.pay(buyer);
        if charges.fare_reserved {
            record_use(buyer, charges.used);
        }
        charges.refund
    }

    fn release_fare(&self, config: &EconomyConfig, buyer: &mut ActorRow, control: &mut [u32]) {
        let payable = buyer.cartage_payable();
        let waived = times(
            self.quantity,
            cartage::deposit(config, self.good, self.road_days),
        )
        .record(control);
        buyer.set_cartage_payable(minus(payable, minus(waived, self.reserved)));
        release_delivery(buyer, self.reserved);
    }

    fn schedule(&self, config: &EconomyConfig, buyer: &mut ActorRow, day: u32) {
        let good = each_good(self.good);
        let by_road = At::<RingSlot>::new(self.road_days);
        let waiting = buyer.road_freight();
        buyer.set_road_freight(minus(waiting, self.quantity));
        let old = buyer.awaiting_cartage(good, by_road);
        buyer.set_awaiting_cartage(good, by_road, minus(old, self.quantity));
        buyer.add_shipments(
            good,
            At::<RingSlot>::new((day + self.path.days) % config.ring),
            self.quantity,
        );
    }
}

#[cube]
fn give_along<C: ColumnMarker<Table = Limit, Value = Ticks>>(
    gift: &mut Give<C>,
    config: &EconomyConfig,
    map: &RailMap,
    path: &FreightRoute,
    load: Ticks,
) {
    let mut walk = RouteWalk::new(path);
    let mut region = walk.next_region(map);
    while region < map.regions.count() {
        gift.give(track(config, region), load);
        region = walk.next_region(map);
    }
}

#[derive(CubeType)]
struct CarrierSearch<'a> {
    config: &'a EconomyConfig,
    rail: &'a Rail,
    limits: &'a Limits,
    shipment: &'a Shipment,
    selected: FreightRoute,
    room: Ticks,
}

#[cube]
impl<'a> CarrierSearch<'a> {
    fn new(
        config: &'a EconomyConfig,
        rail: &'a Rail,
        limits: &'a Limits,
        shipment: &'a Shipment,
        road: FreightRoute,
    ) -> CarrierSearch<'a> {
        CarrierSearch::<'a> {
            config,
            rail,
            limits,
            shipment,
            selected: road,
            room: zero(),
        }
    }

    fn room(&self, control: &mut [u32], path: &FreightRoute) -> Ticks {
        let mut found = zero();
        if path.railed() {
            let cash = self.limits.at(purse(self.shipment.seller)).available();
            let cost = times(self.shipment.load, path.fee).record(control);
            if !lt(cash, positive(cost, self.shipment.reserved)) {
                let offered = self.shipment.offered();
                found = room(
                    self.config,
                    &self.rail.map,
                    self.limits,
                    path,
                    offered,
                    self.room,
                );
            }
        }
        found
    }

    fn consider(&mut self, control: &mut [u32], path: &FreightRoute) {
        let preferred = path.preferred_to(&self.selected);
        if preferred || lt(self.room, self.shipment.offered()) {
            let room = self.room(control, path);
            let alike = equal(room, self.room) && !equal(room, zero());
            if lt(self.room, room) || alike && preferred {
                self.selected.replace(path);
                self.room = room;
            }
        }
    }

    fn settled(&self) -> bool {
        self.selected.railed() && equal(self.room, self.shipment.offered())
    }

    fn scan(&mut self, control: &mut [u32], served: &StopsAt, request: &FreightRequest) {
        if self.rail.timetable.terms.stations > 0 {
            let terminal = self.rail.timetable.terminal(self.shipment.seller);
            let origin = terminal.station().row();
            for at in 0..served.count(origin) {
                let stop = served.nth(origin, at).row();
                let path = self.rail.candidate(self.config, request, stop);
                self.consider(control, &path);
            }
        }
    }
}

#[system(over = Booking)]
pub(super) fn choose_carriers(
    mut booking: BookingRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    rail: Rail,
    served: StopsAt,
    mut control: Control,
    limits: Limits,
    mut wanted: Give<limit::wanted>,
    mut preferred: Give<limit::preferred>,
) {
    let state = booking.state();
    if state.is(BookingState::Waiting) || state.is(BookingState::Retrying) {
        let control = &mut control.words;
        let shipment = Shipment::of(
            &config,
            &profiles,
            &rail,
            &actors.at(booking.buyer()),
            &booking.view(),
            booking.quantity(),
            control,
        );
        let request = FreightRequest::new(
            &profiles,
            &config,
            &rail.timetable,
            shipment.buyer,
            shipment.seller,
            shipment.good,
        );
        let quoted = request.quoted_stop(&rail.timetable);
        let favourite = rail.candidate(&config, &request, quoted);
        let mut search = CarrierSearch::new(&config, &rail, &limits, &shipment, request.animal());
        let unquoted = request.animal_days > config.ring;
        if state.is(BookingState::Retrying) {
            search.consider(control, &shipment.path);
        } else if !unquoted {
            search.consider(control, &favourite);
        }
        if !search.settled() && (quoted != ROAD || unquoted) {
            search.scan(control, &served, &request);
        }
        if favourite.railed() && state.is(BookingState::Waiting) {
            give_along::<limit::preferred>(
                &mut preferred,
                &config,
                &rail.map,
                &favourite,
                shipment.load,
            );
        }
        booking.set_refused(0);
        booking.set_state(Code::<BookingState>::of(BookingState::Road));
        if search.selected.railed() {
            booking.set_state(Code::<BookingState>::of(BookingState::Ready));
            booking.set_stop(search.selected.stop);
            let cost = times(shipment.load, search.selected.fee).record(control);
            wanted.give(purse(shipment.seller), positive(cost, shipment.reserved));
            give_along::<limit::wanted>(
                &mut wanted,
                &config,
                &rail.map,
                &search.selected,
                shipment.offered(),
            );
        }
    }
}

#[system(over = Booking)]
pub(super) fn commit_bookings(
    mut booking: BookingRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    rail: Rail,
    mut control: Control,
    mut taken: Give<limit::taken>,
) {
    if booking.state().is(BookingState::Ready) {
        let control = &mut control.words;
        let buyer = actors.at(booking.buyer());
        let view = booking.view();
        let asked = Shipment::of(
            &config,
            &profiles,
            &rail,
            &buyer,
            &view,
            booking.quantity(),
            control,
        );
        let space = positive(asked.offered(), ticks(booking.refused(), 0));
        let shipment = Shipment::of(
            &config,
            &profiles,
            &rail,
            &buyer,
            &view,
            asked.quantity_within(&config, space),
            control,
        );
        let due = shipment.due(control);
        let boards = !equal(shipment.quantity, zero()) && !lt(asked.due(control), due);
        booking.set_state(Code::<BookingState>::select(
            boards,
            Code::<BookingState>::of(BookingState::Carried),
            Code::<BookingState>::of(BookingState::Retrying),
        ));
        if boards {
            booking.set_carried(shipment.quantity);
            taken.give(purse(shipment.seller), due);
            give_along::<limit::taken>(
                &mut taken,
                &config,
                &rail.map,
                &shipment.path,
                shipment.load,
            );
        }
    }
}

#[cube]
fn account_of(map: &RailMap, carrier: u32) -> Ref<Account> {
    Ref::<Account>::new(map.carriers.at(Ref::<Carrier>::new(carrier)).firm().row())
}

#[system(over = Booking)]
pub(super) fn bill_bookings(
    booking: BookingRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    rail: Rail,
    mut control: Control,
    mut cost: Give<account::cost>,
    mut refund: Give<account::refund>,
    mut used: Give<account::used>,
    mut sold: Give<account::sold>,
    mut revenue: Give<account::revenue>,
) {
    if booking.state().is(BookingState::Carried) {
        let control = &mut control.words;
        let map = &rail.map;
        let shipment = Shipment::of(
            &config,
            &profiles,
            &rail,
            &actors.at(booking.buyer()),
            &booking.view(),
            booking.carried(),
            control,
        );
        let charges = shipment.charges(&config, &profiles, map, control);
        let shipper = Ref::<Account>::new(shipment.seller);
        cost.give(shipper, charges.due);
        if !charges.fare_reserved {
            refund.give(shipper, charges.refund);
            used.give(shipper, charges.used);
        }
        let carrier = map.carrier(shipment.path.stop);
        let mut units = 0u32;
        let mut walk = RouteWalk::new(&shipment.path);
        let mut event = walk.step(map);
        while event != RouteEvent::DONE {
            if event == RouteEvent::REGION {
                let owner = map.owner(walk.record);
                sold.give(account_of(map, owner), shipment.load);
                units += 1;
            }
            if event == RouteEvent::TOLL {
                let fee = walk.closed.fare(map, carrier);
                if fee > 0 {
                    revenue.give(
                        account_of(map, walk.closed.owner),
                        times(shipment.load, fee).record(control),
                    );
                }
            }
            event = walk.step(map);
        }
        let rate = map.freight_rate(carrier);
        revenue.give(
            account_of(map, carrier),
            times(times(shipment.load, units).value, rate).record(control),
        );
    }
}

#[cube]
fn same_buyer(bookings: &Bookings, order: u32, other: u32) -> bool {
    bookings.at(Ref::<Booking>::new(order)).buyer().row()
        == bookings.at(Ref::<Booking>::new(other)).buyer().row()
}

#[cube]
fn leads_buyer(bookings: &Bookings, order: u32) -> bool {
    order == 0 || !same_buyer(bookings, max(order, 1) - 1, order)
}

#[system(over = Booking)]
pub(super) fn deliver_bookings(
    first: RowId,
    bookings: Bookings,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    rail: Rail,
    mut control: Control,
    clock: Clock,
) {
    let mut order = first.row;
    let mut delivering = leads_buyer(&bookings, order);
    if delivering {
        let buyer = Unique::<Actor>::assume(bookings.at(Ref::<Booking>::new(order)).buyer());
        let mut client = actors.claim(buyer);
        let mut retail = firms.beside(&client);
        let control = &mut control.words;
        let mut saved = zero();
        while delivering {
            let booking = bookings.at(Ref::<Booking>::new(order));
            let good = booking.good();
            if booking.state().is(BookingState::Carried) {
                let shipment = Shipment::of(
                    &config,
                    &profiles,
                    &rail,
                    &client.view(),
                    &booking,
                    booking.carried(),
                    control,
                );
                let refund = shipment.deliver(
                    &config,
                    &profiles,
                    &rail.map,
                    &mut client,
                    clock.day(),
                    control,
                );
                saved = plus(saved, refund).value;
            }
            let next = order + 1;
            delivering = next < bookings.count();
            if delivering {
                delivering = same_buyer(&bookings, next, order);
            }
            let mut same_good = false;
            if delivering {
                same_good = bookings.at(Ref::<Booking>::new(next)).good() == good;
            }
            if !same_good {
                lower_input_cost(
                    &mut client,
                    &mut retail,
                    &profiles,
                    good,
                    divide(saved, max(booking.bought(), 1)),
                );
                saved = zero();
            }
            order = next;
        }
    }
}
