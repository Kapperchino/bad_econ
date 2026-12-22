use super::{
    super::routing::RouteWalk,
    accounts::{contested, purse, track},
    booking::{Shipment, booking},
    *,
};
use bad_econ_compute::parallel::group::key_bits;
use bad_econ_core::{
    gift::Give,
    list::{List, ListMany, Listed},
    operator::{Allocation, FillMode, Precedence},
    record,
    stream::{FieldSpan, Granted, StreamStore},
    system,
    table::{ColumnMarker, TableName},
};
use bad_econ_world::host::Control;

#[record]
pub struct Claim {
    limit: Ref<Limit>,
    booking: Ref<Booking>,
    place: u32,
    amount: Ticks,
}

pub(super) struct Claims;
pub(super) struct Served;

impl List for Claims {
    type Row = Claim;
}

impl List for Served {
    type Row = Granted<Claim>;
}

#[derive(CubeType)]
struct Queue<'a> {
    limits: &'a Limits,
    booking: Ref<Booking>,
    place: u32,
}

#[cube]
impl<'a> Queue<'a> {
    fn of(limits: &'a Limits, booking: &BookingRow) -> Queue<'a> {
        Queue::<'a> {
            limits,
            booking: booking.id(),
            place: booking.place(),
        }
    }

    fn join(&self, claims: &mut ListMany<Claims>, limit: Ref<Limit>, amount: Ticks) {
        if contested(self.limits, limit) && !equal(amount, zero()) {
            claims.list(Claim {
                limit,
                booking: self.booking,
                place: self.place,
                amount,
            });
        }
    }
}

#[system(over = Booking)]
pub(super) fn file_claims(
    booking: BookingRow,
    bookings: Bookings,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    rail: Rail,
    mut control: Control,
    limits: Limits,
    mut claims: ListMany<Claims>,
) {
    if booking.state().is(BookingState::Ready) {
        let map = &rail.map;
        let shipment = Shipment::of(
            &config,
            &profiles,
            &rail,
            &actors.at(booking.buyer()),
            &bookings.at(booking.id()),
            &mut control.words,
        );
        let queue = Queue::of(&limits, &booking);
        queue.join(
            &mut claims,
            purse(shipment.seller),
            shipment.due(&mut control.words),
        );
        let mut walk = RouteWalk::new(&shipment.path);
        let mut region = walk.next_region(map);
        while region < map.regions.count() {
            queue.join(&mut claims, track(&config, region), shipment.load);
            region = walk.next_region(map);
        }
    }
}

pub(super) fn serve(yard: &CoreWorld, claims: &StreamStore) -> StreamStore {
    Allocation {
        target: FieldSpan::of::<claim::limit>(),
        quantity: FieldSpan::of::<claim::amount>(),
        capacity: limit::available::ID,
        mode: FillMode::Whole,
    }
    .in_turn::<Claim>(
        &yard.device,
        yard.table(Limit::NAME),
        claims,
        &[
            Precedence {
                field: FieldSpan::of::<claim::place>(),
                bits: PLACE_BITS,
            },
            Precedence {
                field: FieldSpan::of::<claim::booking>(),
                bits: key_bits(yard.rows::<Booking>()),
            },
        ],
    )
}

#[system(over = Listed<Served>)]
pub(super) fn turn_away(
    position: RowId,
    served: Listed<Served>,
    mut denied: Give<booking::denied>,
) {
    let claim = served.at(position.row);
    if equal(claim.granted, zero()) {
        denied.give(claim.request.booking, true);
    }
}
