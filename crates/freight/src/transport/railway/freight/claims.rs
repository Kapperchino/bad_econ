use super::{
    super::routing::RouteWalk,
    accounts::{contested, purse, track},
    booking::{Shipment, booking},
    *,
};
use bad_econ_compute::parallel::group::key_bits;
use bad_econ_core::{
    gift::Raise,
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
    visits: u32,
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
struct Queue {
    booking: Ref<Booking>,
    place: u32,
}

#[cube]
impl Queue {
    fn of(booking: &BookingRow) -> Queue {
        Queue {
            booking: booking.id(),
            place: booking.place(),
        }
    }

    fn join(&self, claims: &mut ListMany<Claims>, limit: Ref<Limit>, amount: Ticks, visits: u32) {
        let amount = times(amount, visits).value;
        if !equal(amount, zero()) {
            claims.list(Claim {
                limit,
                booking: self.booking,
                place: self.place,
                visits,
                amount,
            });
        }
    }
}

#[system(over = Booking)]
pub(super) fn file_claims(
    booking: BookingRow,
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
            &booking.view(),
            booking.quantity(),
            &mut control.words,
        );
        let queue = Queue::of(&booking);
        let purse = purse(shipment.seller);
        if contested(&limits, purse) {
            queue.join(&mut claims, purse, shipment.due(&mut control.words), 1);
        }
        let mut walk = RouteWalk::new(&shipment.path);
        let mut region = walk.next_region(map);
        let mut place = 0u32;
        while region < map.regions.count() {
            let track = track(&config, region);
            if contested(&limits, track) && shipment.path.visits_before(map, region, place) == 0 {
                let visits = shipment.path.visits(map, region);
                queue.join(&mut claims, track, shipment.offered(), visits);
            }
            place += 1;
            region = walk.next_region(map);
        }
    }
}

pub(super) fn serve(yard: &CoreWorld, claims: &StreamStore) -> StreamStore {
    Allocation {
        target: FieldSpan::of::<claim::limit>(),
        quantity: FieldSpan::of::<claim::amount>(),
        capacity: limit::available::ID,
        mode: FillMode::Partial,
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
    config: EconomyConfig,
    mut refused: Raise<booking::refused>,
) {
    let claim = served.at(position.row);
    let short = minus(claim.request.amount, claim.granted);
    if !equal(short, zero()) {
        let load = CheckedTicks::ceiling_ratio(short, 1, claim.request.visits).value;
        let unpaid = claim.request.limit.row() < config.actors;
        refused.raise(
            claim.request.booking,
            select(unpaid, max_word(), load.extract(LOW_WORD)),
        );
    }
}
