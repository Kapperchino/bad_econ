use super::*;
use crate::transport::TradeBooking;
use bad_econ_core::{
    stream::{Granted, Record},
    table::{Extents, Ref, Table},
    world::TableStore,
};
use bad_econ_domain::codes::word_codes;

pub mod accounts;
pub mod booking;
pub mod capacity;
pub mod claims;

use accounts::{
    Account, Limit, Limits, account, limit, open_limits, release_limits, settle_accounts,
};
use booking::{
    Booking, BookingRow, BookingState, Bookings, Consigned, Lot, bill_bookings, choose_carriers,
    commit_bookings, deliver_bookings, open_bookings,
};
use claims::{Claim, Claims, Served, file_claims, serve, turn_away};

const PLACE_BITS: u32 = 31;

enum Track {
    Clear,
    Crowded,
}

pub fn consign(world: &World, trade: &TradeBooking<'_>) -> Result<()> {
    let orders = trade.consignments.capacity;
    let actors = world.metadata.actors.len();
    (0..orders)
        .step_by(actors)
        .map(|first| first..(first + actors).min(orders))
        .try_for_each(|lot| {
            let bookings = scratch::<Booking>(&world.device, lot.len());
            let host = world.hosted()?.adopting([bookings]);
            host.play()
                .tune(Lot {
                    first: lot.start as u32,
                    seller_bits: u32::BITS - (actors as u32).leading_zeros(),
                    rotation: trade.rotation,
                })
                .hand_over::<Consigned>(trade.consignments.clone())
                .run(open_bookings);
            ship(host)
        })
}

fn scratch<T: Table>(device: &Device, rows: usize) -> TableStore {
    TableStore::vacant::<T>(device).sized(device, rows)
}

fn row_words<T: Table>() -> u64 {
    T::schema().layout(&Extents::default()).row_words() as u64
}

pub fn memory_words(actors: u64, regions: u64) -> u64 {
    2 * (actors + regions) * row_words::<Limit>()
        + actors
            * (2 * row_words::<Account>()
                + row_words::<Booking>()
                + 2 * Granted::<Claim>::WORDS as u64)
}

pub fn ship(host: EconomyHost<'_>) -> Result<()> {
    let actors = host.config().actors as usize;
    let regions = host.config().transport.rail.topology.region_count as usize;
    let tables = [
        scratch::<Limit>(host.device(), actors + regions),
        scratch::<Account>(host.device(), actors),
    ];
    let host = host.adopting(tables);
    host.run(open_limits);
    if let Track::Crowded = book(&host)? {
        book(&host)?;
    }
    host.run(bill_bookings);
    host.run(settle_accounts);
    host.run(deliver_bookings);
    Ok(())
}

fn book(host: &EconomyHost<'_>) -> Result<Track> {
    let round = host.play();
    round.run(choose_carriers);
    let claims = round.list_many::<Claims>(file_claims)?;
    let track = match claims.capacity {
        0 => Track::Clear,
        _ => {
            round
                .hand_over::<Served>(serve(host, &claims))
                .run(turn_away);
            Track::Crowded
        }
    };
    round.run(commit_bookings).run(release_limits);
    Ok(track)
}
