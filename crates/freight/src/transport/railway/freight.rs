use super::*;
use bad_econ_core::{
    bundle,
    stream::StreamStore,
    table::{Ref, TableName},
    world::{TableStore, World as CoreWorld},
};
use bad_econ_domain::codes::word_codes;
use bad_econ_world::{tables::Actor, transport::rail::Timetable};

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
use claims::{Claims, Served, file_claims, serve, turn_away};

const PLACE_BITS: u32 = 31;

#[bundle]
pub struct Rail {
    pub timetable: Timetable,
    pub map: RailMap,
}

#[cube]
impl Rail {
    pub fn candidate(
        &self,
        config: &EconomyConfig,
        request: &FreightRequest,
        stop: u32,
    ) -> FreightRoute {
        request.candidate(config, &self.timetable, &self.map.routes, stop)
    }
}

enum Track {
    Clear,
    Crowded,
}

pub fn consign(world: &World, consignments: &StreamStore, rotation: u32) -> Result<()> {
    let orders = match world.config().railway.as_ref().map(|rail| rail.activity) {
        Some(NetworkActivity::Active) => consignments.capacity,
        Some(NetworkActivity::Dormant) | None => 0,
    };
    let actors = world.metadata.actors.len();
    (0..orders)
        .step_by(actors)
        .map(|first| first..(first + actors).min(orders))
        .try_for_each(|lot| {
            let bookings = TableStore::cleared::<Booking>(&world.device, lot.len());
            let lots = world.beside([bookings]);
            lots.play()
                .tune(Lot {
                    first: lot.start as u32,
                    seller_bits: u32::BITS - (actors as u32).leading_zeros(),
                    rotation,
                })
                .hand_over::<Consigned>(consignments.clone())
                .run(open_bookings);
            ship(world, &lots)
        })
}

pub fn ship(world: &World, lots: &CoreWorld) -> Result<()> {
    let config = world.config();
    let actors = config.actors as usize;
    let regions = world.table(RailRegion::NAME).rows;
    let yard = lots.beside([
        TableStore::cleared::<Limit>(&world.device, actors + regions),
        TableStore::cleared::<Account>(&world.device, actors),
    ]);
    let day = yard.play();
    day.run(open_limits);
    if let Track::Crowded = book(&yard)? {
        book(&yard)?;
    }
    day.run(bill_bookings)
        .run(settle_accounts)
        .run(deliver_bookings);
    Ok(())
}

fn book(yard: &CoreWorld) -> Result<Track> {
    let round = yard.play();
    round.run(choose_carriers);
    let claims = round.list_many::<Claims>(file_claims)?;
    let track = match claims.capacity {
        0 => Track::Clear,
        _ => {
            round
                .hand_over::<Served>(serve(yard, &claims))
                .run(turn_away);
            Track::Crowded
        }
    };
    round.run(commit_bookings).run(release_limits);
    Ok(track)
}
