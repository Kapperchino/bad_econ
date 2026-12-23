use super::freight::{
    accounts::{Account, Limit},
    booking::Booking,
    claims::Claim,
};
use bad_econ_core::{
    stream::Granted,
    stream::Record,
    table::{Extents, Table},
};
use bad_econ_domain::Scenario;
use bad_econ_world::transport::rail::{
    Carrier, RailQuote, RailRegion, RailRoute, Segment, Station, Stop, Terminal, TrackRight,
};

fn row_words<T: Table>() -> u64 {
    T::schema().layout(&Extents::default()).row_words() as u64
}

pub fn memory_words(scenario: &Scenario, actors: u64) -> u64 {
    let config = scenario.config();
    match config.railway.companies.as_slice() {
        [] => 0,
        companies => {
            let companies = companies.len() as u64;
            let stations = config.railway.stations().len() as u64;
            let stops = config.railway.route_origins() as u64;
            let segments = config.railway.segments.len() as u64;
            let regions = scenario.rail_geography().regions.len() as u64;
            let growth = (actors / 64).next_power_of_two().clamp(64, 16_384);
            let shippers = (actors + growth).next_multiple_of(growth);
            let saved = shippers * row_words::<Terminal>()
                + companies * row_words::<Carrier>()
                + stops * stations * row_words::<RailRoute>()
                + stations.pow(2) * scenario.ring() as u64 * row_words::<RailQuote>();
            let booked = 2 * (shippers + regions) * row_words::<Limit>()
                + shippers
                    * (2 * row_words::<Account>()
                        + row_words::<Booking>()
                        + 2 * Granted::<Claim>::WORDS as u64);
            booked
                + 2 * saved
                + companies.pow(2) * row_words::<TrackRight>()
                + stations * row_words::<Station>()
                + stops * row_words::<Stop>()
                + segments * row_words::<Segment>()
                + regions * row_words::<RailRegion>()
        }
    }
}
