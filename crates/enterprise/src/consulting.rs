use crate::{ENTRY_CAPITAL, FoundingTerms, opportunities::VISITED_FIRMS, reviewing};
use bad_econ_compute::storage::words::*;
use bad_econ_core::{
    gift::Give,
    system,
    system::Clock,
    table::{Reading, Ref, Unique},
};
use bad_econ_markets::market::{
    exchange::visits::{receives_visitors, visit_fee},
    news::hears_customers,
};
use bad_econ_world::posting::Commission;
use bad_econ_world::{
    configuration::EconomyConfig,
    spatial::FirmsByPatch,
    tables::{Actor, ActorRow, Actors, Consultation, Consultations, Profiles, consultation},
    towns::{HomeTowns, Stop},
};
use cubecl::prelude::*;

#[derive(CubeType)]
struct Desk {
    broker: u32,
    fee: u32,
}

#[cube]
impl Desk {
    fn cheapest(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        homes: &HomeTowns,
        nearby: &FirmsByPatch,
        client: u32,
    ) -> Desk {
        let home = profiles.at(Ref::new(client)).location();
        let town = homes.of(home);
        let patch = homes.patch(home);
        let mut desk = Desk {
            broker: u32::MAX,
            fee: comptime!(ENTRY_CAPITAL),
        };
        let mut seen = 0u32;
        for step in 0..comptime!(Stop::ALL) {
            let stop = homes.stop(patch, step);
            let firms = select(stop.on_map, nearby.count(stop.patch), 0u32);
            let visited = min(firms, comptime!(VISITED_FIRMS) - seen);
            for index in 0..visited {
                let row = nearby.nth(stop.patch, index).row();
                let firm = actors.at(Ref::<Actor>::new(row));
                let local = homes.of(profiles.at(Ref::new(row)).location()) == town;
                let fee = visit_fee(&firm);
                if local && fee < desk.fee && receives_visitors(config, &firm) {
                    desk.broker = row;
                    desk.fee = fee;
                }
            }
            seen += visited;
        }
        desk
    }

    fn found(&self) -> bool {
        self.broker < u32::MAX
    }
}

#[system(over = Actor)]
pub(crate) fn consult_brokers(
    mut founder: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    nearby: FirmsByPatch,
    homes: HomeTowns,
    consultations: Consultations,
    terms: FoundingTerms,
    clock: Clock,
    mut visitors: Give<consultation::visitors>,
) {
    let person = founder.view();
    let tomorrow = clock.day() + 1;
    if reviewing(
        &config,
        &profiles,
        &person,
        tomorrow,
        terms.entrepreneurship,
    ) && !hears_customers(&actors, &person)
    {
        let client = person.id().row();
        let desk = Desk::cheapest(&config, &profiles, &actors, &homes, &nearby, client);
        if desk.found() {
            Commission {
                fee: ticks(desk.fee, 0),
            }
            .charge(&mut founder);
            visitors.give(Ref::<Consultation>::new(desk.broker), 1u32);
            consultations
                .claim(Unique::<Consultation>::assume(Ref::beside(founder.id())))
                .set_briefed(true);
        }
    }
}
