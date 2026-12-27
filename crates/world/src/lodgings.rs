use crate::tables::{ActorRow, Actors, CrewRow, CrewView, Lodge};
use bad_econ_compute::storage::{layout::LOW_WORD, words::*};
use bad_econ_core::table::{At, Ref};
use bad_econ_domain::HOME_SEATS;
use cubecl::prelude::*;

pub const LODGES: u32 = HOME_SEATS as u32;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Tenancy {
    pub landlord: u32,
    pub homes: u32,
}

#[cube]
pub(crate) fn share(amount: u32, part: u32, whole: u32) -> u32 {
    u32::cast_from(quotient(
        u64::cast_from(amount) * u64::cast_from(min(part, whole)),
        u64::cast_from(max(whole, 1)),
    ))
}

#[cube]
impl Tenancy {
    pub fn at(crew: &CrewView, seat: u32) -> Tenancy {
        let seat = At::<Lodge>::new(seat);
        Tenancy {
            landlord: crew.landlord(seat),
            homes: crew.homes(seat),
        }
    }

    pub fn settle(&self, crew: &mut CrewRow, seat: u32) {
        let seat = At::<Lodge>::new(seat);
        let held = self.homes > 0 || !equal(crew.rent(seat), zero());
        crew.set_landlord(seat, select(held, self.landlord, 0));
        crew.set_homes(seat, self.homes);
    }

    fn seat_in(&self, crew: &CrewView) -> u32 {
        let none = comptime!(LODGES).runtime();
        let mut own = none;
        let mut free = none;
        for seat in 0..comptime!(LODGES) {
            let held = Tenancy::at(crew, seat);
            own = select(own == none && held.landlord == self.landlord, seat, own);
            free = select(free == none && held.landlord == 0, seat, free);
        }
        select(own == none, free, own)
    }

    pub fn join(&self, crew: &mut CrewRow) -> u32 {
        let seat = self.seat_in(&crew.view());
        let admitted = self.homes > 0 && seat < comptime!(LODGES);
        if admitted {
            let held = Tenancy::at(&crew.view(), seat);
            Tenancy {
                landlord: self.landlord,
                homes: held.homes + self.homes,
            }
            .settle(crew, seat);
        }
        select(admitted, self.homes, 0)
    }

    fn rent(&self, actors: &Actors) -> u64 {
        let landlord = Ref::new(max(self.landlord, 1) - 1);
        u64::cast_from(self.homes) * u64::cast_from(actors.at(landlord).price().extract(LOW_WORD))
    }
}

#[cube]
pub fn homes_held(crew: &CrewView) -> u32 {
    let mut homes = 0u32;
    for seat in 0..comptime!(LODGES) {
        homes += Tenancy::at(crew, seat).homes;
    }
    homes
}

#[cube]
pub fn main_landlord(crew: &CrewView) -> u32 {
    let mut main = Tenancy {
        landlord: 0u32,
        homes: 0u32,
    };
    for seat in 0..comptime!(LODGES) {
        let held = Tenancy::at(crew, seat);
        let larger = held.homes > main.homes;
        main.landlord = select(larger, held.landlord, main.landlord);
        main.homes = select(larger, held.homes, main.homes);
    }
    main.landlord
}

#[cube]
pub fn trim_homes(crew: &mut CrewRow, homes: u32) {
    let held = homes_held(&crew.view());
    let mut seen = 0u32;
    for seat in 0..comptime!(LODGES) {
        let tenancy = Tenancy::at(&crew.view(), seat);
        let past = seen + tenancy.homes;
        Tenancy {
            landlord: tenancy.landlord,
            homes: share(past, homes, held) - share(seen, homes, held),
        }
        .settle(crew, seat);
        seen = past;
    }
}

#[cube]
pub fn share_homes(giver: &mut CrewRow, host: &mut CrewRow, moving: u32) {
    let held = homes_held(&giver.view());
    let mut seen = 0u32;
    for seat in 0..comptime!(LODGES) {
        let tenancy = Tenancy::at(&giver.view(), seat);
        let past = seen + tenancy.homes;
        let leaving = share(past, moving, held) - share(seen, moving, held);
        let admitted = Tenancy {
            landlord: tenancy.landlord,
            homes: leaving,
        }
        .join(host);
        Tenancy {
            landlord: tenancy.landlord,
            homes: tenancy.homes - admitted,
        }
        .settle(giver, seat);
        seen = past;
    }
}

#[cube]
pub fn lodges_wanted(host: &CrewView, guest: &CrewView) -> u32 {
    let mut wanted = 0u32;
    for seat in 0..comptime!(LODGES) {
        let arriving = Tenancy::at(guest, seat);
        let mut met = 0u32;
        for other in 0..comptime!(LODGES) {
            let held = Tenancy::at(host, other);
            met += u32::cast_from(held.homes > 0 && held.landlord == arriving.landlord);
        }
        wanted += u32::cast_from(Tenancy::at(host, seat).homes > 0);
        wanted += u32::cast_from(arriving.homes > 0 && met == 0);
    }
    wanted
}

#[cube]
pub fn homes_lost(host: &CrewView, guest: &CrewView) -> u32 {
    let mut free = 0u32;
    for seat in 0..comptime!(LODGES) {
        free += u32::cast_from(Tenancy::at(host, seat).homes == 0);
    }
    let mut lost = 0u32;
    for seat in 0..comptime!(LODGES) {
        let arriving = Tenancy::at(guest, seat);
        let mut met = 0u32;
        for other in 0..comptime!(LODGES) {
            let held = Tenancy::at(host, other);
            met += u32::cast_from(held.homes > 0 && held.landlord == arriving.landlord);
        }
        let taking = u32::cast_from(arriving.homes > 0 && met == 0);
        lost += select(taking > free, arriving.homes, 0u32);
        free -= min(taking, free);
    }
    lost
}

#[cube]
pub fn average_rent(crew: &CrewView, actors: &Actors, otherwise: u32) -> u32 {
    let mut rent = 0u64;
    for seat in 0..comptime!(LODGES) {
        rent += Tenancy::at(crew, seat).rent(actors);
    }
    let homes = homes_held(crew);
    select(
        homes > 0,
        u32::cast_from(quotient_up(rent, u64::cast_from(max(homes, 1)))),
        otherwise,
    )
}

#[cube]
pub fn owe_landlords(crew: &mut CrewRow, actors: &Actors, paid: Ticks) {
    let mut whole = 0u64;
    for seat in 0..comptime!(LODGES) {
        whole += Tenancy::at(&crew.view(), seat).rent(actors);
    }
    let whole = max(whole, 1u64);
    let paid = native(paid);
    let mut seen = 0u64;
    for seat in 0..comptime!(LODGES) {
        let past = seen + Tenancy::at(&crew.view(), seat).rent(actors);
        let due = quotient(paid * past, whole) - quotient(paid * seen, whole);
        crew.add_rent(At::<Lodge>::new(seat), narrowed(due));
        seen = past;
    }
}

#[cube]
pub fn report_homes(group: &mut ActorRow, crew: &CrewView) {
    group.set_housing_available(ticks(homes_held(crew), 0));
    group.set_landlord(ticks(main_landlord(crew), 0));
}
