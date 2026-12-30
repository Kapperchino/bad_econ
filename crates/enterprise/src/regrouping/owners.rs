use super::*;
use bad_econ_core::{
    list::{List, Listed, Listing, Packed},
    play::Play,
    record,
    stream::StreamStore,
    system::RowId,
};
use bad_econ_world::registry::{
    records::{Petition, Petitions, requested},
    request::{HouseholdSplit, KernelRequest, RequestKind},
};

#[record]
pub struct Place {
    household: Unique<Actor>,
}

struct Owners;
struct Vacancies;
struct Assigned;

impl List for Owners {
    type Row = Place;
}

impl List for Vacancies {
    type Row = Place;
}

impl List for Assigned {
    type Row = Petition;
}

#[system(over = Actor)]
fn list_places(
    household: ActorRow,
    profiles: Profiles<Reading>,
    requests: Listed<Petitions>,
    mut owners: Listing<Owners>,
    mut vacancies: Listing<Vacancies>,
) {
    let row = household.id().row();
    let request = requested(&requests, row);
    if request.bits() == KernelRequest::household(HouseholdSplit::SeparateOwner).bits() {
        owners.list(Place {
            household: household.own(),
        });
    }
    if request.is_none()
        && profiles
            .at(Ref::beside(household.id()))
            .kind()
            .is_household()
        && vacant(&household.view())
        && equal(household.splits_from(), zero())
    {
        vacancies.list(Place {
            household: household.own(),
        });
    }
}

#[system(over = Listed<Packed<Owners>>)]
fn reserve_places(
    id: RowId,
    owners: Packed<Owners>,
    vacancies: Packed<Vacancies>,
    clock: Clock,
    actors: Actors,
    profiles: Profiles<Reading>,
) {
    if id.row < min(owners.count(), vacancies.count()) {
        let offset = mix(clock.day()) % max(owners.count(), 1);
        let parent = owners
            .at((offset + id.row) % max(owners.count(), 1))
            .household;
        let row = vacancies.at(id.row).household;
        let mut source = actors.claim(parent);
        let mut target = actors.claim(row);
        let profile = profiles.at(Ref::beside(parent.target()));
        let home = profile.location();
        source.set_parting_workers(ticks(1, 0));
        source.set_code(Code::<Parting>::of(Parting::Founder));
        target.set_splits_from(ticks(parent.row() + 1, 0));
        target.set_parent_household(profile.identity());
        target.set_move_x(ticks(home.x, 0));
        target.set_move_y(ticks(home.y, 0));
    }
}

#[system(over = Actor)]
fn issue_requests(
    mut household: ActorRow,
    requests: Listed<Petitions>,
    mut assigned: Listing<Assigned>,
) {
    let row = household.id().row();
    let source = household.splits_from().extract(LOW_WORD);
    let mut request = requested(&requests, row);
    let mut birth = 0u32;
    if requests.holds(row) {
        birth = requests.at(row).birth;
    }
    if request.is(RequestKind::Part) {
        household.set_parent_household(zero());
    }
    if request.is_none() && source > 0 {
        request = KernelRequest::targeting(RequestKind::Rehouse, source - 1);
    }
    if request.bits() == KernelRequest::household(HouseholdSplit::SeparateOwner).bits() {
        request = KernelRequest::none();
        household.set_split_person(zero());
    }
    if !request.is_none() || birth > 0 {
        assigned.list(Petition {
            request: request.bits(),
            birth,
        });
    }
}

pub(crate) fn rehouse(day: &Play<'_>) -> StreamStore {
    day.run(list_places)
        .pack::<Owners>()
        .pack::<Vacancies>()
        .run(reserve_places)
        .run(issue_requests)
        .list::<Assigned>()
}
