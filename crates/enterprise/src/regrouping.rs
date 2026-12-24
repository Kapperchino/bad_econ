use bad_econ_compute::{
    gpu::random::mix,
    storage::{
        codes::{Code, code_word},
        flags::KernelFaults,
        layout::{HIGH_WORD, LOW_WORD},
        words::*,
    },
};
use bad_econ_core::{
    list::{List, Listing, Packed},
    parameters,
    play::Play,
    record, system,
    system::{Clock, RowId},
    table::{At, Reading, Ref},
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::{
    AVERAGED_FIELDS, COMMON_FIELDS, Good, Parting, SHARED_FIELDS, codes::word_codes,
    enterprise::EstateStatus, labor::UnionStanding,
};
use bad_econ_world::{
    configuration::EconomyConfig,
    host::Control,
    kinds::{Kind, KindExpand},
    location::Location,
    stock::each_good,
    tables::{Actor, ActorRow, ActorView, Actors, Ages, FemaleAges, LedgerCell, Profiles},
    world::World,
};
use cubecl::prelude::*;

const DISTRICTS: u32 = 4;
const AGE_BANDS: u32 = 5;
const FIRST_ADULTS: u32 = 2;
const MOST_CROWDED: u32 = 4;
const WEALTH_LEVELS: u32 = 16;

#[parameters]
pub(crate) struct RegroupingTerms {
    reserve: u32,
    largest: u32,
}

impl RegroupingTerms {
    pub fn of(world: &World) -> Self {
        let config = world.scenario.config();
        let people = u32::try_from(world.metadata.initial_population).unwrap_or(u32::MAX);
        match (config.groups, &config.finance, &config.payroll) {
            (Some(groups), None, None) => Self {
                reserve: groups.vacancies(people),
                largest: people.div_ceil(groups.get()).saturating_mul(MOST_CROWDED),
            },
            _ => Self {
                reserve: 0,
                largest: 0,
            },
        }
    }
}

#[record]
pub struct Place {
    row: Ref<Actor>,
}

#[record]
pub struct Relative {
    kinship: Ref<Actor>,
    row: Ref<Actor>,
}

#[record]
pub struct Merger {
    host: Ref<Actor>,
    guest: Ref<Actor>,
}

pub(crate) struct EmptyRows;
pub(crate) struct PartingGroups;
pub(crate) struct Relatives;
pub(crate) struct Mergers;
pub(crate) struct Adoptions;

impl List for EmptyRows {
    type Row = Place;
}

impl List for PartingGroups {
    type Row = Place;
}

impl List for Relatives {
    type Row = Relative;
}

impl List for Mergers {
    type Row = Merger;
}

impl List for Adoptions {
    type Row = Merger;
}

pub(crate) struct Transfers;
pub(crate) struct Engagements;
pub(crate) struct Guests;

impl Tally for Transfers {
    type By = Actor;
}

impl Tally for Engagements {
    type By = Actor;
}

impl Tally for Guests {
    type By = Actor;
}

#[derive(CubeType)]
struct Kinship {
    job: u32,
    standing: u32,
    landlord: u32,
    region: u32,
    place: u32,
    wealth: u32,
}

#[cube]
fn district(config: &EconomyConfig, along: u32) -> u32 {
    along * comptime!(DISTRICTS) / config.map_size
}

#[cube]
fn doublings(value: Ticks) -> u32 {
    let high = value.extract(HIGH_WORD);
    let low = value.extract(LOW_WORD);
    select(
        high > 0,
        2 * u32::BITS - high.leading_zeros(),
        u32::BITS - low.leading_zeros(),
    )
}

#[cube]
impl Kinship {
    fn of(config: &EconomyConfig, home: &Location, group: &ActorView) -> Self {
        let rural = u32::cast_from(!equal(group.land_plots(), zero()));
        let people = max(group.living_members().extract(LOW_WORD), 1);
        let parting = !equal(group.parting_workers(), zero());
        let reason = group.code::<Parting>();
        let dismissed = parting && reason.is(Parting::Dismissed);
        let jobless = dismissed || (parting && reason.is(Parting::Unhired));
        let unhoused = parting && reason.is(Parting::Unhoused);
        let joining = parting && reason.is(Parting::Joining);
        let leaving = parting && reason.is(Parting::Leaving);
        let changed = Code::<UnionStanding>::select(
            dismissed,
            Code::<UnionStanding>::of(UnionStanding::Blacklisted),
            Code::<UnionStanding>::select(
                joining,
                Code::<UnionStanding>::of(UnionStanding::Member),
                Code::<UnionStanding>::of(UnionStanding::Unorganized),
            ),
        );
        let standing = Code::<UnionStanding>::select(
            dismissed || joining || leaving,
            changed,
            group.code::<UnionStanding>(),
        );
        Kinship {
            job: select(jobless, 0, group.job().extract(LOW_WORD)),
            standing: standing.bits(),
            landlord: select(unhoused, 0, group.landlord().extract(LOW_WORD)),
            region: group.property_region().extract(LOW_WORD),
            place: (district(config, home.y) * comptime!(DISTRICTS) + district(config, home.x)) * 2
                + rural,
            wealth: doublings(divide(group.cash(), people)),
        }
    }

    fn family(&self) -> u32 {
        mix(self.job ^ mix(self.standing ^ mix(self.region ^ mix(self.place))))
    }

    fn related(&self, other: &Kinship) -> bool {
        self.job == other.job
            && self.standing == other.standing
            && self.region == other.region
            && self.place == other.place
    }

    fn alike(&self, other: &Kinship) -> bool {
        self.landlord == other.landlord && self.wealth == other.wealth
    }

    fn rank(&self, families: u32) -> u32 {
        let levels = comptime!(WEALTH_LEVELS);
        self.family() % families * levels + min(self.wealth, levels - 1)
    }
}

#[derive(CubeType)]
struct Movers {
    workers: u32,
    crew: u32,
    people: u32,
    living: u32,
    homes: u32,
}

#[derive(CubeType)]
struct Band {
    people: u32,
    women: u32,
    mothers: u32,
}

#[cube]
fn portion(amount: u32, part: u32, whole: u32) -> u32 {
    u32::cast_from(u64::cast_from(amount) * u64::cast_from(part) / u64::cast_from(max(whole, 1)))
}

#[cube]
impl Movers {
    fn of(group: &ActorView) -> Self {
        let parting = group.parting_workers().extract(LOW_WORD);
        let crew = max(group.eligible_workers().extract(LOW_WORD), 1);
        let living = group.living_members().extract(LOW_WORD);
        let workers = select(parting > 0, min(parting, crew), crew);
        let people = portion(living, workers, crew);
        let unhoused = parting > 0 && group.code::<Parting>().is(Parting::Unhoused);
        let homes = portion(group.housing_available().extract(LOW_WORD), people, living);
        Movers {
            workers,
            crew,
            people,
            living,
            homes: select(unhoused, 0, homes),
        }
    }

    fn adults(&self, group: &ActorView) -> u32 {
        let adults =
            group.young_adults().extract(LOW_WORD) + group.older_adults().extract(LOW_WORD);
        portion(adults, self.workers, self.crew)
    }

    fn band(&self, group: &ActorView, band: u32, before: u32) -> Band {
        let ages = group.ages(At::<Ages>::new(band)).extract(LOW_WORD);
        let women = group
            .female_ages(At::<FemaleAges>::new(band))
            .extract(LOW_WORD);
        let people = portion(before + ages, self.workers, self.crew)
            - portion(before, self.workers, self.crew);
        let leaving = portion(women, people, ages);
        let mothers = group.recovering_mothers().extract(LOW_WORD);
        Band {
            people,
            women: leaving,
            mothers: select(
                band == comptime!(FIRST_ADULTS),
                portion(mothers, leaving, women),
                0,
            ),
        }
    }

    fn share(&self, amount: Ticks, faults: &mut KernelFaults) -> Ticks {
        ratio(amount, self.people, max(self.living, 1)).accumulate(faults)
    }
}

#[cube]
fn adults_first(turn: u32) -> u32 {
    (turn + comptime!(FIRST_ADULTS)) % comptime!(AGE_BANDS)
}

#[cube]
fn vacant(group: &ActorView) -> bool {
    equal(group.living_members(), zero())
        && group.estate_settled().extract(LOW_WORD)
            == code_word::<EstateStatus>(EstateStatus::Transferred)
        && equal(group.investment_firm(), zero())
        && equal(group.move_due(), zero())
        && equal(group.transit(), zero())
}

#[cube]
fn settled(group: &ActorView) -> bool {
    !equal(group.living_members(), zero())
        && equal(group.move_due(), zero())
        && equal(group.split_person(), zero())
}

#[cube]
fn parts(group: &ActorView) -> bool {
    let movers = Movers::of(group);
    let leaving = movers.adults(group);
    let adults = group.young_adults().extract(LOW_WORD) + group.older_adults().extract(LOW_WORD);
    let officers = group.medical_officers().extract(LOW_WORD);
    settled(group)
        && !equal(group.parting_workers(), zero())
        && leaving > 0
        && leaving + officers < adults
}

#[cube]
fn unencumbered(group: &ActorView) -> bool {
    equal(group.investment_firm(), zero())
        && equal(group.investment_good(), zero())
        && equal(group.equity_invested(), zero())
        && equal(group.medical_officers(), zero())
        && equal(group.research_minutes(), zero())
        && equal(group.payroll_reserve(), zero())
        && equal(group.tax_treasury(), zero())
        && equal(group.charge_treasury(), zero())
        && equal(group.public_funds(), zero())
        && equal(group.transit(), zero())
}

#[cube]
fn migrates(group: &ActorView) -> bool {
    group.code::<Parting>().is(Parting::Migrating)
}

#[system(over = Actor)]
fn sort_groups(
    group: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    terms: RegroupingTerms,
    mut empty: Listing<EmptyRows>,
    mut relatives: Listing<Relatives>,
) {
    let view = group.view();
    let row = view.id();
    let profile = profiles.at(Ref::beside(row));
    if terms.reserve > 0 && profile.kind().is_household() {
        if vacant(&view) {
            empty.list(Place { row });
        }
        let whole = equal(view.parting_workers(), zero());
        if parts(&view) || (whole && settled(&view) && unencumbered(&view)) {
            let families = max(config.actors / comptime!(WEALTH_LEVELS), 1);
            let kinship = Kinship::of(&config, &profile.location(), &view);
            relatives.list(Relative {
                kinship: Ref::<Actor>::new(kinship.rank(families)),
                row,
            });
        }
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    enum Match {
        Strangers = 0,
        Merger = 1,
        Adoption = 2,
        Fostering = 3,
    }
}

#[derive(CubeType)]
struct Couple {
    one: ActorView,
    other: ActorView,
}

#[cube]
impl Couple {
    fn suited(
        &self,
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        crowding: &Crowding,
    ) -> Code<Match> {
        let home = profiles.at(Ref::beside(self.one.id())).location();
        let neighbor = profiles.at(Ref::beside(self.other.id())).location();
        let kinship = Kinship::of(config, &home, &self.one);
        let others = Kinship::of(config, &neighbor, &self.other);
        let kin = kinship.related(&others) && (crowding.crowded || kinship.alike(&others));
        let leaves = !equal(self.one.parting_workers(), zero());
        let other_leaves = !equal(self.other.parting_workers(), zero());
        let people = Movers::of(&self.one).people;
        let newcomers = Movers::of(&self.other).people;
        let roomy = people <= crowding.largest && newcomers <= crowding.largest - people;
        let paired = Code::<Match>::select(
            leaves,
            Code::<Match>::of(Match::Adoption),
            Code::<Match>::select(
                other_leaves,
                Code::<Match>::of(Match::Fostering),
                Code::<Match>::of(Match::Merger),
            ),
        );
        let moving = (leaves && migrates(&self.one)) || (other_leaves && migrates(&self.other));
        Code::<Match>::select(
            kin && roomy && !moving && !(leaves && other_leaves),
            paired,
            Code::<Match>::of(Match::Strangers),
        )
    }
}

#[derive(CubeType)]
struct Crowding {
    crowded: bool,
    largest: u32,
}

#[system(over = Actor)]
fn match_relatives(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    terms: RegroupingTerms,
    clock: Clock,
    empty: Packed<EmptyRows>,
    relatives: Packed<Relatives>,
    mut parting: Listing<PartingGroups>,
    mut adoptions: Listing<Adoptions>,
    mut mergers: Listing<Mergers>,
) {
    if id.row < relatives.count() {
        let first = (id.row + clock.day()).is_multiple_of(2);
        let partner = select(first, id.row + 1, max(id.row, 1) - 1);
        let paired = partner < relatives.count() && partner != id.row;
        let own = actors.at(relatives.at(id.row).row);
        let other = actors.at(relatives.at(select(paired, partner, id.row)).row);
        let crowding = Crowding {
            crowded: empty.count() < terms.reserve / 2,
            largest: terms.largest,
        };
        let couple = Couple { one: own, other };
        let suited = Code::<Match>::select(
            paired,
            couple.suited(&config, &profiles, &crowding),
            Code::<Match>::of(Match::Strangers),
        );
        let row = couple.one.id();
        let relative = couple.other.id();
        if suited.is(Match::Adoption) {
            adoptions.list(Merger {
                host: relative,
                guest: row,
            });
        }
        if suited.is(Match::Strangers) && !equal(couple.one.parting_workers(), zero()) {
            parting.list(Place { row });
        }
        if suited.is(Match::Merger) && first {
            let hosts = !lt(couple.one.living_members(), couple.other.living_members());
            mergers.list(Merger {
                host: Ref::<Actor>::new(select(hosts, row.row(), relative.row())),
                guest: Ref::<Actor>::new(select(hosts, relative.row(), row.row())),
            });
        }
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    enum Errand {
        Rest = 0 => REST_WORD,
        Adopt = 1 => ADOPT_WORD,
        Seat = 2 => SEAT_WORD,
        Merge = 3 => MERGE_WORD,
    }
}

#[system(over = Actor)]
fn arrange_transfers(
    id: RowId,
    terms: RegroupingTerms,
    clock: Clock,
    empty: Packed<EmptyRows>,
    parting: Packed<PartingGroups>,
    adoptions: Packed<Adoptions>,
    mergers: Packed<Mergers>,
    mut transfers: Post<Transfers>,
    mut engagements: Post<Engagements>,
) {
    let adopted = adoptions.count();
    let seated = min(empty.count(), parting.count());
    let left = empty.count() - seated;
    let merging = min(mergers.count(), max(terms.reserve, left) - left);
    let seat = id.row - min(id.row, adopted);
    let place = seat - min(seat, seated);
    let merge = Code::<Errand>::select(
        place < merging,
        Code::<Errand>::of(Errand::Merge),
        Code::<Errand>::of(Errand::Rest),
    );
    let settle = Code::<Errand>::select(seat < seated, Code::<Errand>::of(Errand::Seat), merge);
    let errand =
        Code::<Errand>::select(id.row < adopted, Code::<Errand>::of(Errand::Adopt), settle);
    match errand.bits() {
        Errand::ADOPT_WORD => {
            let adoption = adoptions.at(id.row);
            transfers.post(adoption.guest.row(), 0u32, adoption.host.row() + 1);
            engagements.post(adoption.host.row(), 1u32, 0u32);
        }
        Errand::SEAT_WORD => {
            let start = mix(clock.day()) % max(parting.count(), 1);
            let group = parting
                .at((start + seat) % max(parting.count(), 1))
                .row
                .row();
            transfers.post(empty.at(seat).row.row(), group + 1, 0u32);
            engagements.post(group, 1u32, 0u32);
        }
        Errand::MERGE_WORD => {
            let merger = mergers.at(place);
            transfers.post(merger.guest.row(), 0u32, merger.host.row() + 1);
            engagements.post(merger.host.row(), 1u32, 0u32);
        }
        _ => {}
    }
}

pub(crate) fn arrange(day: &Play<'_>) {
    day.run(sort_groups)
        .pack::<EmptyRows>()
        .line_up::<Relatives, relative::kinship>()
        .run(match_relatives)
        .pack::<PartingGroups>()
        .pack::<Adoptions>()
        .pack::<Mergers>()
        .run(arrange_transfers);
}

#[system(over = Actor)]
pub(crate) fn announce_guests(group: ActorRow, mut guests: Post<Guests>) {
    let row = group.id().row() + 1;
    let source = group.splits_from().extract(LOW_WORD);
    let host = group.joins_group().extract(LOW_WORD);
    if source > 0 {
        guests.post(source - 1, row, 0u32);
    }
    if host > 0 {
        guests.post(host - 1, 0u32, row);
    }
}

#[cube]
fn settle_in(host: &mut ActorRow, giver: &ActorView) {
    for field in COMMON_FIELDS {
        let cell = comptime!(LedgerCell::of(field));
        let key = comptime!(cell.key).runtime();
        let value = giver.column::<Ticks>(comptime!(cell.column), key);
        host.set_column::<Ticks>(comptime!(cell.column), key, value);
    }
    host.set_move_target(zero());
    host.set_split_person(zero());
    host.set_investment_good(zero());
    host.set_estate_settled(ticks(code_word::<EstateStatus>(EstateStatus::Open), 0));
    match giver.code::<Parting>().bits() {
        Parting::UNHIRED_WORD => {
            host.set_job(zero());
            host.set_job_days_remaining(zero());
        }
        Parting::JOINING_WORD => {
            host.set_code(Code::<UnionStanding>::of(UnionStanding::Member));
        }
        Parting::LEAVING_WORD => {
            host.set_code(Code::<UnionStanding>::of(UnionStanding::Unorganized));
        }
        Parting::DISMISSED_WORD => {
            host.set_job(zero());
            host.set_job_days_remaining(zero());
            host.set_code(Code::<UnionStanding>::of(UnionStanding::Blacklisted));
        }
        Parting::UNHOUSED_WORD => {
            host.set_landlord(zero());
        }
        _ => {}
    }
}

#[cube]
fn blend(own: u32, people: u32, others: u32, newcomers: u32) -> u32 {
    let total = u64::cast_from(own) * u64::cast_from(people)
        + u64::cast_from(others) * u64::cast_from(newcomers);
    u32::cast_from(total / (u64::cast_from(people) + u64::cast_from(newcomers)))
}

#[system(over = Actor)]
pub(crate) fn receive_people(
    mut host: ActorRow,
    actors: Actors,
    guests: Sums<Guests>,
    mut control: Control,
) {
    let source = host.splits_from().extract(LOW_WORD) + guests.second(host.id().row());
    if source > 0 {
        let mut faults = KernelFaults::none();
        let giver = actors.live(Ref::<Actor>::new(source - 1));
        let movers = Movers::of(&giver);
        let residents = host.living_members().extract(LOW_WORD);
        if residents == 0 {
            settle_in(&mut host, &giver);
        }
        for field in AVERAGED_FIELDS {
            let cell = comptime!(LedgerCell::of(field));
            let key = comptime!(cell.key).runtime();
            let own = host.column::<Ticks>(comptime!(cell.column), key);
            let others = giver.column::<Ticks>(comptime!(cell.column), key);
            let blended = blend(
                own.extract(LOW_WORD),
                residents,
                others.extract(LOW_WORD),
                max(movers.people, 1),
            );
            host.set_column::<Ticks>(comptime!(cell.column), key, ticks(blended, 0));
        }
        for field in SHARED_FIELDS {
            let cell = comptime!(LedgerCell::of(field));
            let key = comptime!(cell.key).runtime();
            let share = movers.share(
                giver.column::<Ticks>(comptime!(cell.column), key),
                &mut faults,
            );
            let own = host.column::<Ticks>(comptime!(cell.column), key);
            let total = plus(own, share).accumulate(&mut faults);
            host.set_column::<Ticks>(comptime!(cell.column), key, total);
        }
        for good in 0..comptime!(Good::COUNT as u32) {
            let at = each_good(good);
            let share = movers.share(giver.inventory(at), &mut faults);
            let total = plus(host.inventory(at), share).accumulate(&mut faults);
            host.set_inventory(at, total);
        }
        let mut before = 0u32;
        for turn in 0..comptime!(AGE_BANDS) {
            let band = adults_first(turn);
            let movement = movers.band(&giver, band, before);
            before += giver.ages(At::<Ages>::new(band)).extract(LOW_WORD);
            let people = host.ages(At::<Ages>::new(band)).extract(LOW_WORD);
            let women = host
                .female_ages(At::<FemaleAges>::new(band))
                .extract(LOW_WORD);
            let mothers = host.recovering_mothers().extract(LOW_WORD);
            host.set_ages(At::<Ages>::new(band), ticks(people + movement.people, 0));
            host.set_female_ages(
                At::<FemaleAges>::new(band),
                ticks(women + movement.women, 0),
            );
            host.set_recovering_mothers(ticks(mothers + movement.mothers, 0));
        }
        host.add_housing_available(ticks(movers.homes, 0));
        host.set_living_members(ticks(residents + movers.people, 0));
        faults.record(&mut control.words);
    }
}

#[system(over = Actor)]
pub(crate) fn release_people(mut giver: ActorRow, guests: Sums<Guests>, mut control: Control) {
    let receiver = giver.joins_group().extract(LOW_WORD) + guests.first(giver.id().row());
    if receiver > 0 {
        let mut faults = KernelFaults::none();
        let movers = Movers::of(&giver.view());
        for field in SHARED_FIELDS {
            let cell = comptime!(LedgerCell::of(field));
            let key = comptime!(cell.key).runtime();
            let held = giver.column::<Ticks>(comptime!(cell.column), key);
            let share = movers.share(held, &mut faults);
            giver.set_column::<Ticks>(comptime!(cell.column), key, minus(held, share));
        }
        for good in 0..comptime!(Good::COUNT as u32) {
            let at = each_good(good);
            let held = giver.inventory(at);
            let share = movers.share(held, &mut faults);
            giver.set_inventory(at, minus(held, share));
        }
        let mut before = 0u32;
        for turn in 0..comptime!(AGE_BANDS) {
            let band = adults_first(turn);
            let movement = movers.band(&giver.view(), band, before);
            let people = giver.ages(At::<Ages>::new(band)).extract(LOW_WORD);
            let women = giver
                .female_ages(At::<FemaleAges>::new(band))
                .extract(LOW_WORD);
            let mothers = giver.recovering_mothers().extract(LOW_WORD);
            before += people;
            giver.set_ages(At::<Ages>::new(band), ticks(people - movement.people, 0));
            giver.set_female_ages(
                At::<FemaleAges>::new(band),
                ticks(women - movement.women, 0),
            );
            giver.set_recovering_mothers(ticks(mothers - movement.mothers, 0));
        }
        let staying = movers.living - movers.people;
        let homes = giver.housing_available();
        giver.set_housing_available(minus(homes, ticks(movers.homes, 0)));
        giver.set_living_members(ticks(staying, 0));
        giver.set_move_target(zero());
        if staying == 0 {
            let owner = !equal(giver.investment_firm(), zero());
            giver.set_estate_settled(ticks(
                select(
                    owner,
                    code_word::<EstateStatus>(EstateStatus::Open),
                    code_word::<EstateStatus>(EstateStatus::Transferred),
                ),
                0,
            ));
        }
        faults.record(&mut control.words);
    }
}
