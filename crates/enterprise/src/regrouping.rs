use bad_econ_compute::storage::{
    codes::{Code, code_word},
    flags::KernelFaults,
    layout::{HIGH_WORD, LOW_WORD},
    words::*,
};
use bad_econ_core::{
    bundle, filter,
    groups::{Grouping, Regrouping, Role, Room, picked},
    schedule::Gating,
    system,
    system::{Draw, Purpose},
    table::{At, Reading, Ref, Unique},
};
use bad_econ_domain::{
    AVERAGED_FIELDS, COMMON_FIELDS, Field, Good, Home, HousingState, Kinship, Parting,
    SHARED_FIELDS, enterprise::EstateStatus, labor::UnionStanding,
};
use bad_econ_world::{
    configuration::EconomyConfig,
    host::Control,
    kinds::{Kind, KindExpand},
    purses::{Leavers, Wallets},
    stock::each_good,
    subsystem::Hosted,
    tables::{Actor, ActorRow, ActorView, Actors, Ages, FemaleAges, LedgerCell, Profiles},
    world::World,
};
use cubecl::prelude::*;

struct Seats;

impl Purpose for Seats {
    const NAME: &'static str = "seats";
}

const AGE_BANDS: u32 = 5;
const FIRST_ADULTS: u32 = 2;

pub(crate) fn regrouping(world: &World) -> Regrouping {
    let config = world.scenario.config();
    let people = u32::try_from(world.metadata.initial_population).unwrap_or(u32::MAX);
    match (config.groups, &config.finance, &config.payroll) {
        (Some(groups), None, None) => match groups.vacancies(people) {
            0 => Regrouping::Never,
            reserve => Regrouping::Daily(Room::new(groups.get(), people, reserve)),
        },
        _ => Regrouping::Never,
    }
}

pub(crate) fn people_moving<C: Hosted>(context: &C) -> Gating {
    match regrouping(context.economy()) {
        Regrouping::Never => Gating::Skip,
        Regrouping::Daily(_) => Gating::Run,
    }
}

#[bundle]
pub(crate) struct People {
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
}

#[cube]
impl Grouping for People {
    type Row = Actor;
    type Attribute = Kinship;

    fn role(people: &People, row: u32) -> Code<Role> {
        let group = people.actors.at(Ref::<Actor>::new(row));
        let household = people
            .profiles
            .at(Ref::beside(group.id()))
            .kind()
            .is_household();
        let whole = equal(group.parting_workers(), zero()) && settled(&group);
        let resting = Code::<Role>::select(
            vacant(&group),
            Code::<Role>::of(Role::Vacant),
            Code::<Role>::select(
                whole && unencumbered(&group),
                Code::<Role>::of(Role::Whole),
                Code::<Role>::of(Role::Apart),
            ),
        );
        let moving = Code::<Role>::select(
            migrates(&group),
            Code::<Role>::of(Role::Leaving),
            Code::<Role>::of(Role::Parting),
        );
        Code::<Role>::select(
            household,
            Code::<Role>::select(parts(&group), moving, resting),
            Code::<Role>::of(Role::Apart),
        )
    }

    fn members(people: &People, row: u32) -> u32 {
        Movers::of(&people.actors.at(Ref::<Actor>::new(row))).people
    }

    fn value(people: &People, row: u32, #[comptime] attribute: Kinship) -> u32 {
        let group = people.actors.at(Ref::<Actor>::new(row));
        match comptime!(attribute) {
            Kinship::Status => u32::cast_from(!equal(group.land_plots(), zero())),
            Kinship::Ability => u32::cast_from(
                2 * group.eligible_workers().extract(LOW_WORD)
                    >= group.living_members().extract(LOW_WORD),
            ),
            Kinship::Region => group.property_region().extract(LOW_WORD),
            Kinship::District => {
                let home = people.profiles.at(Ref::beside(group.id())).location();
                district(&people.config, home.y) * comptime!(Home::DISTRICTS)
                    + district(&people.config, home.x)
            }
            Kinship::Employer => select(
                parts_with(&group, Parting::Dismissed) || parts_with(&group, Parting::Unhired),
                0,
                group.job().extract(LOW_WORD),
            ),
            Kinship::Union => union_standing(&group).bits(),
            Kinship::Landlord => select(
                parts_with(&group, Parting::Unhoused),
                0,
                group.landlord().extract(LOW_WORD),
            ),
            Kinship::Wealth => doublings(divide(
                group.cash(),
                max(group.living_members().extract(LOW_WORD), 1),
            )),
            Kinship::Town | Kinship::FineWealth | Kinship::Home | Kinship::Age | Kinship::Sex => {
                comptime!(0u32).runtime()
            }
        }
    }
}

#[cube]
fn district(config: &EconomyConfig, along: u32) -> u32 {
    along * comptime!(Home::DISTRICTS) / config.map_size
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
fn parts_with(group: &ActorView, #[comptime] reason: Parting) -> bool {
    !equal(group.parting_workers(), zero()) && group.code::<Parting>().is(reason)
}

#[cube]
fn union_standing(group: &ActorView) -> Code<UnionStanding> {
    let staying = Code::<UnionStanding>::select(
        parts_with(group, Parting::WalkingOut),
        Code::<UnionStanding>::of(UnionStanding::Striking),
        group.code::<UnionStanding>(),
    );
    let pardoned = Code::<UnionStanding>::select(
        parts_with(group, Parting::Pardoned),
        Code::<UnionStanding>::of(UnionStanding::Working),
        staying,
    );
    Code::<UnionStanding>::select(
        parts_with(group, Parting::Dismissed),
        Code::<UnionStanding>::of(UnionStanding::Blacklisted),
        pardoned,
    )
}

#[derive(CubeType)]
struct Movers {
    workers: u32,
    crew: u32,
    people: u32,
    living: u32,
    debtors: u32,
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
    u32::cast_from(quotient(
        u64::cast_from(amount) * u64::cast_from(part),
        u64::cast_from(max(whole, 1)),
    ))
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
        let housed = min(group.housing_available().extract(LOW_WORD), living);
        let homes = portion(housed, people, living);
        Movers {
            workers,
            crew,
            people,
            living,
            debtors: select(unhoused, living - housed, living),
            homes: select(unhoused, 0, homes),
        }
    }

    fn union_members(&self, group: &ActorView, draw: u32) -> u32 {
        let members = min(group.union_members().extract(LOW_WORD), self.crew);
        let organized =
            parts_with(group, Parting::WalkingOut) || parts_with(group, Parting::Dismissed);
        select(
            organized,
            min(self.workers, members),
            picked(draw, self.workers, members, self.crew),
        )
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

    fn share_of(
        &self,
        #[comptime] field: Field,
        amount: Ticks,
        faults: &mut KernelFaults,
    ) -> Ticks {
        match comptime!(field) {
            Field::RentArrears => {
                ratio(amount, min(self.people, self.debtors), max(self.debtors, 1))
                    .accumulate(faults)
            }
            _ => self.share(amount, faults),
        }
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

#[filter(over = Actor)]
fn transfers_people(group: ActorRow) -> bool {
    !equal(group.splits_from(), zero()) || !equal(group.joins_group(), zero())
}

#[system(over = Actor, filter = transfers_people)]
pub(crate) fn move_people(
    group: ActorRow,
    actors: Actors,
    wallets: Wallets,
    draw: Draw<Seats>,
    mut control: Control,
) {
    let own = group.id().row() + 1;
    let source = group.splits_from().extract(LOW_WORD);
    let target = group.joins_group().extract(LOW_WORD);
    let host = select(source > 0, own, target) - 1;
    let giver = select(source > 0, source, own) - 1;
    let mut host = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(host)));
    let mut giver = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(giver)));
    let movers = Movers::of(&giver.view());
    let union_members = movers.union_members(&giver.view(), draw.word(0));
    let mut faults = KernelFaults::none();
    let mut left = wallets.open(&giver.view());
    let taken = left.share_leaving(
        movers.people,
        Code::<Leavers>::select(
            parts_with(&giver.view(), Parting::Unhoused),
            Code::<Leavers>::of(Leavers::Poorest),
            Code::<Leavers>::of(Leavers::Anybody),
        ),
        movers.share(giver.cash(), &mut faults),
    );
    let mut joined = wallets.open(&host.view());
    joined.welcome(&taken);
    receive_people(&mut host, &giver.view(), &movers, &mut faults);
    host.add_union_members(ticks(
        select(
            parts_with(&giver.view(), Parting::Dismissed),
            0,
            union_members,
        ),
        0,
    ));
    giver.set_union_members(minus(giver.union_members(), ticks(union_members, 0)));
    release_people(&mut giver, &movers, &mut faults);
    host.set_cash(joined.cash());
    giver.set_cash(left.cash());
    wallets.close(&joined);
    wallets.close(&left);
    faults.record(&mut control.words);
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
    host.set_union_members(zero());
    host.set_estate_settled(ticks(code_word::<EstateStatus>(EstateStatus::Open), 0));
    match giver.code::<Parting>().bits() {
        Parting::UNHIRED_WORD => {
            host.set_job(zero());
            host.set_job_days_remaining(zero());
        }
        Parting::WALKING_OUT_WORD => {
            host.set_code(Code::<UnionStanding>::of(UnionStanding::Striking));
        }
        Parting::PARDONED_WORD => {
            host.set_code(Code::<UnionStanding>::of(UnionStanding::Working));
        }
        Parting::DISMISSED_WORD => {
            host.set_job(zero());
            host.set_job_days_remaining(zero());
            host.set_code(Code::<UnionStanding>::of(UnionStanding::Blacklisted));
        }
        Parting::UNHOUSED_WORD => {
            host.set_landlord(zero());
            host.set_code(Code::<HousingState>::of(HousingState::Homeless));
        }
        _ => {}
    }
}

#[cube]
fn blend(own: u32, people: u32, others: u32, newcomers: u32) -> u32 {
    let total = u64::cast_from(own) * u64::cast_from(people)
        + u64::cast_from(others) * u64::cast_from(newcomers);
    u32::cast_from(quotient(
        total,
        u64::cast_from(people) + u64::cast_from(newcomers),
    ))
}

#[cube]
fn receive_people(
    host: &mut ActorRow,
    giver: &ActorView,
    movers: &Movers,
    faults: &mut KernelFaults,
) {
    let residents = host.living_members().extract(LOW_WORD);
    if residents == 0 {
        settle_in(host, giver);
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
        let share = movers.share_of(
            field,
            giver.column::<Ticks>(comptime!(cell.column), key),
            faults,
        );
        let own = host.column::<Ticks>(comptime!(cell.column), key);
        let total = plus(own, share).accumulate(faults);
        host.set_column::<Ticks>(comptime!(cell.column), key, total);
    }
    for good in 1..comptime!(Good::COUNT as u32 + 1) {
        let at = each_good(good);
        let share = movers.share(giver.inventory(at), faults);
        let total = plus(host.inventory(at), share).accumulate(faults);
        host.set_inventory(at, total);
    }
    let mut before = 0u32;
    for turn in 0..comptime!(AGE_BANDS) {
        let band = adults_first(turn);
        let movement = movers.band(giver, band, before);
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
}

#[cube]
fn release_people(giver: &mut ActorRow, movers: &Movers, faults: &mut KernelFaults) {
    for field in SHARED_FIELDS {
        let cell = comptime!(LedgerCell::of(field));
        let key = comptime!(cell.key).runtime();
        let held = giver.column::<Ticks>(comptime!(cell.column), key);
        let share = movers.share_of(field, held, faults);
        giver.set_column::<Ticks>(comptime!(cell.column), key, minus(held, share));
    }
    for good in 1..comptime!(Good::COUNT as u32 + 1) {
        let at = each_good(good);
        let held = giver.inventory(at);
        let share = movers.share(held, faults);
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
}
