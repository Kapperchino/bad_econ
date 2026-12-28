use crate::habits::{Living, Work, loss, union_loss};
use bad_econ_compute::storage::{
    codes::{Code, code_word},
    flags::KernelFaults,
    layout::{HIGH_WORD, LOW_WORD},
    words::*,
};
use bad_econ_core::{
    bundle, filter,
    groups::{Grouping, Regrouping, Role, Room},
    schedule::Gating,
    system,
    table::{At, Reading, Ref, Unique},
};
use bad_econ_domain::{
    AVERAGED_FIELDS, COMMON_FIELDS, Field, Good, Home, HousingState, Kinship, Parting,
    SHARED_FIELDS, enterprise::EstateStatus,
};
use bad_econ_world::{
    business::merchant,
    configuration::EconomyConfig,
    crews::{
        Berth, Roster, SEATS, SHARED_SEATS, mostly_organized, organized_workers, part_of,
        seated_workers, seats_wanted, share_crews, share_organized, union_members,
        workers_unseated,
    },
    host::Control,
    kinds::{Kind, KindExpand},
    lodgings::{LODGES, homes_lost, lodges_wanted, report_homes, share_homes},
    millers::{report_mill, share_mills},
    purses::{Leavers, Means, Wallets},
    stock::each_good,
    subsystem::Hosted,
    tables::{Actor, ActorRow, ActorView, Actors, Ages, Crew, FemaleAges, LedgerCell, Profiles},
    world::World,
};
use cubecl::prelude::*;

const AGE_BANDS: u32 = 5;
const FIRST_ADULTS: u32 = 2;
const RICHEST_SHARE: u32 = 10;
const UPROOTING: f32 = 12.0;

pub(crate) fn regrouping(world: &World) -> Regrouping {
    let config = world.scenario.config();
    let people = u32::try_from(world.metadata.initial_population).unwrap_or(u32::MAX);
    match (config.groups, &config.finance, &config.payroll) {
        (Some(groups), None, None) => match groups.vacancies(people) {
            0 => Regrouping::Never,
            reserve => {
                let actors = &world.metadata.actors;
                let rows = actors.len() - actors.firms();
                Regrouping::Daily(
                    Room::new(groups.get(), people, reserve).limited(groups.get(), rows),
                )
            }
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
    roster: Roster,
    means: Means,
}

#[cube]
impl People {
    fn group(&self, row: u32) -> ActorView {
        self.actors.at(Ref::<Actor>::new(row))
    }

    fn living(&self, row: u32) -> Living {
        let group = self.group(row);
        Living::of(&group, jobless(&self.roster, &group))
    }

    fn work(&self, row: u32) -> Work {
        let mut work = Work::none();
        #[comptime]
        if let ComptimeOption::Some(crews) = &self.roster.crews {
            let crew = crews.at(Ref::<Crew>::new(row));
            for seat in 0..comptime!(SEATS) {
                let berth = Berth::at(&crew, seat);
                if berth.workers > 0 && berth.employer > 0 {
                    let employer = self.group(berth.employer - 1);
                    let kind = self.profiles.at(Ref::beside(employer.id())).kind();
                    work.employ(&kind, merchant(&employer), berth.workers);
                }
            }
        }
        work
    }

    fn uprooted(&self, row: u32, other: u32) -> f32 {
        #[comptime]
        match &self.roster.crews {
            ComptimeOption::None => 0.0f32.runtime(),
            ComptimeOption::Some(crews) => {
                let own = crews.at(Ref::<Crew>::new(row));
                let others = crews.at(Ref::<Crew>::new(other));
                let people = workers_unseated(&own, &others) + homes_lost(&own, &others);
                f32::cast_from(people) * comptime!(UPROOTING).runtime()
            }
        }
    }

    fn strain_of(&self, row: u32, reason: Code<Parting>, movers: u32) -> f32 {
        let group = self.group(row);
        let all = self.living(row);
        let crew = max(group.eligible_workers().extract(LOW_WORD), 1);
        let share = f32::cast_from(movers) / f32::cast_from(crew);
        let mut leaving = all.part(share);
        let mut staying = all.part(1.0f32 - share);
        if reason.is(Parting::Jobless) {
            leaving.income = 0.0f32;
            staying.income = all.income;
            leaving.jobless = all.jobless;
            staying.jobless = 0.0f32;
        } else if reason.is(Parting::Poorest) {
            let people = group.living_members().extract(LOW_WORD);
            let mut fortune = self.means.look(&group);
            let poorest = fortune.share_leaving(
                portion(people, movers, crew),
                Code::<Leavers>::of(Leavers::Poorest),
                ratio(group.cash(), movers, crew).value,
            );
            leaving.cash = f32::cast_from(native(poorest.cash()));
            staying.cash = f32::cast_from(native(fortune.cash()));
        }
        let split = select(
            reason.is(Parting::Organized),
            union_loss(&leaving, &staying),
            0.0f32,
        );
        select(
            movers > 0 && movers < crew,
            loss(&leaving, &staying) + split,
            0.0f32,
        )
    }

    fn division(&self, row: u32, reason: Code<Parting>, workers: u32) -> Division {
        Division {
            reason,
            workers,
            strain: self.strain_of(row, reason, workers),
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Division {
    reason: Code<Parting>,
    workers: u32,
    strain: f32,
}

#[cube]
impl Division {
    fn or(&self, other: &Division) -> Division {
        let better = other.strain > self.strain;
        Division {
            reason: Code::<Parting>::select(better, other.reason, self.reason),
            workers: select(better, other.workers, self.workers),
            strain: max(self.strain, other.strain),
        }
    }
}

#[cube]
fn organized(roster: &Roster, group: &ActorView) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => 0u32.runtime(),
        ComptimeOption::Some(crews) => {
            organized_workers(&crews.at(Ref::<Crew>::new(group.id().row())))
        }
    }
}

#[cube]
fn jobless(roster: &Roster, group: &ActorView) -> u32 {
    let able = group.eligible_workers().extract(LOW_WORD);
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => 0u32.runtime(),
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(group.id().row()));
            able - min(able, seated_workers(&crew))
        }
    }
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
        let whole = forced(&group) == 0 && settled(&group);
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
            leaves(&group),
            Code::<Role>::of(Role::Leaving),
            Code::<Role>::of(Role::Parting),
        );
        Code::<Role>::select(
            household,
            Code::<Role>::select(parts(&group), moving, resting),
            Code::<Role>::of(Role::Apart),
        )
    }

    fn compatible(people: &People, row: u32, other: u32) -> bool {
        #[comptime]
        match &people.roster.crews {
            ComptimeOption::None => true.runtime(),
            ComptimeOption::Some(crews) => {
                let own = crews.at(Ref::<Crew>::new(row));
                let others = crews.at(Ref::<Crew>::new(other));
                mostly_organized(&own) == mostly_organized(&others)
                    && seats_wanted(&own, &others) <= comptime!(SHARED_SEATS)
                    && lodges_wanted(&own, &others) <= comptime!(LODGES)
            }
        }
    }

    fn place(people: &People, row: u32, turn: u32) -> f32 {
        people.living(row).place(turn)
    }

    fn loss(people: &People, row: u32, other: u32) -> f32 {
        let own = people.living(row);
        let others = people.living(other);
        loss(&own, &others)
            + people.work(row).loss(&own, &people.work(other), &others)
            + people.uprooted(row, other)
    }

    fn strain(people: &People, row: u32) -> f32 {
        let group = people.group(row);
        let mut strain = 0.0f32;
        if divides(&group) {
            strain = people.strain_of(
                row,
                group.code::<Parting>(),
                group.parting_workers().extract(LOW_WORD),
            );
        }
        strain
    }

    fn members(people: &People, row: u32) -> u32 {
        let group = people.group(row);
        Movers::of(&group, forced(&group)).people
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
            Kinship::Landlord => select(
                parts_with(&group, Parting::Unhoused),
                0,
                group.landlord().extract(LOW_WORD),
            ),
            Kinship::Wealth => doublings(divide(
                group.cash(),
                max(group.living_members().extract(LOW_WORD), 1),
            )),
            Kinship::Contract
            | Kinship::Town
            | Kinship::FineWealth
            | Kinship::Home
            | Kinship::Age
            | Kinship::Sex => comptime!(0u32).runtime(),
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

#[derive(CubeType)]
struct Movers {
    seated: u32,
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
    fn of(group: &ActorView, parting: u32) -> Self {
        let crew = max(group.eligible_workers().extract(LOW_WORD), 1);
        let living = group.living_members().extract(LOW_WORD);
        let workers = select(parting > 0, min(parting, crew), crew);
        let people = portion(living, workers, crew);
        let unhoused = parting > 0 && group.code::<Parting>().is(Parting::Unhoused);
        let housed = min(group.housing_available().extract(LOW_WORD), living);
        let homes = portion(housed, people, living);
        Movers {
            seated: select(parting > 0 && leaves(group), 0, workers),
            workers,
            crew,
            people,
            living,
            debtors: select(unhoused, living - housed, living),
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
            Field::IncomeForecast => select(
                self.seated == 0 && self.workers < self.crew,
                zero(),
                self.share(amount, faults),
            ),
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
    let movers = Movers::of(group, forced(group));
    let leaving = movers.adults(group);
    let adults = group.young_adults().extract(LOW_WORD) + group.older_adults().extract(LOW_WORD);
    let officers = group.medical_officers().extract(LOW_WORD);
    settled(group) && forced(group) > 0 && leaving > 0 && leaving + officers < adults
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
fn leaves(group: &ActorView) -> bool {
    let reason = group.code::<Parting>();
    reason.is(Parting::Migrating) || reason.is(Parting::Crowded) || reason.is(Parting::Jobless)
}

#[cube]
fn optional(group: &ActorView) -> bool {
    let reason = group.code::<Parting>();
    reason.is(Parting::Poorest) || reason.is(Parting::Jobless) || reason.is(Parting::Organized)
}

#[cube]
fn forced(group: &ActorView) -> u32 {
    select(
        optional(group),
        0,
        group.parting_workers().extract(LOW_WORD),
    )
}

#[cube]
fn divides(group: &ActorView) -> bool {
    let movers = Movers::of(group, group.parting_workers().extract(LOW_WORD));
    let leaving = movers.adults(group);
    let adults = group.young_adults().extract(LOW_WORD) + group.older_adults().extract(LOW_WORD);
    optional(group) && !equal(group.parting_workers(), zero()) && leaving > 0 && leaving < adults
}

#[system(over = Actor)]
pub(crate) fn weigh_divisions(mut group: ActorRow, profiles: Profiles<Reading>, people: People) {
    let row = group.id().row();
    let household = profiles.at(Ref::beside(group.id())).kind().is_household();
    let free = equal(group.parting_workers(), zero())
        && settled(&group.view())
        && unencumbered(&group.view());
    let crew = group.eligible_workers().extract(LOW_WORD);
    if household && free && crew > 1 {
        let idle = jobless(&people.roster, &group.view());
        let poorer = Code::<Parting>::of(Parting::Poorest);
        let members = organized(&people.roster, &group.view());
        let all_but_rich = crew - crew / comptime!(RICHEST_SHARE);
        let best = people
            .division(row, poorer, crew / 2)
            .or(&people.division(row, poorer, all_but_rich))
            .or(&people.division(row, Code::<Parting>::of(Parting::Jobless), idle))
            .or(&people.division(row, Code::<Parting>::of(Parting::Organized), members));
        group.set_parting_workers(ticks(best.workers, 0));
        group.set_code(best.reason);
    }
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
    roster: Roster,
    mut control: Control,
) {
    let own = group.id().row() + 1;
    let source = group.splits_from().extract(LOW_WORD);
    let target = group.joins_group().extract(LOW_WORD);
    let host = select(source > 0, own, target) - 1;
    let giver = select(source > 0, source, own) - 1;
    let mut host = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(host)));
    let mut giver = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(giver)));
    let parting = giver.parting_workers().extract(LOW_WORD);
    let movers = Movers::of(
        &giver.view(),
        select(source > 0, parting, forced(&giver.view())),
    );
    transfer_crews(&roster, &mut giver, &mut host, &movers);
    let mut faults = KernelFaults::none();
    let mut left = wallets.open(&giver.view());
    let taken = left.share_leaving(
        movers.people,
        Code::<Leavers>::select(
            parts_with(&giver.view(), Parting::Unhoused)
                || parts_with(&giver.view(), Parting::Poorest),
            Code::<Leavers>::of(Leavers::Poorest),
            Code::<Leavers>::of(Leavers::Anybody),
        ),
        movers.share(giver.cash(), &mut faults),
    );
    let mut joined = wallets.open(&host.view());
    joined.welcome(&taken);
    receive_people(&mut host, &giver.view(), &movers, &mut faults);
    release_people(&mut giver, &movers, &mut faults);
    transfer_links(&roster, &mut giver, &mut host, &movers);
    wallets.share_hardship(
        giver.id().row(),
        host.id().row(),
        movers.people,
        movers.living,
    );
    host.set_cash(joined.cash());
    giver.set_cash(left.cash());
    wallets.close(&joined);
    wallets.close(&left);
    faults.record(&mut control.words);
}

#[cube]
fn transfer_crews(roster: &Roster, giver: &mut ActorRow, host: &mut ActorRow, movers: &Movers) {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => (),
        ComptimeOption::Some(crews) => {
            let from = Ref::<Crew>::new(giver.id().row());
            let to = Ref::<Crew>::new(host.id().row());
            let mut leaving = crews.claim(Unique::<Crew>::assume(from));
            let mut joining = crews.claim(Unique::<Crew>::assume(to));
            let everyone = giver.union_members().extract(LOW_WORD);
            let unattached = everyone - min(everyone, union_members(&leaving.view()));
            let others = host.union_members().extract(LOW_WORD);
            let before = union_members(&joining.view());
            let moving = part_of(unattached, movers.workers, movers.crew);
            if movers.workers < movers.crew && parts_with(&giver.view(), Parting::Organized) {
                share_organized(&mut leaving, &mut joining);
            } else {
                share_crews(&mut leaving, &mut joining, movers.seated, movers.crew);
            }
            let remaining = union_members(&leaving.view()) + unattached - moving;
            let arrived = union_members(&joining.view()) - before + moving;
            giver.set_union_members(ticks(remaining, 0));
            host.set_union_members(ticks(others + arrived, 0));
        }
    }
}

#[cube]
fn transfer_links(roster: &Roster, giver: &mut ActorRow, host: &mut ActorRow, movers: &Movers) {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => (),
        ComptimeOption::Some(crews) => {
            let from = Ref::<Crew>::new(giver.id().row());
            let to = Ref::<Crew>::new(host.id().row());
            let mut leaving = crews.claim(Unique::<Crew>::assume(from));
            let mut joining = crews.claim(Unique::<Crew>::assume(to));
            share_homes(&mut leaving, &mut joining, movers.homes);
            report_homes(giver, &leaving.view());
            report_homes(host, &joining.view());
            share_mills(&mut leaving, &mut joining, movers.people, movers.living);
            giver.set_miller(report_mill(&leaving.view()));
            host.set_miller(report_mill(&joining.view()));
        }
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
    if parts_with(giver, Parting::Unhoused) {
        host.set_landlord(zero());
        host.set_code(Code::<HousingState>::of(HousingState::Homeless));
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
