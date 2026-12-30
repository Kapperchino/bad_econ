use crate::kinds::{Kind, KindExpand};
use crate::tables::{
    Actor, ActorRow, ActorView, Actors, Crew, CrewMirror, CrewRow, CrewView, Crews, INLINE_SEATS,
    Profiles, Seat, crew,
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    storage::{
        codes::Code,
        layout::LOW_WORD,
        words::{narrowed, native, quotient, ticks},
    },
};
use bad_econ_core::{
    bundle,
    groups::picked,
    system,
    table::{At, ColumnMarker, Mirror, Reading, Ref, TableName},
    world::{TableStore, Version, World as CoreWorld},
};
use bad_econ_domain::{
    CREW_DUTIES, CREW_SEATS, CREW_WORDS, Field, HOME_SEATS, HOME_WORDS, MILL_SEATS, SEAT_WORDS,
    Scenario, State, labor::UnionStanding,
};
use cubecl::prelude::*;

pub const SEATS: u32 = CREW_SEATS as u32;
pub const SHARED_SEATS: u32 = SEATS - 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Staffing {
    Households,
    Crews,
}

impl Staffing {
    pub fn of(core: &CoreWorld) -> Self {
        match core.tables.contains_key(Crew::NAME) {
            true => Self::Crews,
            false => Self::Households,
        }
    }

    pub fn planned(scenario: &Scenario) -> Self {
        match scenario.crews(scenario.actors()) {
            0 => Self::Households,
            _ => Self::Crews,
        }
    }
}

#[bundle]
pub struct Roster {
    pub crews: ComptimeOption<Crews>,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Berth {
    pub employer: u32,
    pub workers: u32,
    pub days: u32,
    pub members: u32,
    pub standing: u32,
    pub grievance: u32,
    pub earnings: u32,
    pub spent: u32,
}

#[cube]
fn portion(amount: u32, part: u32, whole: u32) -> u32 {
    u32::cast_from(quotient(
        u64::cast_from(amount) * u64::cast_from(part),
        u64::cast_from(max(whole, 1)),
    ))
}

#[cube]
fn averaged(one: u32, workers: u32, other: u32, others: u32) -> u32 {
    let total = u64::cast_from(one) * u64::cast_from(workers)
        + u64::cast_from(other) * u64::cast_from(others);
    u32::cast_from(quotient(total, u64::cast_from(max(workers + others, 1))))
}

#[derive(CubeType)]
pub struct Jobless {
    people: u32,
    members: u32,
    grievance: u32,
    earnings: u32,
}

#[cube]
impl Jobless {
    pub fn of(group: &ActorView, crew: &CrewView, team: u32) -> Jobless {
        let mut earned = 0u64;
        for seat in 0..crew.seats() {
            let berth = Berth::at(crew, seat);
            earned += u64::cast_from(berth.earnings) * u64::cast_from(berth.workers);
        }
        let people = team - min(team, seated_workers(crew));
        let everyone = group.union_members().extract(LOW_WORD);
        let income = native(group.income_forecast());
        Jobless {
            people,
            members: min(everyone - min(everyone, union_members(crew)), people),
            grievance: group.grievance().extract(LOW_WORD),
            earnings: narrowed(quotient(
                income - min(income, earned),
                u64::cast_from(max(people, 1)),
            ))
            .extract(LOW_WORD),
        }
    }

    pub fn hire(&mut self, newcomers: u32, draw: u32) -> u32 {
        let hired = min(newcomers, self.people);
        let members = picked(draw, hired, self.members, self.people);
        self.people -= hired;
        self.members -= members;
        members
    }

    pub fn members_among(&self, draw: u32) -> bool {
        u32::cast_from(
            (u64::cast_from(draw) * u64::cast_from(max(self.people, 1)))
                >> comptime!(u32::BITS as u64),
        ) < self.members
    }
}

#[cube]
impl Berth {
    pub fn at(crew: &CrewView, seat: u32) -> Berth {
        let seat = At::<Seat>::new(seat);
        Berth {
            employer: crew.employer(seat),
            workers: crew.workers(seat),
            days: crew.days(seat),
            members: crew.members(seat),
            standing: crew.standing(seat),
            grievance: crew.grievance(seat),
            earnings: crew.earnings(seat),
            spent: crew.spent(seat),
        }
    }

    pub fn becoming(&self, employer: u32, members: u32, standing: u32) -> Berth {
        Berth {
            employer,
            workers: self.workers,
            days: select(employer > 0, self.days, 0),
            members,
            standing,
            grievance: self.grievance,
            earnings: self.earnings,
            spent: select(standing == self.standing, self.spent, 0),
        }
    }

    pub fn departing(&self, workers: u32, members: u32) -> Berth {
        Berth {
            employer: self.employer,
            workers: self.workers - workers,
            days: self.days,
            members: self.members - min(members, self.members),
            standing: self.standing,
            grievance: self.grievance,
            earnings: self.earnings,
            spent: self.spent,
        }
    }

    pub fn left_by(&self, workers: u32) -> Berth {
        self.without(&self.some(workers))
    }

    pub fn newcomers(employer: u32, workers: u32) -> Berth {
        Berth {
            employer,
            workers,
            days: 0u32,
            members: 0u32,
            standing: 0u32,
            grievance: 0u32,
            earnings: 0u32,
            spent: 0u32,
        }
    }

    pub fn joined_by(&self, jobless: &Jobless, newcomers: u32, members: u32) -> Berth {
        Berth {
            employer: self.employer,
            workers: self.workers + newcomers,
            days: self.days,
            members: self.members + members,
            standing: self.standing,
            grievance: averaged(self.grievance, self.workers, jobless.grievance, newcomers),
            earnings: averaged(self.earnings, self.workers, jobless.earnings, newcomers),
            spent: self.spent,
        }
    }

    pub fn settle(&self, crew: &mut CrewRow, seat: u32) {
        let seat = At::<Seat>::new(seat);
        let kept = select(self.workers > 0, 1u32, 0u32);
        crew.set_employer(seat, self.employer * kept);
        crew.set_workers(seat, self.workers);
        crew.set_days(seat, self.days * kept);
        crew.set_members(seat, self.members * kept);
        crew.set_standing(seat, self.standing * kept);
        crew.set_grievance(seat, self.grievance * kept);
        crew.set_earnings(seat, self.earnings * kept);
        crew.set_spent(seat, self.spent * kept);
    }

    fn matches(&self, other: &Berth) -> bool {
        self.workers > 0
            && self.employer == other.employer
            && self.standing == other.standing
            && self.days == other.days
    }

    pub fn seat_in(&self, crew: &CrewView) -> u32 {
        let none = comptime!(SEATS).runtime();
        let mut own = none;
        let mut free = none;
        let limit = crew.seats();
        for seat in 0..limit {
            let held = Berth::at(crew, seat);
            own = select(own == none && held.matches(self), seat, own);
            let pending = crew.fresh(At::<Seat>::new(seat));
            free = select(
                free == none && held.workers == 0 && pending == 0,
                seat,
                free,
            );
        }
        select(own == none, min(free, limit), own)
    }

    fn some(&self, workers: u32) -> Berth {
        Berth {
            employer: self.employer,
            workers,
            days: self.days,
            members: picked(
                mix(self.employer ^ mix(self.workers ^ mix(self.members))),
                min(workers, self.workers),
                min(self.members, self.workers),
                self.workers,
            ),
            standing: self.standing,
            grievance: self.grievance,
            earnings: self.earnings,
            spent: self.spent,
        }
    }

    fn organized(&self) -> Berth {
        let members = min(self.members, self.workers);
        Berth {
            employer: self.employer,
            workers: members,
            days: self.days,
            members,
            standing: self.standing,
            grievance: self.grievance,
            earnings: self.earnings,
            spent: self.spent,
        }
    }

    fn without(&self, others: &Berth) -> Berth {
        Berth {
            employer: self.employer,
            workers: self.workers - others.workers,
            days: self.days,
            members: self.members - others.members,
            standing: self.standing,
            grievance: self.grievance,
            earnings: self.earnings,
            spent: self.spent,
        }
    }

    pub fn join(&self, crew: &mut CrewRow) {
        let mut seat = comptime!(SEATS).runtime();
        if self.workers > 0 {
            seat = self.seat_in(&crew.view());
        }
        if seat < comptime!(SEATS) {
            let held = Berth::at(&crew.view(), seat);
            Berth {
                employer: self.employer,
                workers: held.workers + self.workers,
                days: self.days,
                members: held.members + self.members,
                standing: self.standing,
                grievance: averaged(held.grievance, held.workers, self.grievance, self.workers),
                earnings: averaged(held.earnings, held.workers, self.earnings, self.workers),
                spent: averaged(held.spent, held.workers, self.spent, self.workers),
            }
            .settle(crew, seat);
        }
    }
}

#[cube]
pub fn main_job(crew: &CrewView) -> Berth {
    let mut main = Berth::newcomers(0, 0);
    for seat in 0..crew.seats() {
        let berth = Berth::at(crew, seat);
        let larger = berth.employer > 0 && berth.workers > main.workers;
        main.employer = select(larger, berth.employer, main.employer);
        main.days = select(larger, berth.days, main.days);
        main.standing = select(larger, berth.standing, main.standing);
        main.workers = select(larger, berth.workers, main.workers);
    }
    main
}

#[cube]
pub fn report_job(worker: &mut ActorRow, crew: &CrewView) {
    let main = main_job(crew);
    worker.set_job(ticks(main.employer, 0));
    worker.set_job_days_remaining(ticks(main.days, 0));
    worker.set_code(Code::<UnionStanding>::load(main.standing));
}

#[cube]
pub fn union_members(crew: &CrewView) -> u32 {
    let mut members = 0u32;
    for seat in 0..crew.seats() {
        members += Berth::at(crew, seat).members;
    }
    members
}

#[cube]
pub fn organized_workers(crew: &CrewView) -> u32 {
    let mut workers = 0u32;
    for seat in 0..crew.seats() {
        workers += Berth::at(crew, seat).organized().workers;
    }
    workers
}

#[cube]
pub fn mostly_organized(crew: &CrewView) -> bool {
    let organized = organized_workers(crew);
    organized > seated_workers(crew) - organized
}

#[cube]
pub fn seats_taken(crew: &CrewView) -> u32 {
    let mut taken = 0u32;
    for seat in 0..crew.seats() {
        taken += select(Berth::at(crew, seat).workers > 0, 1u32, 0u32);
    }
    taken
}

#[cube]
pub fn seated_workers(crew: &CrewView) -> u32 {
    let mut workers = 0u32;
    for seat in 0..crew.seats() {
        workers += Berth::at(crew, seat).workers;
    }
    workers
}

#[cube]
pub fn part_of(amount: u32, part: u32, whole: u32) -> u32 {
    portion(amount, min(part, whole), whole)
}

#[cube]
pub fn seats_wanted(host: &CrewView, guest: &CrewView) -> u32 {
    let mut wanted = 0u32;
    let host_seats = host.seats();
    for seat in 0..max(host_seats, guest.seats()) {
        let arriving = Berth::at(guest, seat);
        wanted += select(Berth::at(host, seat).workers > 0, 1u32, 0u32);
        if arriving.workers > 0 {
            let mut met = 0u32;
            for other in 0..host_seats {
                met += select(Berth::at(host, other).matches(&arriving), 1u32, 0u32);
            }
            wanted += select(met == 0, 1u32, 0u32);
        }
    }
    wanted
}

#[cube]
pub fn trim_crews(crew: &mut CrewRow, team: u32, union: u32) {
    let present = seated_workers(&crew.view());
    let mut surplus = present - min(present, team);
    let limit = crew.view().seats();
    let mut organized = 0u32;
    let mut turn = 0u32;
    while turn < limit || (surplus > 0 && turn < 2 * limit) {
        let seat = select(turn < limit, turn, turn - limit);
        let berth = Berth::at(&crew.view(), seat);
        let hired = min(crew.hired(At::<Seat>::new(seat)), berth.workers);
        let spared = select(turn < limit, hired, 0);
        let gone = min(surplus, berth.workers - spared);
        surplus -= gone;
        let kept = berth.left_by(gone);
        let members = select(kept.workers > 0, kept.members, 0);
        organized = organized - select(turn < limit, 0u32, berth.members) + members;
        kept.settle(crew, seat);
        turn += 1;
    }
    let mut excess = organized - min(organized, union);
    let mut seat = 0u32;
    while excess > 0 && seat < limit {
        let at = At::<Seat>::new(seat);
        let members = crew.members(at);
        let gone = min(excess, members);
        excess -= gone;
        crew.set_members(at, members - gone);
        seat += 1;
    }
}

#[system(over = Crew)]
pub fn settle_crews(mut crew: CrewRow, actors: Actors, profiles: Profiles<Reading>) {
    let group = actors.at(Ref::<Actor>::new(crew.id().row()));
    if profiles.at(Ref::beside(group.id())).kind().is_household() {
        trim_crews(
            &mut crew,
            group.eligible_workers().extract(LOW_WORD),
            group.union_members().extract(LOW_WORD),
        );
    }
}

#[cube]
pub fn share_crews(giver: &mut CrewRow, host: &mut CrewRow, movers: u32, team: u32) {
    let mut seen = 0u32;
    for seat in 0..giver.view().seats() {
        let held = Berth::at(&giver.view(), seat);
        let leaving = portion(seen + held.workers, movers, team) - portion(seen, movers, team);
        seen += held.workers;
        let moving = held.some(leaving);
        moving.join(host);
        held.without(&moving).settle(giver, seat);
    }
}

#[cube]
pub fn share_organized(giver: &mut CrewRow, host: &mut CrewRow) {
    for seat in 0..giver.view().seats() {
        let held = Berth::at(&giver.view(), seat);
        let moving = held.organized();
        moving.join(host);
        held.without(&moving).settle(giver, seat);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Post {
    employer: u32,
    workers: u32,
    days: u32,
    members: u32,
    standing: u32,
    grievance: u32,
    earnings: u32,
    spent: u32,
}

impl Post {
    fn opening(state: &State, group: usize) -> Self {
        let word = |field| state.get(field, group) as u32;
        match word(Field::Job) {
            0 => Self::default(),
            employer => Self {
                employer,
                workers: word(Field::EligibleWorkers),
                days: word(Field::JobDaysRemaining),
                members: word(Field::UnionMembers),
                standing: word(Field::UnionStanding),
                grievance: word(Field::Grievance),
                earnings: word(Field::IncomeForecast) / word(Field::EligibleWorkers).max(1),
                spent: 0,
            },
        }
    }

    fn saved(words: &[u32]) -> Self {
        Self {
            employer: words[0],
            workers: words[1],
            days: words[2],
            members: words[3],
            standing: words[4],
            grievance: words[5],
            earnings: words[6],
            spent: words[7],
        }
    }

    fn words(self) -> [u32; SEAT_WORDS] {
        [
            self.employer,
            self.workers,
            self.days,
            self.members,
            self.standing,
            self.grievance,
            self.earnings,
            self.spent,
        ]
    }

    fn write(self, table: &mut CrewMirror, group: usize, seat: usize) {
        table.set_employer(group, seat, self.employer);
        table.set_workers(group, seat, self.workers);
        table.set_days(group, seat, self.days);
        table.set_members(group, seat, self.members);
        table.set_standing(group, seat, self.standing);
        table.set_grievance(group, seat, self.grievance);
        table.set_earnings(group, seat, self.earnings);
        table.set_spent(group, seat, self.spent);
    }

    fn read(table: &CrewMirror, group: usize, seat: usize) -> Self {
        Self {
            employer: table.employer(group, seat),
            workers: table.workers(group, seat),
            days: table.days(group, seat),
            members: table.members(group, seat),
            standing: table.standing(group, seat),
            grievance: table.grievance(group, seat),
            earnings: table.earnings(group, seat),
            spent: table.spent(group, seat),
        }
    }
}

fn links(state: &State, group: usize, fields: [Field; 2], saved: &[u32]) -> Vec<[u32; 2]> {
    let [firm, people] = fields.map(|field| state.get(field, group) as u32);
    let unsaved = state.actors.kind(group).is_household() && saved.iter().all(|&word| word == 0);
    match unsaved && firm > 0 && people > 0 {
        true => vec![[firm, people]],
        false => saved
            .chunks_exact(HOME_WORDS)
            .map(|link| [link[0], link[1]])
            .collect(),
    }
}

fn open_homes(table: &mut CrewMirror, state: &State, group: usize, saved: &[u32]) {
    links(
        state,
        group,
        [Field::Landlord, Field::HousingAvailable],
        saved,
    )
    .into_iter()
    .enumerate()
    .for_each(|(seat, [landlord, homes])| {
        table.set_landlord(group, seat, landlord);
        table.set_homes(group, seat, homes);
    });
}

fn open_mills(table: &mut CrewMirror, state: &State, group: usize, saved: &[u32]) {
    links(state, group, [Field::Miller, Field::LivingMembers], saved)
        .into_iter()
        .enumerate()
        .for_each(|(seat, [mill, farmers])| {
            table.set_mill(group, seat, mill);
            table.set_farmers(group, seat, farmers);
        });
}

fn restore(table: &mut CrewMirror, state: &State, group: usize, words: &[u32]) {
    let (seats, rest) = words.split_at(CREW_SEATS * SEAT_WORDS);
    let (duties, links) = rest.split_at(CREW_DUTIES);
    let (homes, mills) = links.split_at(HOME_SEATS * HOME_WORDS);
    seats
        .chunks_exact(SEAT_WORDS)
        .enumerate()
        .filter(|(_, words)| words.iter().any(|&word| word != 0))
        .for_each(|(seat, words)| Post::saved(words).write(table, group, seat));
    table.set_railway(group, duties[0]);
    table.set_crossing(group, duties[1]);
    open_homes(table, state, group, homes);
    open_mills(table, state, group, mills);
}

pub(crate) fn open(core: &mut CoreWorld, scenario: &Scenario, state: &State, saved: &[u32]) {
    let groups = scenario.population_rows();
    let aligned = crate::world::household_rows(state.actors.len(), state.actors.firms(), groups);
    match (Staffing::planned(scenario), saved.is_empty()) {
        (Staffing::Households, _) => (),
        (Staffing::Crews, true) => {
            let opening = TableStore::written::<Crew, CrewMirror>(&core.device, aligned, |table| {
                (0..groups).for_each(|group| {
                    Post::opening(state, group).write(table, group, 0);
                    open_homes(table, state, group, &[]);
                    open_mills(table, state, group, &[]);
                });
            });
            core.keep(opening);
        }
        (Staffing::Crews, false) => {
            let occupied = saved
                .chunks_exact(CREW_WORDS)
                .rposition(|words| words.iter().any(|&word| word != 0))
                .map_or(0, |last| last + 1);
            let rows = occupied.max(aligned);
            let records = saved.chunks_exact(CREW_WORDS).take(rows);
            let extra = INLINE_SEATS * SEAT_WORDS..CREW_SEATS * SEAT_WORDS;
            let overflow = records
                .clone()
                .any(|words| words[extra.clone()].iter().any(|&word| word != 0));
            match overflow {
                false => {
                    let opening =
                        TableStore::written::<Crew, CrewMirror>(&core.device, rows, |table| {
                            records
                                .enumerate()
                                .for_each(|(group, words)| restore(table, state, group, words));
                        });
                    core.keep(opening);
                }
                true => {
                    core.keep(TableStore::cleared::<Crew>(&core.device, rows));
                    core.fill::<Crew>(|table, group| {
                        let start = group * CREW_WORDS;
                        if let Some(words) = saved.get(start..start + CREW_WORDS) {
                            restore(table, state, group, words);
                        }
                    });
                }
            }
        }
    }
}

pub fn history(core: &CoreWorld, version: Version) -> Result<Vec<u32>> {
    match core.tables.get(Crew::NAME) {
        None => Ok(Vec::new()),
        Some(_) => {
            let columns = [
                crew::employer::ID,
                crew::workers::ID,
                crew::days::ID,
                crew::members::ID,
                crew::standing::ID,
                crew::grievance::ID,
                crew::earnings::ID,
                crew::spent::ID,
                crew::railway::ID,
                crew::crossing::ID,
                crew::landlord::ID,
                crew::homes::ID,
                crew::mill::ID,
                crew::farmers::ID,
            ];
            let mut read = core.read_columns(version, &columns)?;
            let mirror = Mirror::from(read.table::<Crew>());
            let rows = mirror.rows;
            let table = CrewMirror::from(mirror);
            let mut words = (0..rows)
                .flat_map(|group| {
                    let table = &table;
                    let seats = (0..CREW_SEATS)
                        .flat_map(move |seat| Post::read(table, group, seat).words());
                    let homes = (0..HOME_SEATS).flat_map(move |seat| {
                        [table.landlord(group, seat), table.homes(group, seat)]
                    });
                    let mills = (0..MILL_SEATS).flat_map(move |seat| {
                        [table.mill(group, seat), table.farmers(group, seat)]
                    });
                    seats
                        .chain([table.railway(group), table.crossing(group)])
                        .chain(homes)
                        .chain(mills)
                })
                .collect::<Vec<_>>();
            debug_assert_eq!(words.len(), rows * CREW_WORDS);
            words.resize(core.table(Actor::NAME).rows * CREW_WORDS, 0);
            Ok(words)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        configuration::Configured,
        world::{Opening, World},
    };
    use bad_econ_compute::{Device, testing::device};
    use bad_econ_core::{parameters, system, system::RowId, table::Ref, world::WorldBuilder};
    use bad_econ_domain::{Detail, Economy, Experiment, GroupTarget};
    use std::collections::BTreeMap;

    fn crews_of(device: &Device, people: GroupTarget, saved: &[u32]) -> Result<(State, Vec<u32>)> {
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(people),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        let kept = state.clone();
        state.crews = saved.to_vec();
        let opening = Opening {
            config: Configured::new(device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state,
        };
        let world = World::new(device, opening)?;
        if saved.is_empty() && people != GroupTarget::EACH {
            assert_eq!(world.rows::<Crew>(), world.scenario.population_rows());
        }
        Ok((kept, history(&world, Version::Live)?))
    }

    const TEAM: u32 = 1_000;

    #[system(over = Crew)]
    fn move_some(id: RowId, crews: Crews, share: Share) {
        if id.row.is_multiple_of(2) {
            let mut giver = crews.claim_at(Ref::<Crew>::new(id.row));
            let mut host = crews.claim_at(Ref::<Crew>::new(id.row + 1));
            if seats_wanted(&host.view(), &giver.view()) <= comptime!(SEATS) {
                share_crews(&mut giver, &mut host, share.movers, comptime!(TEAM));
            }
        }
    }

    #[parameters]
    struct Share {
        movers: u32,
    }

    type Staff = BTreeMap<(usize, u32, u32, u32), (u32, u32)>;

    fn staff(table: &CrewMirror, rows: usize) -> Staff {
        (0..rows)
            .flat_map(|group| (0..CREW_SEATS).map(move |seat| (group, seat)))
            .map(|(group, seat)| (group / 2, Post::read(table, group, seat)))
            .filter(|(_, post)| post.workers > 0)
            .fold(Staff::new(), |mut staff, (pair, post)| {
                let held = staff
                    .entry((pair, post.employer, post.standing, post.days))
                    .or_default();
                held.0 += post.workers;
                held.1 += post.members;
                staff
            })
    }

    #[system(over = Crew)]
    fn extend_and_trim(mut crew: CrewRow) {
        let start = crew.view().seats();
        crew.set_away(start);
        let mut extra = Berth::newcomers(99, 2);
        extra.members = 2;
        extra.join(&mut crew);
        crew.set_hired(At::<Seat>::new(comptime!(INLINE_SEATS as u32)), 2u32);
        trim_crews(&mut crew, 3u32, 1u32);
        crew.set_crossing(crew.view().seats());
    }

    #[test]
    fn a_full_inline_crew_adds_an_extra_contract_before_trimming_hired_workers_on_gpu() -> Result<()>
    {
        let mut builder = WorldBuilder::default();
        builder.table::<Crew>().rows::<Crew>(1);
        let mut world = builder.build(device(64)?, 42)?;
        world.fill::<Crew>(|table, row| {
            (0..INLINE_SEATS).for_each(|seat| {
                table.set_workers(row, seat, 2);
                table.set_members(row, seat, 2);
                table.set_hired(row, seat, 2);
                table.set_employer(row, seat, seat as u32 + 1);
            });
        });
        world.play().run(extend_and_trim);
        world.check()?;
        let table = world.read::<Crew>()?;
        assert_eq!(table.away(0), INLINE_SEATS as u32);
        assert_eq!(table.crossing(0), SEATS);
        assert_eq!(table.workers(0, INLINE_SEATS - 1), 1);
        assert_eq!(table.members(0, INLINE_SEATS - 1), 0);
        assert_eq!(table.employer(0, INLINE_SEATS), 99);
        assert_eq!(table.workers(0, INLINE_SEATS), 2);
        assert_eq!(table.members(0, INLINE_SEATS), 1);
        Ok(())
    }

    #[system(over = Crew)]
    fn hire_extra(mut crew: CrewRow) {
        let row = crew.id().row();
        let seat = comptime!(SEATS - 1);
        Berth::newcomers(row + 1, row + 2).settle(&mut crew, seat);
        crew.set_pay(
            At::<Seat>::new(seat),
            bad_econ_compute::storage::words::ticks(row, 1),
        );
    }

    #[test]
    fn extra_contracts_grow_replay_and_reset_daily_pay_on_gpu() -> Result<()> {
        use bad_econ_core::{table::Table, world::Rewound};
        let rows = 1024;
        let mut builder = WorldBuilder::default();
        builder.table::<Crew>().rows::<Crew>(rows);
        let mut world = builder.build(device(64)?, 42)?;
        let dense = Crew::schema().logical(&Default::default()).row_words() * rows;
        assert!(world.table_words(Crew::NAME) < dense / 2);
        world.save()?;
        world.play().run(hire_extra);
        assert!(
            world
                .check()
                .unwrap_err()
                .to_string()
                .contains("SeatsExhausted")
        );
        assert_eq!(world.rewind()?, Rewound::Roomier);
        world.play().run(hire_extra);
        world.check()?;
        let active = world.read::<Crew>()?;
        world.save()?;
        world.reset();
        let reset = world.read::<Crew>()?;
        let archived = world.read_at::<Crew>(Version::Audited)?;
        let seat = CREW_SEATS - 1;
        for row in 0..rows {
            assert_eq!(active.workers(row, seat), row as u32 + 2);
            assert_eq!(active.pay(row, seat), (1u64 << 32) + row as u64);
            assert_eq!(archived.pay(row, seat), active.pay(row, seat));
            assert_eq!(reset.pay(row, seat), 0);
            assert_eq!(reset.workers(row, seat), active.workers(row, seat));
            assert_eq!(reset.employer(row, seat), row as u32 + 1);
            assert_eq!(reset.workers(row, 0), 0);
        }
        world.check()
    }

    #[test]
    fn groups_split_and_merge_without_losing_a_worker_on_gpu() -> Result<()> {
        let rows = 400;
        let mut builder = WorldBuilder::default();
        builder.table::<Crew>().rows::<Crew>(rows);
        let mut world = builder.build(device(64)?, 42)?;
        world.fill::<Crew>(|table, group| {
            (0..group % 7).for_each(|seat| {
                let workers = (group * 13 + seat * 29) as u32 % 90 + 1;
                Post {
                    employer: (group / 2 * 3 + seat * (1 + group % 2)) as u32 % 11 + 1,
                    workers,
                    days: seat as u32 + 1,
                    members: workers / (1 + seat as u32),
                    standing: (seat % 2) as u32,
                    grievance: seat as u32 * 100,
                    earnings: seat as u32 * 1_000,
                    spent: seat as u32 * 10,
                }
                .write(table, group, seat);
            });
        });
        let before = staff(&world.read::<Crew>()?, rows);
        [0, 1, 333, TEAM]
            .into_iter()
            .try_for_each(|movers| -> Result<()> {
                world.play().tune(Share { movers }).run(move_some);
                world.check()?;
                assert_eq!(
                    staff(&world.read::<Crew>()?, rows),
                    before,
                    "{movers} moved"
                );
                Ok(())
            })?;
        let table = world.read::<Crew>()?;
        let emptied = (0..rows)
            .step_by(2)
            .filter(|&group| (0..CREW_SEATS).all(|seat| table.workers(group, seat) == 0))
            .count();
        assert!(emptied > rows / 4, "only {emptied} groups moved out");
        Ok(())
    }

    #[test]
    fn groups_open_with_their_job_in_the_first_seat_and_keep_saved_crews_on_gpu() -> Result<()> {
        let device = device(64)?;
        let groups = GroupTarget::at_least_one(50);
        let (state, crews) = crews_of(&device, groups, &[])?;
        assert_eq!(crews.len(), state.actors.len() * CREW_WORDS);
        crews
            .chunks_exact(CREW_WORDS)
            .enumerate()
            .filter(|(group, _)| state.actors.kind(*group).is_household())
            .for_each(|(group, posts)| {
                assert_eq!(Post::saved(posts), Post::opening(&state, group));
                let (seats, links) = posts.split_at(CREW_SEATS * SEAT_WORDS);
                let mills = links.split_at(CREW_DUTIES + HOME_SEATS * HOME_WORDS).1;
                let miller = state.get(Field::Miller, group) as u32;
                assert!(seats[SEAT_WORDS..].iter().all(|word| *word == 0));
                assert_eq!(mills[0], miller);
            });
        assert_eq!(crews_of(&device, groups, &crews)?.1, crews);
        let numbered = (1..=crews.len() as u32).collect::<Vec<_>>();
        assert_eq!(crews_of(&device, groups, &numbered)?.1, numbered);
        assert!(crews_of(&device, GroupTarget::EACH, &[])?.1.is_empty());
        Ok(())
    }
}
