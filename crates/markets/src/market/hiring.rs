use crate::{
    employment::{Party, Seeker, working_conditions},
    households,
    settlement::labor::{Application, Applications},
    *,
};
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::{
    groups::GroupMembers,
    list::{List, Listed, Listing},
    operator::{Fare, Ladder, PriceOrder, Sharing, Supply, Trade, TradeBook, Want},
    play::Play,
    stream::StreamStore,
    system,
    system::{Config, Draw, Purpose, RowId},
    table,
    table::{At, Key, KeyCount, Link, Ref, TableName, Unique},
    tally::{Post, Sums, Tally},
    world::{TableStore, World as CoreWorld},
};
use bad_econ_domain::labor::UnionStanding;
use bad_econ_world::{
    crews::{Berth, Jobless, Roster, SEATS},
    crowds::{self, CrowdOf, Gathering, Standing},
    host::Control,
    labor::Workplace,
    tables::{Actor, ActorRow, ActorView, Actors, Crew, LaterActor, Seat},
    towns::HomeTowns,
    world::World,
};

const PAY_BITS: u32 = 20;
const HIGHEST_PAY: u32 = (1 << PAY_BITS) - 1;
const PAY_SCALE: u32 = 100;
const TURN_BITS: u32 = 8;
const LOTTERY_BITS: u32 = 16;
const USUAL_SHIFT_MINUTES: u32 = 600;

struct Loyalty;

impl Purpose for Loyalty {
    const NAME: &'static str = "loyalty";
}

#[derive(Clone, Copy)]
pub enum Gate {
    Open,
    Picketed,
}

impl Gate {
    const COUNT: usize = 2;
    const OPEN: u32 = 1 << Self::Open as u32;
    const EVERY: u32 = Self::OPEN | 1 << Self::Picketed as u32;
}

impl Key for Gate {
    const COUNT: KeyCount = KeyCount::Fixed(Self::COUNT as u32);
}

#[cube]
fn passable(
    config: &EconomyConfig,
    roster: &Roster,
    worker: &ActorView,
    draw: &Draw<Loyalty>,
) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(worker.id().row()));
            let jobless = Jobless::of(worker, &crew, households::team(config, worker));
            select(
                jobless.members_among(draw.word(0)),
                comptime!(Gate::OPEN),
                comptime!(Gate::EVERY),
            )
        }
        ComptimeOption::None => crosses(config, worker, draw),
    }
}

#[cube]
fn crosses(config: &EconomyConfig, worker: &ActorView, draw: &Draw<Loyalty>) -> u32 {
    match comptime!(config.labor) {
        LaborOrganization::Individual => u32::new(comptime!(i64::from(Gate::OPEN))),
        LaborOrganization::Unions => {
            let spokesman = draw.below(0, households::team(config, worker));
            select(
                worker.code::<UnionStanding>().is(UnionStanding::Working)
                    && spokesman >= worker.union_members().extract(LOW_WORD),
                comptime!(Gate::EVERY),
                comptime!(Gate::OPEN),
            )
        }
    }
}

#[cube]
fn gate(config: &EconomyConfig, firm: &ActorView, firms: u32) -> u32 {
    match comptime!(config.labor) {
        LaborOrganization::Individual => u32::new(comptime!(Gate::Open as i64)),
        LaborOrganization::Unions => select(
            Workplace::of(firm).picketed(firms),
            comptime!(Gate::Picketed as u32),
            comptime!(Gate::Open as u32),
        ),
    }
}

#[cube]
fn recruits(config: &EconomyConfig, firm: &ActorView, firms: u32) -> bool {
    match comptime!(config.labor) {
        LaborOrganization::Individual => true,
        LaborOrganization::Unions => !Workplace::of(firm).idled(firms),
    }
}

pub struct Team;

impl TableName for Team {
    const NAME: &'static str = "Team";
}

#[derive(CubeType)]
struct Lane {
    crowd: u32,
    gate: u32,
}

#[cube]
impl Lane {
    fn of(team: u32) -> Lane {
        Lane {
            crowd: team / comptime!(Gate::COUNT as u32),
            gate: team % comptime!(Gate::COUNT as u32),
        }
    }

    fn team(&self) -> u32 {
        self.crowd * comptime!(Gate::COUNT as u32) + self.gate
    }

    fn admits(&self, passes: u32) -> bool {
        passes & (1 << self.gate) != 0
    }
}

#[table]
pub struct Candidate {
    passes: u32,
    hands: u32,
    offered: Indexed<Gate, Link<LaterActor>>,
}

pub struct Jobseekers {
    stage: CoreWorld,
}

impl Jobseekers {
    pub fn gather(world: &World) -> Self {
        let crowds = crowds::gather(world, Gathering::ByLot);
        let device = &world.device;
        let candidates = TableStore::cleared::<Candidate>(device, crowds.members());
        let teams = TableStore::numbered::<Team>(device, crowds.count() * Gate::COUNT);
        Self {
            stage: world.beside(crowds.tables().into_iter().chain([candidates, teams])),
        }
    }

    pub fn stage(&self) -> &CoreWorld {
        &self.stage
    }
}

struct Hands;

impl Tally for Hands {
    type By = Team;
}

struct Seekers;
struct Vacancies;
struct Hires;

impl List for Seekers {
    type Row = Want;
}

impl List for Vacancies {
    type Row = Supply;
}

impl List for Hires {
    type Row = Trade;
}

pub fn offer_jobs(world: &World, day: &Play<'_>) -> Result<()> {
    let device = &world.device;
    let config = world.config();
    day.run(seek_work).run(list_seekers).run(list_vacancies);
    let seekers = day.list::<Seekers>();
    let hired = Ladder {
        levels: &config.towns.nationwide(),
        want_bits: LOTTERY_BITS,
        supply_bits: PAY_BITS + TURN_BITS,
        wants: Sharing::InTurn,
        supplies: Sharing::CheapestFirst,
        prices: PriceOrder::CheapestFirst,
        fare: Fare::new(config.commute_speed, config.search_radius),
    }
    .run(device, &seekers, &[&day.list::<Vacancies>()])?;
    let hires = TradeBook::listed(device, &hired.trades, seekers.capacity);
    match hires.capacity {
        0 => day.hand_over::<Applications>(StreamStore::vacant::<Application>(device)),
        _ => day
            .hand_over::<Hires>(hires)
            .run(share_jobs)
            .run(apply_for_jobs),
    };
    Ok(())
}

#[system(over = Candidate)]
fn seek_work(
    mut candidate: CandidateRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    crowds: CrowdOf,
    roster: Roster,
    mut control: Control,
    terms: Config<EconomyParameters>,
    draw: Draw<Loyalty>,
    mut hands: Post<Hands>,
) {
    let mut passes = 0u32;
    if profiles
        .at(Ref::beside(candidate.id()))
        .kind()
        .is_household()
    {
        let worker = actors.at(Ref::<Actor>::beside(candidate.id()));
        let seeker = Seeker::new(&config, &profiles, &actors);
        let hands = seeker.seekers(&roster, &worker, &terms.value, &mut control.words);
        if hands > 0 {
            passes = passable(&config, &roster, &worker, &draw);
            candidate.set_hands(hands);
        }
    }
    candidate.set_passes(passes);
    #[unroll]
    for gate in 0..Gate::COUNT as u32 {
        let lane = Lane {
            crowd: crowds.household(candidate.id().row()),
            gate,
        };
        candidate.set_offered(At::<Gate>::new(gate), Link::<LaterActor>::none());
        if lane.admits(passes) {
            hands.post(lane.team(), candidate.hands(), 0u32);
        }
    }
}

#[system(over = Team)]
fn list_seekers(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    towns: HomeTowns,
    crowds: GroupMembers<Standing>,
    hands: Sums<Hands>,
    terms: Config<EconomyParameters>,
    mut seekers: Listing<Seekers>,
) {
    let wanted = hands.first(id.row);
    if wanted > 0 {
        let lane = Lane::of(id.row);
        let leader = crowds.member(crowds.first(lane.crowd));
        let place = profiles.at(Ref::beside(leader)).location();
        seekers.list(Want {
            owner: id.row,
            home: towns.of(place),
            node: 0u32,
            rank: mix(lane.crowd ^ mix(terms.value.settlement_rotation))
                >> comptime!(u32::BITS - LOTTERY_BITS),
            access: 1 << lane.gate,
            limit: comptime!(u32::MAX / 2),
            rate: max(
                config.starting_wage * comptime!(PAY_SCALE * crate::policy::COMMUTE_LEGS)
                    / comptime!(USUAL_SHIFT_MINUTES),
                1,
            ),
            x: place.x,
            y: place.y,
            amount: ticks(wanted, 0),
            budget: ticks(0u32, comptime!(u32::MAX / 2)),
        });
    }
}

#[cube]
fn advertised_pay(config: &EconomyConfig, firm: &ActorView) -> u32 {
    let pay = firm.wage().extract(LOW_WORD) * comptime!(PAY_SCALE);
    match comptime!(config.home_production) {
        HomeProduction::Available => pay * working_conditions(firm) / 1000,
        HomeProduction::Unavailable => pay,
    }
}

#[system(over = LaterActor)]
fn list_vacancies(
    id: RowId,
    firm: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    towns: HomeTowns,
    terms: Config<EconomyParameters>,
    mut vacancies: Listing<Vacancies>,
) {
    let firm = firm.view();
    let slots = firm.slots().extract(LOW_WORD);
    let firms = profiles.at(Ref::beside(firm.id())).firms();
    if slots > 0 && recruits(&config, &firm, firms) {
        let pay = min(advertised_pay(&config, &firm), comptime!(HIGHEST_PAY));
        let asked = comptime!(HIGHEST_PAY) - pay;
        let place = profiles.at(Ref::beside(firm.id())).location();
        vacancies.list(Supply {
            owner: id.row,
            kind: gate(&config, &firm, firms),
            home: towns.of(place),
            node: 0u32,
            rank: asked << comptime!(TURN_BITS)
                | mix(firm.id().row() ^ mix(terms.value.settlement_rotation))
                    >> comptime!(u32::BITS - TURN_BITS),
            price: asked,
            x: place.x,
            y: place.y,
            amount: ticks(slots, 0),
        });
    }
}

#[system(over = Listed<Hires>)]
fn share_jobs(
    id: RowId,
    crowds: GroupMembers<Standing>,
    candidates: Candidates,
    hires: Listed<Hires>,
) {
    let hires = hires.trades();
    let mut row = id.row;
    if hires.leads(row) {
        let team = hires.trade(row).claim;
        let lane = Lane::of(team);
        let mut room = hires.trade(row).amount.extract(LOW_WORD);
        let mut placed = 0u32;
        for place in crowds.first(lane.crowd)..crowds.past(lane.crowd) {
            let seat = Ref::<Candidate>::beside(crowds.member(place));
            let candidate = candidates.at(seat);
            if lane.admits(candidate.passes()) {
                while hires.holds(row, team) && placed >= room {
                    row += 1;
                    if hires.holds(row, team) {
                        room += hires.trade(row).amount.extract(LOW_WORD);
                    }
                }
                if hires.holds(row, team) {
                    let employer = Ref::<LaterActor>::new(hires.trade(row).offer);
                    candidates
                        .claim(Unique::<Candidate>::assume(seat))
                        .set_offered(
                            At::<Gate>::new(lane.gate),
                            Link::<LaterActor>::some(employer),
                        );
                }
                placed += candidate.hands();
            }
        }
    }
}

#[system(over = Candidate)]
fn apply_for_jobs(
    candidate: CandidateRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    roster: Roster,
    mut control: Control,
    mut applications: Listing<Applications>,
) {
    let open = candidate.offered(At::<Gate>::new(comptime!(Gate::Open as u32)));
    let picketed = candidate.offered(At::<Gate>::new(comptime!(Gate::Picketed as u32)));
    if open.is_some() || picketed.is_some() {
        let seeker = Seeker::new(&config, &profiles, &actors);
        let worker = actors.at(Ref::<Actor>::beside(candidate.id()));
        let words = &mut control.words;
        let party = seeker.party(&roster, &worker, candidate.hands());
        let beyond = config.first_firm + picketed.target().row();
        let mut firm = select(
            open.is_some(),
            config.first_firm + open.target().row(),
            beyond,
        );
        if open.is_some() && picketed.is_some() {
            firm = preferred(&seeker, &worker, &party, firm, beyond, words);
        }
        let employer = incumbent(&roster, &worker);
        if employer > 0
            && actors
                .at(Ref::<Actor>::new(employer - 1))
                .slots()
                .extract(LOW_WORD)
                > 0
        {
            firm = preferred(&seeker, &worker, &party, employer - 1, firm, words);
        }
        let chosen = actors.at(Ref::<Actor>::new(firm));
        let offer = seeker.offer_to(&worker, &party, &chosen, words);
        let seat = reserve(&roster, candidate.id().row(), firm + 1, offer.wage);
        if offer.eligible && seat < comptime!(SEATS) {
            applications.list(offer.application(&config, &worker, &chosen, seat));
        }
    }
}

#[cube]
fn incumbent(roster: &Roster, worker: &ActorView) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::Some(_) => 0u32.runtime(),
        ComptimeOption::None => worker.job().extract(LOW_WORD),
    }
}

#[cube]
fn reserve(roster: &Roster, household: u32, employer: u32, wage: u32) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => 0u32.runtime(),
        ComptimeOption::Some(crews) => {
            let mut crew = crews.claim(Unique::<Crew>::assume(Ref::<Crew>::new(household)));
            let seat = Berth::newcomers(employer, 1).seat_in(&crew.view());
            if seat < comptime!(SEATS) {
                crew.set_employer(At::<Seat>::new(seat), employer);
                crew.set_wage(At::<Seat>::new(seat), wage);
            }
            seat
        }
    }
}

#[cube]
fn preferred(
    seeker: &Seeker<'_>,
    worker: &ActorView,
    party: &Party,
    employer: u32,
    newcomer: u32,
    control: &mut [u32],
) -> u32 {
    let current = seeker.offer_to(
        worker,
        party,
        &seeker.actors.at(Ref::<Actor>::new(employer)),
        control,
    );
    let rival = seeker.offer_to(
        worker,
        party,
        &seeker.actors.at(Ref::<Actor>::new(newcomer)),
        control,
    );
    let stays = current.eligible && !(rival.eligible && lt(current.score, rival.score));
    select(stays, employer, newcomer)
}
