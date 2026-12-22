use crate::{
    employment::Seeker,
    households,
    settlement::labor::{Application, Applications},
    *,
};
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::{Fare, Ladder, PriceOrder, Sharing, Supply, Trade, TradeBook, Want},
    play::Play,
    stream::StreamStore,
    system,
    system::{Config, RowId},
};
use bad_econ_domain::labor::UnionStanding;
use bad_econ_world::{
    host::Control,
    labor::Workplace,
    tables::{Actor, ActorRow, ActorView, Actors, LaterActor},
    towns::HomeTowns,
    world::World,
};

const PAY_BITS: u32 = 20;
const HIGHEST_PAY: u32 = (1 << PAY_BITS) - 1;
const PAY_SCALE: u32 = 100;
const TURN_BITS: u32 = 8;
const LOTTERY_BITS: u32 = 16;
const USUAL_SHIFT_MINUTES: u32 = 600;

#[derive(Clone, Copy)]
enum Gate {
    Open,
    Picketed,
}

impl Gate {
    const OPEN: u32 = 1 << Self::Open as u32;
    const EVERY: u32 = Self::OPEN | 1 << Self::Picketed as u32;
}

#[cube]
fn passable(config: &EconomyConfig, worker: &ActorView) -> u32 {
    match comptime!(config.labor) {
        LaborOrganization::Individual => u32::new(comptime!(i64::from(Gate::OPEN))),
        LaborOrganization::Unions => select(
            worker
                .code::<UnionStanding>()
                .is(UnionStanding::Unorganized),
            comptime!(Gate::EVERY),
            comptime!(Gate::OPEN),
        ),
    }
}

#[cube]
fn gate(config: &EconomyConfig, firm: &ActorView) -> u32 {
    match comptime!(config.labor) {
        LaborOrganization::Individual => u32::new(comptime!(Gate::Open as i64)),
        LaborOrganization::Unions => select(
            Workplace::of(firm).struck(),
            comptime!(Gate::Picketed as u32),
            comptime!(Gate::Open as u32),
        ),
    }
}

#[cube]
fn recruits(config: &EconomyConfig, firm: &ActorView) -> bool {
    match comptime!(config.labor) {
        LaborOrganization::Individual => true,
        LaborOrganization::Unions => !Workplace::of(firm).idled(),
    }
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
    day.run(list_seekers).run(list_vacancies);
    let seekers = day.list::<Seekers>();
    let hired = Ladder {
        levels: &config.towns.nationwide(),
        want_bits: LOTTERY_BITS,
        supply_bits: PAY_BITS + TURN_BITS,
        wants: Sharing::InTurn,
        supplies: Sharing::CheapestFirst,
        prices: PriceOrder::CheapestFirst,
        fare: Fare {
            speed: config.commute_speed,
            reach: config.search_radius,
        },
    }
    .run(device, &seekers, &[&day.list::<Vacancies>()])?;
    let hires = TradeBook::listed(device, &hired.trades, seekers.capacity);
    match hires.capacity {
        0 => day.hand_over::<Applications>(StreamStore::vacant::<Application>(device)),
        _ => day.hand_over::<Hires>(hires).run(apply_for_jobs),
    };
    Ok(())
}

#[system(over = Actor)]
fn list_seekers(
    worker: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    towns: HomeTowns,
    terms: Config<EconomyParameters>,
    mut seekers: Listing<Seekers>,
) {
    let seeker = Seeker::new(&config, &profiles, &actors);
    let view = worker.view();
    if seeker.seeks_work(&view, &terms.value, &mut control.words) {
        let row = view.id().row();
        let place = profiles.at(Ref::beside(view.id())).location();
        seekers.list(Want {
            owner: row,
            home: towns.of(place),
            node: 0u32,
            rank: mix(row ^ mix(terms.value.settlement_rotation))
                >> comptime!(u32::BITS - LOTTERY_BITS),
            access: passable(&config, &view),
            limit: comptime!(u32::MAX / 2),
            rate: max(
                config.starting_wage * comptime!(PAY_SCALE * crate::policy::COMMUTE_LEGS)
                    / comptime!(USUAL_SHIFT_MINUTES),
                1,
            ),
            x: place.x,
            y: place.y,
            amount: ticks(households::team(&config, &view), 0),
            budget: ticks(0u32, comptime!(u32::MAX / 2)),
        });
    }
}

#[cube]
fn advertised_pay(config: &EconomyConfig, firm: &ActorView) -> u32 {
    let pay = firm.wage().extract(LOW_WORD) * comptime!(PAY_SCALE);
    match comptime!(config.home_production) {
        HomeProduction::Available => {
            let conditions = 500
                + firm.equipment_condition().extract(LOW_WORD) / 2
                + firm.safety_provision().extract(LOW_WORD) / 4;
            pay * conditions / 1000
        }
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
    if slots > 0 && recruits(&config, &firm) {
        let pay = min(advertised_pay(&config, &firm), comptime!(HIGHEST_PAY));
        let asked = comptime!(HIGHEST_PAY) - pay;
        let place = profiles.at(Ref::beside(firm.id())).location();
        vacancies.list(Supply {
            owner: id.row,
            kind: gate(&config, &firm),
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
fn apply_for_jobs(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    hires: Listed<Hires>,
    mut applications: Listing<Applications>,
) {
    let hires = hires.trades();
    if hires.leads(id.row) {
        let hire = hires.trade(id.row);
        let seeker = Seeker::new(&config, &profiles, &actors);
        let worker = actors.at(Ref::<Actor>::new(hire.claim));
        let newcomer = config.first_firm + hire.offer;
        let employer = worker.job().extract(LOW_WORD);
        let firm = if employer > 0
            && actors
                .at(Ref::<Actor>::new(employer - 1))
                .slots()
                .extract(LOW_WORD)
                > 0
        {
            preferred(&seeker, &worker, employer - 1, newcomer, &mut control.words)
        } else {
            newcomer
        };
        let chosen = actors.at(Ref::<Actor>::new(firm));
        let offer = seeker.offer(&worker, &chosen, &mut control.words);
        if offer.eligible {
            applications.list(offer.application(&config, &worker, &chosen));
        }
    }
}

#[cube]
fn preferred(
    seeker: &Seeker<'_>,
    worker: &ActorView,
    employer: u32,
    newcomer: u32,
    control: &mut [u32],
) -> u32 {
    let current = seeker.offer(
        worker,
        &seeker.actors.at(Ref::<Actor>::new(employer)),
        control,
    );
    let rival = seeker.offer(
        worker,
        &seeker.actors.at(Ref::<Actor>::new(newcomer)),
        control,
    );
    let stays = current.eligible && !(rival.eligible && lt(current.score, rival.score));
    select(stays, employer, newcomer)
}
