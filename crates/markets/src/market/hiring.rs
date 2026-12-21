use crate::{
    employment::{LaborOffer, seeks_work, team},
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
    host::{Books, Control},
    tables::{Actor, LaterActor},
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
fn passable(ledger: &Ledger<'_>, worker: u32) -> u32 {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => u32::new(comptime!(i64::from(Gate::OPEN))),
        LaborOrganization::Unions => select(
            ledger
                .code::<UnionStanding>(worker)
                .is(UnionStanding::Unorganized),
            comptime!(Gate::EVERY),
            comptime!(Gate::OPEN),
        ),
    }
}

#[cube]
fn gate(ledger: &Ledger<'_>, firm: u32) -> u32 {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => u32::new(comptime!(Gate::Open as i64)),
        LaborOrganization::Unions => select(
            Workplace::at(ledger, firm).struck(),
            comptime!(Gate::Picketed as u32),
            comptime!(Gate::Open as u32),
        ),
    }
}

#[cube]
fn recruits(ledger: &Ledger<'_>, firm: u32) -> bool {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => true,
        LaborOrganization::Unions => !Workplace::at(ledger, firm).idled(),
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
    id: RowId,
    books: Books,
    mut control: Control,
    towns: HomeTowns,
    terms: Config<EconomyParameters>,
    mut seekers: Listing<Seekers>,
) {
    let worker = id.row;
    let economy = EconomyView::of(&books);
    if seeks_work(&economy, &mut control.words, &terms.value, worker) {
        let place = books.profiles.at(Ref::new(worker)).location();
        seekers.list(Want {
            owner: worker,
            home: towns.of(place),
            node: 0u32,
            rank: mix(worker ^ mix(terms.value.settlement_rotation))
                >> comptime!(u32::BITS - LOTTERY_BITS),
            access: passable(&economy.ledger, worker),
            limit: comptime!(u32::MAX / 2),
            rate: max(
                books.config.starting_wage * comptime!(PAY_SCALE * crate::policy::COMMUTE_LEGS)
                    / comptime!(USUAL_SHIFT_MINUTES),
                1,
            ),
            x: place.x,
            y: place.y,
            amount: ticks(team(&economy.ledger, worker), 0),
            budget: ticks(0u32, comptime!(u32::MAX / 2)),
        });
    }
}

#[cube]
fn advertised_pay(ledger: &Ledger<'_>, firm: u32) -> u32 {
    let pay = ledger.number(Field::Wage, firm) * comptime!(PAY_SCALE);
    match comptime!(ledger.config.home_production) {
        HomeProduction::Available => {
            let conditions = 500
                + ledger.number(Field::EquipmentCondition, firm) / 2
                + ledger.number(Field::SafetyProvision, firm) / 4;
            pay * conditions / 1000
        }
        HomeProduction::Unavailable => pay,
    }
}

#[system(over = LaterActor)]
fn list_vacancies(
    id: RowId,
    books: Books,
    towns: HomeTowns,
    terms: Config<EconomyParameters>,
    mut vacancies: Listing<Vacancies>,
) {
    let firm = books.later(id.row);
    let ledger = Ledger::new(&books.words, &books.config);
    let slots = ledger.number(Field::Slots, firm);
    if slots > 0 && recruits(&ledger, firm) {
        let pay = min(advertised_pay(&ledger, firm), comptime!(HIGHEST_PAY));
        let asked = comptime!(HIGHEST_PAY) - pay;
        let place = books.profiles.at(Ref::new(firm)).location();
        vacancies.list(Supply {
            owner: id.row,
            kind: gate(&ledger, firm),
            home: towns.of(place),
            node: 0u32,
            rank: asked << comptime!(TURN_BITS)
                | mix(firm ^ mix(terms.value.settlement_rotation))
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
    books: Books,
    mut control: Control,
    hires: Listed<Hires>,
    mut applications: Listing<Applications>,
) {
    let hires = hires.trades();
    if hires.leads(id.row) {
        let hire = hires.trade(id.row);
        let worker = hire.claim;
        let economy = EconomyView::of(&books);
        let newcomer = books.later(hire.offer);
        let employer = economy.ledger.number(Field::Job, worker);
        let firm = if employer > 0 && economy.ledger.number(Field::Slots, employer - 1) > 0 {
            preferred(&economy, &mut control.words, worker, employer - 1, newcomer)
        } else {
            newcomer
        };
        let offer = LaborOffer::new(&economy, &mut control.words, worker, firm);
        if offer.eligible {
            applications.list(offer.application(&books.config, worker, firm));
        }
    }
}

#[cube]
fn preferred(
    economy: &EconomyView<'_>,
    control: &mut [u32],
    worker: u32,
    employer: u32,
    newcomer: u32,
) -> u32 {
    let current = LaborOffer::new(economy, control, worker, employer);
    let rival = LaborOffer::new(economy, control, worker, newcomer);
    let stays = current.eligible && !(rival.eligible && lt(current.score, rival.score));
    select(stays, employer, newcomer)
}
