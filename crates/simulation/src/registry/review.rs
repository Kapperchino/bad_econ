use super::{ProfileChanges, RegistrySource, holdings};
use crate::{Simulation, World};
use anyhow::Result;
use bad_econ_compute::gpu::ledger::Scope;
use bad_econ_compute::storage::{layout::LOW_WORD, words::ticks};
use bad_econ_core::{
    list::{List, ListMany},
    operator::TickPatch,
    record,
    stream::Record,
    system, table,
    table::{At, ColumnMarker, Reading, Ref, TableName},
    world::{TableStore, Version},
};
use bad_econ_domain::{Field, FirmLink, FirmLinks, LinkCell, Mergers, State};
use bad_econ_world::{
    chapters,
    commerce::portfolios,
    configuration::EconomyConfig,
    crews::{SEATS, main_job},
    ledger::LedgerMap,
    millers::{ROUNDS, report_mill},
    tables::{
        Actor, ActorRow, Actors, Crew, CrewRow, Crews, Grinder, LedgerCell, Profile, Seat, crew,
    },
};
use cubecl::prelude::*;
use std::sync::Arc;

#[table]
pub struct ReviewedSite {
    changed: u32,
}

#[record]
pub struct Connection {
    household: u32,
    slot: u32,
    firm: u32,
    people: u32,
}

struct Connections;

impl List for Connections {
    type Row = Connection;
}

const SHOP: u32 = SEATS + ROUNDS;
const EMPLOYER: u32 = SHOP + 1;
const INVESTMENT: u32 = EMPLOYER + 1;

#[cube]
fn connected(
    sites: &ReviewedSites<Reading>,
    links: &mut ListMany<Connections>,
    household: u32,
    slot: u32,
    firm: u32,
    people: u32,
) {
    if sites.at(Ref::<ReviewedSite>::new(firm)).changed() > 0 {
        links.list(Connection {
            household,
            slot,
            firm,
            people,
        });
    }
}

#[system(over = Crew)]
fn find_connections(
    crew: CrewRow,
    actors: Actors,
    sites: ReviewedSites<Reading>,
    mut links: ListMany<Connections>,
) {
    let row = crew.id().row();
    let home = actors.at(Ref::<Actor>::new(row));
    for slot in 0..comptime!(SEATS) {
        let seat = At::<Seat>::new(slot);
        connected(
            &sites,
            &mut links,
            row,
            slot,
            crew.employer(seat),
            crew.workers(seat),
        );
    }
    for slot in 0..comptime!(ROUNDS) {
        let grinder = At::<Grinder>::new(slot);
        connected(
            &sites,
            &mut links,
            row,
            comptime!(SEATS) + slot,
            crew.mill(grinder),
            crew.farmers(grinder),
        );
    }
    let people = max(home.living_members().extract(LOW_WORD), 1);
    connected(
        &sites,
        &mut links,
        row,
        comptime!(SHOP),
        home.bread_shop().extract(LOW_WORD),
        people,
    );
    connected(
        &sites,
        &mut links,
        row,
        comptime!(EMPLOYER),
        home.employer().extract(LOW_WORD),
        people,
    );
    connected(
        &sites,
        &mut links,
        row,
        comptime!(INVESTMENT),
        home.investment_firm().extract(LOW_WORD),
        people,
    );
}

#[system(over = Actor)]
fn report_connections(mut home: ActorRow, crews: Crews, config: EconomyConfig) {
    let row = home.id().row();
    if row < config.first_firm {
        let crew = crews.at(Ref::<Crew>::new(row));
        let main = main_job(&crew);
        home.set_job(ticks(main.employer, 0));
        home.set_job_days_remaining(ticks(main.days, 0));
        home.set_miller(report_mill(&crew));
    }
}

fn connections(world: &World, mergers: &Mergers<'_>) -> Result<FirmLinks> {
    let marks = TableStore::written::<ReviewedSite, ReviewedSiteMirror>(
        &world.device,
        world.metadata.actors.len() + 1,
        |table| {
            mergers
                .link_sources()
                .for_each(|site| table.set_changed(site + 1, 1))
        },
    );
    let view = world.beside([marks]);
    let listed = view.play().list_many::<Connections>(find_connections)?;
    let words = world.device.read(&listed.records())?;
    let mut links = FirmLinks::default();
    for index in 0..listed.capacity {
        let record = Connection::decode(&words, listed.capacity, index);
        let row = record.household as usize;
        let link = |cell| FirmLink {
            cell,
            firm: record.firm,
            people: record.people.into(),
        };
        match record.slot {
            SHOP => links
                .shops
                .push(link(LinkCell::Value(Field::BreadShop, row))),
            EMPLOYER => links
                .fixed
                .push(link(LinkCell::Value(Field::Employer, row))),
            INVESTMENT => links
                .fixed
                .push(link(LinkCell::Value(Field::InvestmentFirm, row))),
            slot if slot < SEATS => links.jobs.push(link(LinkCell::Job {
                row,
                seat: slot as usize,
            })),
            slot => links.mills.push(link(LinkCell::Mill {
                row,
                seat: (slot - SEATS) as usize,
            })),
        }
    }
    Ok(links)
}

fn amendment(link: FirmLink) -> TickPatch {
    let value = link.firm.into();
    match link.cell {
        LinkCell::Job { row, seat } => TickPatch {
            column: crew::employer::ID,
            row: row as u32,
            key: seat as u32,
            value,
        },
        LinkCell::Mill { row, seat } => TickPatch {
            column: crew::mill::ID,
            row: row as u32,
            key: seat as u32,
            value,
        },
        LinkCell::Value(field, row) => {
            let LedgerCell { column, key } = LedgerCell::of(field);
            TickPatch {
                column,
                row: row as u32,
                key,
                value,
            }
        }
    }
}

fn read_firms(world: &World, ledger: &LedgerMap<'_>) -> Result<State> {
    Ok(State {
        day: world.clock.day,
        legislation: world.config().legislation,
        values: ledger.review_values(world, world.scenario.population_rows())?,
        chapters: chapters::history(world, &world.scenario, Version::Live)?,
        commercial_history: portfolios::history(world, Version::Live)?,
        ..State::clone(&world.metadata)
    })
}

pub(super) fn apply(simulation: &mut Simulation) -> Result<()> {
    let world = &simulation.world;
    let meter = world.device.meter.clone();
    let ledger = LedgerMap::of(world, Version::Live)?;
    let state = meter.within(
        Scope::Step,
        || "read_firms".into(),
        || read_firms(world, &ledger),
    )?;
    let mergers = meter.within(
        Scope::Step,
        || "find_mergers".into(),
        || Mergers::of(&world.scenario, &state),
    );
    match mergers.is_empty() {
        true => Ok(()),
        false => {
            let sites = mergers.sites();
            let held = meter.within(
                Scope::Step,
                || "read_sites".into(),
                || ledger.site_values(world, &sites),
            )?;
            let mut balances = held.clone();
            let links = meter.within(
                Scope::Step,
                || "read_connections".into(),
                || connections(world, &mergers),
            )?;
            let next = meter.within(
                Scope::Step,
                || "settle_firms".into(),
                || mergers.settle_sites(&mut balances),
            );
            let patches = meter.within(
                Scope::Step,
                || "prepare_firm_changes".into(),
                || {
                    let mut patches = ledger.site_changes(&sites, &held, &balances);
                    let first_link = patches.len();
                    patches.extend(mergers.changed_links(links).map(amendment));
                    patches[first_link..].sort_unstable_by_key(|patch| patch.column);
                    patches
                },
            );
            meter
                .within(
                    Scope::Step,
                    || "commit_firm_changes".into(),
                    || commit(simulation, next, sites, &patches),
                )
                .or_else(|error| {
                    simulation.rewind()?;
                    Err(error)
                })
        }
    }
}

fn commit(
    simulation: &mut Simulation,
    mut next: State,
    sites: Vec<usize>,
    patches: &[TickPatch],
) -> Result<()> {
    let world = &mut simulation.world;
    let device = &world.device;
    let previous = &world.metadata.actors;
    let configured =
        world
            .config()
            .updated_for_registry(device, &world.scenario, previous, &next, &sites, &[]);
    let profiles = RegistrySource::of(world)
        .revision(
            world.table(Profile::NAME),
            ProfileChanges {
                previous,
                current: &next.actors,
                rows: sites,
            },
        )
        .run(device);
    let holdings = holdings(device, &next.actors, &next.companies, &next.ownership)?;
    let chapters = chapters::opening(device, &world.scenario, &next, &next.chapters);
    let accounts = portfolios::accounts(device, world.config(), &next.commercial_history);
    next.values = Default::default();
    next.chapters = Vec::new();
    next.commercial_history = Vec::new();
    world.amend(patches)?;
    world.play().run(report_connections);
    world.reconfigure(configured);
    world.adopt(holdings.into_iter().chain([profiles]));
    accounts
        .into_iter()
        .chain(chapters)
        .for_each(|table| world.keep(table));
    world.metadata = Arc::new(next);
    let snapshot = simulation.observe()?;
    simulation.save()?;
    simulation.snapshot = snapshot;
    Ok(())
}
