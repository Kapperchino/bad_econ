use crate::{
    Simulation,
    registry::MigrationRegistry,
    runtime::{RuntimeState, day},
};
use anyhow::{Result, anyhow};
use bad_econ_compute::testing::device;
use bad_econ_core::{
    fault::{FaultId, Faults},
    schedule::HostStage,
    system,
    system::RowId,
    table::{Mirror, TableName},
};
use bad_econ_demography::tables::Resident;
use bad_econ_domain::{
    CohortSizes, Economy, Experiment, Field, ObservationSnapshot, PerMille, Phase, Scenario, State,
    finance::{BankIdentity, BankSeed, FinanceConfig},
};
use bad_econ_economy::{
    prelude::*,
    subsystem::{Placed, Slot},
};
use bad_econ_enterprise::{
    companies::Site,
    management::{OwnedFirm, Owner},
};
use bad_econ_world::{
    host::{Books, InvalidCoordinate},
    tables::{
        Actor, Broker, Carter, Contact, Dealer, Firm, GoodPrice, GrainFarm, Landlord, LaterActor,
        MarketTerm, Nation, Portfolio, Profile, Region, Residence, Tenant,
    },
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

#[system(over = Nation)]
fn raise_alarm(nation: RowId, mut faults: Faults) {
    faults.raise(
        comptime!(FaultId::of::<InvalidCoordinate>()),
        nation.row == 0,
    );
}

#[system(over = Actor)]
fn spoil_books(actor: RowId, mut books: Books) {
    let mut ledger = Ledger::new(&books.words, &books.config);
    ledger.set(Field::Cash, actor.row, ticks(actor.row, 7));
    ledger.set(Field::Wage, actor.row, ticks(3, actor.row));
}

#[derive(Clone, Copy, Debug)]
enum Trouble {
    Fault(Phase),
    LateFault(Phase),
    Refusal(Phase),
}

impl Trouble {
    fn every() -> impl Iterator<Item = Self> {
        let late = Phase::ALL
            .into_iter()
            .filter(|&phase| phase != Phase::Audit)
            .map(Self::LateFault);
        Phase::ALL
            .into_iter()
            .flat_map(|phase| [Self::Fault(phase), Self::Refusal(phase)])
            .chain(late)
    }

    fn faults(self, phase: Phase, slot: Slot) -> bool {
        match self {
            Self::Fault(due) => due == phase && slot == Slot::Open,
            Self::LateFault(due) => due == phase && slot == Slot::Close,
            Self::Refusal(_) => false,
        }
    }

    fn refuses(self, phase: Phase) -> bool {
        matches!(self, Self::Refusal(due) if due == phase)
    }
}

type Due = Arc<Mutex<Option<Trouble>>>;

fn trouble(due: &Due) -> Option<Trouble> {
    *due.lock().expect("trouble")
}

fn expecting(simulation: &mut Simulation) -> Result<Due> {
    let due = Due::default();
    let mut schedule = day::stages(&simulation.world.scenario);
    Phase::ALL.into_iter().for_each(|phase| {
        [Slot::Open, Slot::Close].into_iter().for_each(|slot| {
            let fault = due.clone();
            schedule
                .stage(
                    "spoil_day",
                    HostStage::open(move |simulation: &mut Simulation| {
                        let play = simulation.world.play();
                        match trouble(&fault).filter(|trouble| trouble.faults(phase, slot)) {
                            Some(Trouble::Fault(_)) => {
                                play.run(spoil_books).run(raise_alarm);
                            }
                            Some(Trouble::LateFault(_)) => {
                                play.run(raise_alarm);
                            }
                            Some(Trouble::Refusal(_)) | None => {}
                        }
                        Ok(())
                    }),
                )
                .within(phase, slot);
        });
        let refusal = due.clone();
        schedule
            .stage(
                "refuse_day",
                HostStage::open(move |_: &mut Simulation| {
                    trouble(&refusal)
                        .filter(|trouble| trouble.refuses(phase))
                        .map_or(Ok(()), |trouble| Err(anyhow!("{trouble:?}")))
                }),
            )
            .within(phase, Slot::Close);
    });
    simulation.schedule = schedule.compile(&simulation.world).map(Arc::new)?;
    Ok(due)
}

#[derive(Debug, PartialEq)]
struct Boundary {
    state: State,
    audited: State,
    snapshot: ObservationSnapshot,
    next_phase: Phase,
    stride: u32,
    rental_businesses: u32,
    brokers: Vec<u32>,
    rows: BTreeMap<&'static str, usize>,
    rolls: BTreeMap<&'static str, Mirror>,
}

impl Boundary {
    const HELD: [&'static str; 20] = [
        Actor::NAME,
        Broker::NAME,
        Carter::NAME,
        Contact::NAME,
        Dealer::NAME,
        Firm::NAME,
        GoodPrice::NAME,
        GrainFarm::NAME,
        Landlord::NAME,
        LaterActor::NAME,
        MarketTerm::NAME,
        OwnedFirm::NAME,
        Owner::NAME,
        Portfolio::NAME,
        Profile::NAME,
        Region::NAME,
        Resident::NAME,
        Residence::NAME,
        Site::NAME,
        Tenant::NAME,
    ];

    fn of(simulation: &mut Simulation) -> Result<Self> {
        let state = simulation.download()?;
        assert!(simulation.migrations == MigrationRegistry::new(&state));
        let audited = simulation.checkpoint()?.restore()?.state;
        let world = &simulation.world;
        let config = world.config();
        let held = Self::HELD
            .into_iter()
            .filter(|name| *name != Residence::NAME);
        Ok(Self {
            snapshot: simulation.snapshot.clone(),
            next_phase: world.clock.next_phase,
            stride: config.state_stride,
            rental_businesses: config.rental_businesses,
            brokers: config.broker_directory.actors.to_vec(),
            rows: world
                .tables
                .values()
                .map(|table| (table.schema.name, table.rows))
                .collect(),
            rolls: held
                .map(|name| Ok((name, world.table(name).download(&world.device)?)))
                .collect::<Result<_>>()?,
            state,
            audited,
        })
    }
}

#[derive(Debug, Default, PartialEq)]
struct Events {
    firms: usize,
    births: usize,
    moves: usize,
    transfers: usize,
}

impl Events {
    fn between(before: &State, after: &State) -> Self {
        let rows = before.actors.len();
        let moved = |&row: &usize| before.actors.position(row) != after.actors.position(row);
        let sold = before.ownership.iter().zip(&after.ownership);
        Self {
            firms: after.actors.firms() - before.actors.firms(),
            births: after.people.len() - before.people.len(),
            moves: (0..rows).filter(moved).count(),
            transfers: sold.filter(|(before, after)| before != after).count(),
        }
    }

    fn with(self, more: Self) -> Self {
        Self {
            firms: self.firms + more.firms,
            births: self.births + more.births,
            moves: self.moves + more.moves,
            transfers: self.transfers + more.transfers,
        }
    }
}

fn troubled_days(scenario: &Scenario, quiet: usize, days: usize) -> Result<Events> {
    let mut steady = Simulation::new(scenario.clone(), device(64)?)?;
    (0..quiet).try_for_each(|_| steady.advance())?;
    let mut shaken = Simulation::from_checkpoint(steady.checkpoint()?, device(64)?)?;
    (0..days).try_fold(Events::default(), |events, day| {
        let due = expecting(&mut shaken)?;
        let before = Boundary::of(&mut shaken)?;
        Trouble::every().try_for_each(|trouble| {
            *due.lock().expect("trouble") = Some(trouble);
            let last_audited_day = before.state.day;
            assert!(shaken.advance().is_err(), "day {day}, {trouble:?}");
            assert!(
                matches!(shaken.status, RuntimeState::Fault { last_audited_day: at, .. } if at == last_audited_day),
                "day {day}, {trouble:?}: {:?}",
                shaken.status
            );
            assert!(
                Boundary::of(&mut shaken)? == before,
                "day {day}, {trouble:?}"
            );
            shaken.status = RuntimeState::Paused;
            anyhow::Ok(())
        })?;
        *due.lock().expect("trouble") = None;
        steady.advance()?;
        shaken.advance()?;
        let state = steady.download()?;
        assert!(shaken.download()? == state, "day {day}");
        assert_eq!(shaken.snapshot, steady.snapshot, "day {day}");
        Ok(events.with(Events::between(&before.state, &state)))
    })
}

fn people(finance: Option<FinanceConfig>) -> Result<Scenario> {
    let mut config = Scenario::industrial(600, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.demography.annual_births_per_million_fertile_women = 1_000_000;
    config.entrepreneurship.interested_per_mille = PerMille::WHOLE;
    config.household_cash = 1_000_000;
    config.finance = finance;
    Scenario::new(config)
}

#[test]
fn a_fault_in_any_phase_leaves_a_busy_day_of_people_untouched_on_gpu() -> Result<()> {
    let events = troubled_days(&people(None)?, 3, 4)?;
    let Events {
        firms,
        births,
        moves,
        transfers,
    } = events;
    assert!(firms > 0 && births > 0 && moves > 0 && transfers > 0);
    Ok(())
}

#[test]
fn a_fault_in_any_phase_leaves_a_rebuilt_registry_with_a_bank_untouched_on_gpu() -> Result<()> {
    let bank = BankSeed {
        identity: BankIdentity(1_000_000),
        reserves: 100,
        minimum_capital: 100,
        risk_weight: 1000,
    };
    let scenario = people(Some(FinanceConfig {
        banks: vec![bank],
        loans: Vec::new(),
        support: None,
    }))?;
    assert!(troubled_days(&scenario, 1, 2)?.firms > 0);
    Ok(())
}

#[test]
fn a_fault_in_any_phase_leaves_cohorts_on_the_move_untouched_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        6_000,
        CohortSizes::default(),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    assert!(troubled_days(&scenario, 3, 3)?.moves > 0);
    Ok(())
}

#[test]
fn a_fault_in_any_phase_leaves_railways_and_institutions_untouched_on_gpu() -> Result<()> {
    [
        include_str!("../../../../scenarios/railway.json"),
        include_str!("../../../../scenarios/institutions.json"),
    ]
    .into_iter()
    .try_for_each(|config| {
        troubled_days(&Scenario::new(serde_json::from_str(config)?)?, 2, 2).map(drop)
    })
}
