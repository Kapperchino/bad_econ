use crate::{
    Simulation,
    registry::MigrationRegistry,
    runtime::{RuntimeState, day},
};
use anyhow::{Context, Result, anyhow};
use bad_econ_compute::testing::device;
use bad_econ_core::{
    fault::{FaultId, Faults},
    schedule::HostStage,
    system,
    system::RowId,
    table::{Mirror, TableName},
    world::{Event, Lens, Outcome, Rewound},
};
use bad_econ_demography::tables::Resident;
use bad_econ_domain::{
    Economy, Experiment, GroupTarget, ObservationSnapshot, PerMille, Phase, Scenario, State,
    finance::{BankIdentity, BankSeed, FinanceConfig},
};
use bad_econ_economy::{
    prelude::*,
    subsystem::{Placed, Slot, phase_name},
};
use bad_econ_enterprise::{
    companies::Site,
    management::{OwnedFirm, Owner},
};
use bad_econ_world::posting::tax;
use bad_econ_world::{
    host::InvalidCoordinate,
    tables::{
        Actor, ActorRow, Broker, Carter, Contact, Dealer, Firm, GoodPrice, GrainFarm, Landlord,
        LaterActor, MarketTerm, Nation, Portfolio, Profile, Region, Residence, Tenant,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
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
fn spoil_books(mut row: ActorRow) {
    let actor = row.id().row();
    let amount = minimum(row.cash(), ticks(actor, 7));
    tax(&mut row, amount);
    row.set_wage(ticks(3, actor));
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
    stride: usize,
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
        let parts = world
            .tables
            .values()
            .flat_map(|table| table.schema.parts.iter().map(|part| part.name))
            .collect::<BTreeSet<_>>();
        let held = Self::HELD
            .into_iter()
            .filter(|name| *name != Residence::NAME);
        Ok(Self {
            snapshot: simulation.snapshot.clone(),
            next_phase: world.clock.next_phase,
            stride: world.table(Actor::NAME).stride,
            rental_businesses: config.rental_businesses,
            brokers: config.broker_directory.actors.to_vec(),
            rows: world
                .tables
                .values()
                .filter(|table| !parts.contains(table.schema.name))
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
fn no_fault_goes_unnoticed_while_households_move_and_found_firms_on_gpu() -> Result<()> {
    let bank = BankSeed {
        identity: BankIdentity(1_000_000),
        reserves: 100,
        minimum_capital: 100,
        risk_weight: 1000,
    };
    let mut simulation = Simulation::new(
        people(Some(FinanceConfig {
            banks: vec![bank],
            loans: Vec::new(),
            support: None,
        }))?,
        device(64)?,
    )?;
    let recording = simulation.record(Lens::default().faults(), 8)?;
    assert_eq!(recording.outcome, Outcome::Finished);
    assert!(recording.unnoticed().is_empty(), "{recording}");
    Ok(())
}

#[test]
fn a_failed_day_is_replayed_to_find_what_raised_its_fault_on_gpu() -> Result<()> {
    let mut simulation = Simulation::new(people(None)?, device(64)?)?;
    simulation.advance().context("initial day")?;
    let due = expecting(&mut simulation)?;
    *due.lock().expect("trouble") = Some(Trouble::Fault(Phase::Commitment));
    assert!(simulation.advance().is_err());
    let before = Boundary::of(&mut simulation).context("after rollback")?;
    let recording = simulation.investigate().context("fault investigation")?;
    assert!(Boundary::of(&mut simulation).context("after investigation")? == before);
    assert!(matches!(simulation.status, RuntimeState::Fault { .. }));
    let culprit = recording.culprit().expect("a culprit");
    assert_eq!(culprit.stage.as_deref(), Some("spoil_day"));
    assert_eq!(
        culprit.phase.as_deref(),
        Some(phase_name(Phase::Commitment))
    );
    let Event::Raised {
        by,
        fault,
        witnesses: Some(witnesses),
    } = &culprit.event
    else {
        panic!("{culprit}");
    };
    assert_eq!(
        (by.system.as_str(), fault.as_str()),
        ("raise_alarm", "InvalidCoordinate")
    );
    assert_eq!(
        (witnesses.rows_of.as_str(), witnesses.first),
        (Nation::NAME, 0)
    );
    *due.lock().expect("trouble") = None;
    let mended = simulation.record(Lens::default().contents(), 1)?;
    assert_eq!(mended.outcome, Outcome::Finished);
    Ok(())
}

#[test]
fn a_fault_in_any_phase_leaves_a_busy_day_of_people_untouched_on_gpu() -> Result<()> {
    let events = troubled_days(&people(None)?, 3, 2)?;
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
    assert!(troubled_days(&scenario, 4, 1)?.firms > 0);
    Ok(())
}

#[test]
fn a_fault_in_any_phase_leaves_cohorts_on_the_move_untouched_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        6_000,
        GroupTarget::usual(6_000),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    assert!(troubled_days(&scenario, 3, 1)?.moves > 0);
    Ok(())
}

#[system(over = Actor)]
fn open_accounts(mut row: ActorRow) {
    row.add_slots(ticks(1, 0));
}

#[system(over = Actor)]
fn close_accounts(mut row: ActorRow) {
    let slots = row.slots();
    row.set_slots(minus(slots, ticks(1, 0)));
}

#[system(over = Actor)]
fn swell_wages(mut row: ActorRow) {
    row.add_wage(ticks(0, 1));
}

#[system(over = Actor)]
fn settle_wages(mut row: ActorRow) {
    let wage = row.wage();
    row.set_wage(minus(wage, ticks(0, 1)));
}

fn strained_days(strain: fn(&Simulation), room: fn(&Simulation) -> usize) -> Result<()> {
    let scenario = Scenario::for_people(
        6_000,
        GroupTarget::usual(6_000),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut steady = Simulation::new(scenario.clone(), device(64)?)?;
    steady.advance()?;
    let state = steady.download()?;
    Phase::ALL.into_iter().try_for_each(|phase| {
        let mut strained = Simulation::new(scenario.clone(), device(64)?)?;
        let mut schedule = day::stages(&strained.world.scenario);
        schedule
            .stage(
                "strain_day",
                HostStage::open(move |simulation: &mut Simulation| {
                    strain(simulation);
                    Ok(())
                }),
            )
            .within(phase, Slot::Open);
        strained.schedule = schedule.compile(&strained.world).map(Arc::new)?;
        let opening = room(&strained);
        strained.advance()?;
        assert!(room(&strained) > opening, "{phase:?}");
        assert!(strained.status == RuntimeState::Running, "{phase:?}");
        assert!(strained.download()? == state, "{phase:?}");
        assert_eq!(strained.snapshot, steady.snapshot, "{phase:?}");
        Ok(())
    })
}

fn crowd_part(simulation: &Simulation) {
    let play = simulation.world.play();
    play.run(open_accounts).run(close_accounts);
}

fn swell_column(simulation: &Simulation) {
    let play = simulation.world.play();
    play.run(swell_wages).run(settle_wages);
}

#[test]
fn a_day_that_outgrows_a_part_is_replayed_with_more_room_on_gpu() -> Result<()> {
    strained_days(crowd_part, |simulation| {
        simulation.world.table("Actor::Business").rows
    })
}

#[test]
fn a_day_that_outgrows_a_column_is_replayed_with_wider_values_on_gpu() -> Result<()> {
    strained_days(swell_column, |simulation| {
        simulation.world.table(Actor::NAME).layout.row_words()
    })
}

#[test]
fn a_rebuilt_registry_that_runs_out_of_room_is_replayed_on_gpu() -> Result<()> {
    let mut steady = Simulation::new(people(None)?, device(64)?)?;
    steady.advance()?;
    let state = steady.download()?;
    let checkpoint = steady.checkpoint()?;
    steady.advance()?;
    let strains: [fn(&Simulation); 2] = [crowd_part, swell_column];
    strains.into_iter().try_for_each(|strain| {
        let mut strained = Simulation::from_checkpoint(checkpoint.clone(), device(64)?)?;
        let rebuilt = Simulation::from_state(
            strained.world.scenario.clone(),
            state.clone(),
            strained.world.device.clone(),
        )?;
        let before = std::mem::replace(&mut strained, rebuilt);
        strained.previous = Some(Box::new(before));
        strain(&strained);
        assert_eq!(strained.rewind()?, Rewound::Roomier);
        assert!(strained.download()? == state);
        strained.advance()?;
        assert!(strained.download()? == steady.download()?);
        assert_eq!(strained.snapshot, steady.snapshot);
        Ok(())
    })
}

#[test]
fn a_fault_in_any_phase_leaves_railways_and_institutions_untouched_on_gpu() -> Result<()> {
    [
        include_str!("../../../../scenarios/railway.json"),
        include_str!("../../../../scenarios/institutions.json"),
    ]
    .into_iter()
    .try_for_each(|config| {
        troubled_days(&Scenario::new(serde_json::from_str(config)?)?, 2, 1).map(drop)
    })
}
