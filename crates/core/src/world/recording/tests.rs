use super::{Author, Difference, Entry, Event, Recording, Watch, Witnesses};
use crate::{
    fault::{Fault, FaultId, Faults},
    prelude::*,
};
use anyhow::Result;
use bad_econ_compute::testing::device;

pub struct Overdrawn;

impl Fault for Overdrawn {}

pub struct Money;

impl Quantity for Money {
    const NAME: &'static str = "money";
}

#[states]
pub enum Standing {
    Good,
    Poor,
}

#[table]
pub struct Purse {
    #[policy(Conserved<Money>)]
    #[underflow(Overdrawn)]
    coins: u64,
    #[policy(Reset<Daily>)]
    #[policy(Consumes<Money>)]
    spent: u64,
    standing: Standing,
    visits: u32,
    owner: Ref<Owner>,
}

#[table]
pub struct Owner {
    age: u32,
}

#[parameters]
pub struct Leak {
    day: u32,
    coins: u32,
}

#[system(over = Purse)]
fn pay(mut purse: PurseRow) {
    purse.sub_coins(1u64);
    purse.add_spent(1u64);
}

#[system(over = Purse)]
fn visit(mut purse: PurseRow) {
    purse.add_visits(1);
}

#[system(over = Purse)]
fn judge(mut purse: PurseRow) {
    if purse.coins() < 3 {
        purse.set_standing(Standing::Poor);
    }
}

#[system(over = Purse)]
fn leak(mut purse: PurseRow, drip: Leak, clock: Clock) {
    if clock.day() == drip.day && purse.id().row() == 5 {
        purse.add_coins(u64::cast_from(drip.coins));
    }
}

#[system(over = Owner)]
fn grow_old(mut owner: OwnerRow, mut faults: Faults) {
    owner.add_age(1);
    faults.raise(comptime!(FaultId::of::<Overdrawn>()), owner.age() > 1000);
}

const PURSES: usize = 300;
const POOREST: usize = 170;

fn coins(row: usize) -> u64 {
    match row {
        POOREST => 4,
        171..180 => 4,
        _ => 1000,
    }
}

fn town(leaking: Leak) -> Result<World> {
    let mut builder = WorldBuilder::default();
    builder
        .parameters(leaking)
        .populate::<Purse>(PURSES, |purses, row| {
            purses.set_coins(row, coins(row));
            purses.set_owner(row, (row % 7) as u32);
        })
        .populate::<Owner>(7, |owners, row| owners.set_age(row, 20))
        .step(pay)
        .step(visit)
        .step(judge)
        .step(leak)
        .step(grow_old);
    let mut world = builder.build(device(64)?, 9)?;
    world.open()?;
    Ok(world)
}

const TIGHT: Leak = Leak {
    day: u32::MAX,
    coins: 0,
};

fn leaking(day: u32) -> Leak {
    Leak { day, coins: 2 }
}

fn days(world: &mut World, days: u32) -> Result<()> {
    world.run(days).map(drop)
}

#[test]
fn a_recording_names_the_rule_and_the_row_that_raised_a_fault_on_gpu() -> Result<()> {
    let mut world = town(TIGHT)?;
    let error = days(&mut world, 60).unwrap_err().to_string();
    assert_eq!(error, "day 4 raised Overdrawn");
    let lens = Lens::default().faults();
    let recording = Recording::of(&mut world, lens, |world| days(world, 1))?;
    assert_eq!(world.moment.day, 4);
    let culprit = recording.culprit().expect("a culprit");
    assert_eq!(culprit.day, 4);
    assert!(
        culprit
            .stage
            .as_deref()
            .is_some_and(|stage| stage.contains("pay"))
    );
    let Event::Raised {
        fault,
        witnesses: Some(witnesses),
        ..
    } = &culprit.event
    else {
        panic!("{culprit}");
    };
    let Witnesses {
        locations,
        systems,
        rows_of,
        first,
        count,
        cells,
    } = witnesses;
    assert_eq!(fault, "Overdrawn");
    assert_eq!(systems, &["pay"]);
    assert!(locations[0].contains("recording/tests.rs"));
    assert_eq!(
        (rows_of.as_str(), *first, *count),
        ("Purse", POOREST as u32, 10)
    );
    assert_eq!(cells["spent"], "1");
    let told = recording.to_string();
    assert!(
        told.contains("raised Overdrawn, in pay, at Purse row 170 first, 10 times in all"),
        "{told}"
    );
    Ok(())
}

#[test]
fn a_watched_cell_tells_every_change_and_who_made_it_on_gpu() -> Result<()> {
    let mut world = town(TIGHT)?;
    let lens = Lens::default()
        .watching(Watch::cell::<purse::standing>(POOREST))
        .watching("Purse::spent@3".parse()?);
    let recording = Recording::of(&mut world, lens, |world| days(world, 3))?;
    let changes = recording
        .entries
        .iter()
        .filter_map(|entry| match &entry.event {
            Event::Changed {
                by,
                cell,
                before,
                after,
            } => Some((
                entry.day,
                by.system.contains("pay") || by.system.contains("judge"),
                cell.as_str(),
                before.clone()?,
                after.clone()?,
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    let spent = |day, paid, before: &str, after: &str| {
        (
            day,
            paid,
            "Purse::spent@3",
            before.to_string(),
            after.to_string(),
        )
    };
    let judged = (
        1,
        true,
        "Purse::standing@170",
        "Good".to_string(),
        "Poor".to_string(),
    );
    assert_eq!(
        changes,
        [
            spent(0, true, "0", "1"),
            spent(1, false, "1", "0"),
            spent(1, true, "0", "1"),
            judged,
            spent(2, false, "1", "0"),
            spent(2, true, "0", "1"),
        ]
    );
    Ok(())
}

#[test]
fn a_watch_that_names_nothing_is_refused_on_gpu() -> Result<()> {
    let mut world = town(TIGHT)?;
    [
        "Purse::coin@1",
        "Purses@1",
        "Purse::coins@300",
        "Purse::coins[1]@2",
    ]
    .into_iter()
    .try_for_each(|watch| {
        let lens = Lens::default().watching(watch.parse()?);
        let refused = Recording::of(&mut world, lens, |_| Ok(()));
        assert!(refused.is_err(), "{watch}");
        anyhow::Ok(())
    })?;
    ["Purse", "Purse@x", "Purse::coins[a]@1"]
        .into_iter()
        .for_each(|watch| assert!(watch.parse::<Watch>().is_err(), "{watch}"));
    Ok(())
}

fn split(recording: &Recording) -> Recording {
    let entries = recording
        .entries
        .iter()
        .flat_map(|entry| match &entry.event {
            Event::Wrote { by, contents } => contents
                .iter()
                .map(|(column, &hash)| Entry {
                    event: Event::Wrote {
                        by: Author {
                            system: format!("{} alone", by.system),
                            serving: None,
                        },
                        contents: [(column.clone(), hash)].into(),
                    },
                    ..entry.clone()
                })
                .collect(),
            _ => vec![entry.clone()],
        });
    Recording {
        entries: entries.collect(),
        ..recording.clone()
    }
}

#[test]
fn two_recordings_part_where_their_worlds_first_differ_on_gpu() -> Result<()> {
    let record = |leaking| {
        let mut world = town(leaking)?;
        Recording::of(&mut world, Lens::default().contents(), |world| {
            days(world, 3)
        })
    };
    let steady = record(TIGHT)?;
    let leaked = record(leaking(2))?;
    assert_eq!(steady.divergence(&record(TIGHT)?)?, None);
    assert_eq!(steady.divergence(&split(&steady))?, None);
    [&leaked, &split(&leaked)]
        .into_iter()
        .try_for_each(|other| {
            let divergence = steady.divergence(other)?.expect("a divergence");
            assert_eq!(divergence.place.day, 2);
            let Difference::Contents { by, columns } = &divergence.difference else {
                panic!("{divergence}");
            };
            assert_eq!(columns, &["Purse::coins"]);
            assert!(by.system.contains("leak"), "{divergence}");
            anyhow::Ok(())
        })?;
    let blind = Recording::of(&mut town(TIGHT)?, Lens::default(), |world| days(world, 1))?;
    assert!(blind.divergence(&steady).is_err());
    Ok(())
}

#[test]
fn a_recording_shows_which_rule_upset_a_balance_on_gpu() -> Result<()> {
    let mut world = town(leaking(1))?;
    let lens = Lens::default().balances();
    let recording = Recording::of(&mut world, lens, |world| days(world, 2))?;
    let upset = recording
        .entries
        .iter()
        .filter_map(|entry| match &entry.event {
            Event::Unbalanced {
                by,
                quantity,
                before,
                after,
                ..
            } => Some((
                entry.day,
                by.system.contains("leak"),
                quantity.as_str(),
                after - before,
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(upset, [(1, true, "money", 2)]);
    Ok(())
}

#[test]
fn a_recording_changes_no_result_and_leaves_nothing_behind_on_gpu() -> Result<()> {
    let mut plain = town(TIGHT)?;
    let mut recorded = town(TIGHT)?;
    days(&mut plain, 3)?;
    let lens = Lens::default()
        .faults()
        .contents()
        .balances()
        .timed()
        .watching(Watch::row::<Purse>(3));
    let recording = Recording::of(&mut recorded, lens, |world| days(world, 3))?;
    assert_eq!(recorded.digest()?, plain.digest()?);
    assert_eq!(recorded.report, plain.report);
    assert!(super::Recorder::on(&recorded.device).is_none());
    assert!(recorded.device.meter.costs().is_empty());
    assert!(recording.launches() > 0);
    let kept = serde_json::to_string(&recording)?;
    assert_eq!(serde_json::from_str::<Recording>(&kept)?, recording);
    let timeline = serde_json::to_value(recording.timeline())?;
    let events = timeline["traceEvents"].as_array().expect("events");
    assert!(
        events
            .iter()
            .any(|event| event["name"] == "grow_old" && event["ph"] == "X")
    );
    Ok(())
}

#[test]
fn a_comparison_leaves_out_what_a_rewind_undid_on_gpu() -> Result<()> {
    let steady = Recording::of(&mut town(TIGHT)?, Lens::default().contents(), |world| {
        days(world, 3)
    })?;
    let retried = Recording::of(
        &mut town(leaking(1))?,
        Lens::default().contents(),
        |world| {
            assert!(days(world, 3).is_err());
            world.tune(TIGHT);
            days(world, 2)
        },
    )?;
    assert_eq!(steady.divergence(&retried)?, None);
    Ok(())
}

#[test]
fn a_fault_that_undoes_no_day_is_reported_on_gpu() -> Result<()> {
    let mut world = town(TIGHT)?;
    let lens = || Lens::default().faults();
    let caught = Recording::of(&mut world, lens(), |world| days(world, 60))?;
    assert!(caught.culprit().is_some());
    assert!(caught.unnoticed().is_empty());
    let missed = Recording::of(&mut world, lens(), |world| {
        world.play().run(pay);
        world.clear_faults();
        Ok(())
    })?;
    assert_eq!(missed.unnoticed().len(), 1);
    assert!(missed.to_string().contains("nothing undid the day"));
    Ok(())
}
