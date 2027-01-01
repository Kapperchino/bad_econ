use super::fixtures::*;
use anyhow::Result;
use bad_econ_core::gpu::ledger::Scope;
use bad_econ_core::world::DayProfile;
use bad_econ_domain::*;
use bad_econ_simulation::Simulation;
use std::collections::BTreeSet;

fn town() -> Result<Scenario> {
    Scenario::new(ScenarioFixture::industrial(100, 42, Experiment::Concentrated)?.config())
}

fn digest(simulation: &mut Simulation) -> Result<String> {
    Ok(simulation.download()?.digest())
}

fn names(profile: &DayProfile, scope: Scope) -> BTreeSet<String> {
    let labels = profile.places.iter().flat_map(|cost| cost.place.labels());
    labels
        .filter(|label| label.scope == scope)
        .map(|label| label.name.clone())
        .collect()
}

#[test]
fn profiling_labels_every_launch_and_leaves_the_day_alone_on_gpu() -> Result<()> {
    let mut plain = simulate(&town()?)?;
    let mut watched = simulate(&town()?)?;
    (0..3).try_for_each(|_| plain.advance())?;
    watched.advance()?;
    let profile = watched.profile(2)?;
    assert_eq!(digest(&mut plain)?, digest(&mut watched)?);
    assert_eq!(profile.trace.traced.lost, 0);
    assert_eq!(names(&profile, Scope::Phase).len(), Phase::ALL.len());
    assert!(names(&profile, Scope::Market).contains("labor"));
    assert!(names(&profile, Scope::Round).contains("hiring round 0"));
    let silent = profile
        .launched
        .iter()
        .filter(|launch| launch.ran.nanoseconds() == 0 || launch.groups.is_none())
        .map(|launch| launch.system.as_str())
        .collect::<BTreeSet<_>>();
    assert_eq!(silent, BTreeSet::new());
    let whole = profile.whole.nanoseconds();
    assert_eq!(profile.busy.nanoseconds() + profile.idle(), whole);
    let doubt = profile.trace.clock.doubt() as i64;
    assert!(profile.launched.iter().all(|launch| {
        let ran = launch.ran.iter().next();
        ran.is_some_and(|ran| {
            ran.began.nanoseconds() + 2 * doubt >= launch.recorded.began.nanoseconds()
        })
    }));
    Ok(())
}

#[test]
fn duckdb_preserves_gpu_recordings_and_accounts_for_shared_passes_on_gpu() -> Result<()> {
    use bad_econ::diagnostics::{Database, Report, duckdb};
    use bad_econ_core::world::{Lens, Recording};
    let dir = tempfile::tempdir()?;
    let db = Database::new(
        dir.path().join("test run's traces.duckdb"),
        Some("a ' b".into()),
    );
    let mut sim = simulate(&town()?)?;
    let recording = sim.record(Lens::default().faults(), 1)?;
    let first = db.trace(Report::Debug, &recording, &recording.timeline())?;
    #[cfg(target_os = "macos")]
    let _capture = bad_econ_core::world::LaneCapture::select(&[
        "find_customers".into(),
        "deliver_baskets".into(),
    ])
    .expect("exclusive Metal profile");
    let profile = sim.profile(1)?;
    let second = db.trace(
        Report::Profile,
        &profile.submissions(sim.device()),
        &profile.timeline(),
    )?;
    assert_ne!(first, second);
    assert_eq!(recording, db.load::<Recording>(first, Report::Debug)?);
    let sql = format!(
        "SELECT (SELECT count(*) FROM runs)=2 AND
        (SELECT count(*) FROM debug_events WHERE run_id={first})={} AND
        (SELECT count(*) FROM timeline WHERE run_id={second}) > 0 AND
        (SELECT counted_dispatches > 0 AND operations = counted_dispatches + uncounted_dispatches + writes + copies
            AND operations = (SELECT sum(launch_count) FROM gpu_passes WHERE run_id={second})
            FROM gpu_work WHERE run_id={second}) AND
        (SELECT count(*)>0 AND bool_and(population=visited+avoided AND unit IN ('rows','blocks'))
            FROM incremental_work WHERE run_id={second}) AND
        (SELECT sum(decisions)=(SELECT count(*) FROM incremental_work WHERE run_id={second})
            FROM incremental_costs WHERE run_id={second}) AND
        (SELECT elapsed_ns = idle_ns+single_pass_ns+shared_pass_ns+concurrent_ns+bridged_ns AND bridged_ns>=0
            FROM gpu_time WHERE run_id={second})",
        recording.entries.len()
    );
    #[cfg(target_os = "macos")]
    let sql = format!(
        "{sql} AND
        (SELECT count(*) > 0 AND sum(longer_loops) > 0 AND
            bool_and(evaluations=empty_loops+single_loops+longer_loops
                AND lane_visits>=single_loops+2*longer_loops)
         FROM calculation_costs WHERE run_id={second} AND kind IN ('for','while')) AND
        (SELECT count(*) > 0 AND bool_and(evaluations=lane_visits+rejected)
         FROM calculation_costs WHERE run_id={second} AND kind='if')"
    );
    let query = duckdb()
        .arg("-readonly")
        .arg(db.path())
        .args(["-c", &sql])
        .output()?;
    assert!(
        query.status.success(),
        "{}",
        String::from_utf8_lossy(&query.stderr)
    );
    assert_eq!(std::str::from_utf8(&query.stdout)?.trim(), "true");
    Ok(())
}
