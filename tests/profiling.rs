use super::fixtures::*;
use anyhow::Result;
use bad_econ_compute::gpu::ledger::Scope;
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
