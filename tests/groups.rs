use super::fixtures::*;
use anyhow::Result;
use bad_econ_domain::*;

const PEOPLE: u32 = 20_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Regrouping {
    splits: usize,
    adoptions: usize,
    mergers: usize,
}

fn households(state: &State) -> impl Iterator<Item = usize> + '_ {
    (0..state.actors.len()).filter(|&row| state.actors.kind(row).is_household())
}

impl Regrouping {
    fn arranged(state: &State) -> Self {
        households(state).fold(Self::default(), |seen, row| {
            match (
                state.get(Field::SplitsFrom, row),
                state.get(Field::JoinsGroup, row),
                state.get(Field::PartingWorkers, row),
            ) {
                (1.., _, _) => Self {
                    splits: seen.splits + 1,
                    ..seen
                },
                (0, 1.., 1..) => Self {
                    adoptions: seen.adoptions + 1,
                    ..seen
                },
                (0, 1.., 0) => Self {
                    mergers: seen.mergers + 1,
                    ..seen
                },
                (0, 0, _) => seen,
            }
        })
    }

    fn plus(self, other: Self) -> Self {
        Self {
            splits: self.splits + other.splits,
            adoptions: self.adoptions + other.adoptions,
            mergers: self.mergers + other.mergers,
        }
    }
}

fn industrial(people: u32, average: u32) -> Result<Scenario> {
    Scenario::for_people(
        people,
        GroupTarget::averaging(people, average),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )
}

#[test]
fn people_change_groups_without_losing_anybody_or_anything_on_gpu() -> Result<()> {
    let mut simulation = simulate(&industrial(PEOPLE, 20)?)?;
    let mut seen = Regrouping::default();
    for _ in 0..30 {
        let state = next_day(&mut simulation)?;
        assert_audited(&simulation, &state)?;
        seen = seen.plus(Regrouping::arranged(&state));
    }
    assert!(seen.splits > 100, "{seen:?}");
    assert!(seen.adoptions > 50, "{seen:?}");
    assert!(seen.mergers > 100, "{seen:?}");
    let mut restored = replica(&mut simulation)?;
    assert_same_day(&mut simulation, &mut restored)?;
    Ok(())
}

#[test]
fn grouped_firms_start_fail_and_open_without_losing_any_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        PEOPLE,
        Detail {
            people: GroupTarget::averaging(PEOPLE, 10),
            firms: GroupTarget::at_least_one(66),
        },
        Economy::Industrial,
        1,
        Experiment::Baseline,
    )?;
    let firms = u64::from(PEOPLE / ScenarioConfig::PEOPLE_PER_FIRM);
    let mut simulation = simulate(&scenario)?;
    assert_eq!(simulation.snapshot.firms, firms);
    assert_eq!(simulation.snapshot.firm_groups, 66);
    for _ in 0..80 {
        let state = next_day(&mut simulation)?;
        assert_audited(&simulation, &state)?;
        assert_eq!(
            simulation.snapshot.firms,
            firms + simulation.snapshot.firm_entries
        );
    }
    let establishments = simulation.actors().establishments();
    assert!(simulation.snapshot.firm_entries > 0);
    assert!(establishments.closed > 0);
    assert_eq!(
        u64::from(establishments.founded()),
        simulation.snapshot.firms
    );
    let mut restored = replica(&mut simulation)?;
    assert_same_day(&mut simulation, &mut restored)?;
    Ok(())
}

#[test]
fn everybody_keeps_a_group_of_their_own_when_there_is_room_on_gpu() -> Result<()> {
    let mut simulation = simulate(&industrial(2_000, 1)?)?;
    for _ in 0..5 {
        let state = next_day(&mut simulation)?;
        assert_audited(&simulation, &state)?;
        assert_eq!(Regrouping::arranged(&state), Regrouping::default());
    }
    Ok(())
}

#[test]
fn groups_of_a_million_to_a_billion_people_balance_on_gpu() -> Result<()> {
    for (people, average) in [
        (1_000_000_000, 10_000_000),
        (ScenarioConfig::MOST_PEOPLE, 1_000_000_000),
    ] {
        let mut simulation = simulate(&industrial(people, average)?)?;
        for _ in 0..2 {
            let state = next_day(&mut simulation)?;
            assert_audited(&simulation, &state)?;
        }
    }
    Ok(())
}

#[test]
fn carriers_keep_pace_with_the_people_however_many_firms_share_a_row_on_gpu() -> Result<()> {
    let carriers_per_million = |people: u32| -> Result<u64> {
        let mut simulation = simulate(&Scenario::for_people(
            people,
            Detail {
                people: GroupTarget::at_least_one(2_000),
                firms: GroupTarget::at_least_one(100),
            },
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?)?;
        for _ in 0..10 {
            next_day(&mut simulation)?;
        }
        Ok(simulation.snapshot.economy.transport_workers / u64::from(people / 1_000_000))
    };
    let [few, many] = [
        carriers_per_million(1_000_000)?,
        carriers_per_million(1_000_000_000)?,
    ];
    assert!(many * 2 > few, "{few} fell to {many}");
    Ok(())
}
