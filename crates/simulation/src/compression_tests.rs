use crate::{
    Simulation,
    reporting::steps::{Step, StepTotal},
};
use anyhow::Result;
use bad_econ_compute::testing::device;
use bad_econ_domain::{
    Detail, Economy, Experiment, Field, GroupTarget, PURSE_WORDS, Scenario, State,
};
use std::collections::BTreeMap;

const AMOUNTS: [Field; 8] = [
    Field::Cash,
    Field::Bread,
    Field::Wood,
    Field::LivingMembers,
    Field::RentArrears,
    Field::HousingAvailable,
    Field::UnionMembers,
    Field::Consumed,
];

fn ungrouped(days: u32) -> Result<Simulation> {
    let scenario = Scenario::for_people(
        5_000,
        Detail::from(GroupTarget::EACH),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut simulation = Simulation::new(scenario, device(64)?)?;
    (0..days).try_for_each(|_| simulation.advance())?;
    Ok(simulation)
}

fn households(state: &State, field: Field) -> u64 {
    (0..state.actors.len())
        .filter(|&row| state.actors.kind(row).is_household())
        .map(|row| state.get(field, row))
        .sum()
}

fn check_wallets(state: &State) {
    state
        .purses
        .chunks_exact(PURSE_WORDS)
        .enumerate()
        .filter(|(row, _)| state.get(Field::LivingMembers, *row) > 0)
        .for_each(|(row, purse)| {
            let layers = || purse[1..].chunks_exact(4);
            let people = purse[0] + layers().map(|layer| layer[0]).sum::<u32>();
            let cash = layers()
                .map(|layer| u64::from(layer[1]) | u64::from(layer[2]) << u32::BITS)
                .sum::<u64>();
            assert_eq!(u64::from(people), state.get(Field::LivingMembers, row));
            assert_eq!(cash, state.get(Field::Cash, row));
        });
}

fn check_counts(grouped: &Simulation, alone: &Simulation) {
    let counts = |simulation: &Simulation| {
        let snapshot = &simulation.snapshot;
        let labor = &snapshot.economy.labor;
        [
            snapshot.population.living,
            snapshot.homeless,
            snapshot.rent_arrears,
            snapshot.economy.household_cash,
            labor.union_members,
            labor.blacklisted,
            labor.strikers,
        ]
    };
    assert_eq!(counts(grouped), counts(alone));
}

#[test]
fn a_running_world_is_compressed_without_losing_anything_on_gpu() -> Result<()> {
    let mut alone = ungrouped(8)?;
    let before = alone.download()?;
    [1_000, 100].into_iter().try_for_each(|groups| {
        let mut grouped = alone.compressed(GroupTarget::at_least_one(groups))?;
        check_counts(&grouped, &alone);
        let after = grouped.download()?;
        AMOUNTS.into_iter().for_each(|field| {
            assert_eq!(
                households(&after, field),
                households(&before, field),
                "{field:?}"
            );
        });
        assert!(!after.purses.is_empty());
        check_wallets(&after);
        assert_eq!(after.day, before.day);
        assert_eq!(after.actors.firms(), before.actors.firms());
        assert!(after.actors.len() < before.actors.len() / 2);
        (0..3).try_for_each(|_| grouped.advance())?;
        let mut restored = Simulation::from_checkpoint(grouped.checkpoint()?, device(64)?)?;
        restored.advance()?;
        grouped.advance()?;
        assert!(restored.download()? == grouped.download()?);
        Ok(())
    })
}

#[test]
fn a_followed_day_ends_where_an_ordinary_day_does_on_gpu() -> Result<()> {
    let [mut followed, mut plain] = [ungrouped(2)?, ungrouped(2)?];
    let steps = followed.follow(&AMOUNTS)?;
    plain.advance()?;
    assert_eq!(followed.snapshot, plain.snapshot);
    let state = plain.download()?;
    let last = steps.iter().fold(BTreeMap::new(), |mut last, step| {
        last.insert(step.field, step.total);
        last
    });
    AMOUNTS
        .into_iter()
        .for_each(|field| assert_eq!(last[&field], households(&state, field), "{field:?}"));
    let eaters = steps
        .iter()
        .filter(|StepTotal { step, field, .. }| *field == Field::Consumed && *step != Step::Start)
        .map(|step| step.step.to_string())
        .collect::<Vec<_>>();
    assert_eq!(eaters, ["physical_close: close_production"]);
    Ok(())
}

#[test]
fn more_groups_than_one_pass_can_number_still_receive_every_good_they_buy_on_gpu() -> Result<()> {
    let detail = Detail {
        people: GroupTarget::at_least_one(70_000),
        firms: GroupTarget::EACH,
        orders: GroupTarget::EACH,
    };
    let scenario = Scenario::for_people(
        300_000,
        detail,
        Economy::Industrial,
        1,
        Experiment::Baseline,
    )?;
    Simulation::new(scenario, device(64)?)?.advance()
}
