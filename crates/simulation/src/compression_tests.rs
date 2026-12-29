use crate::{
    Simulation,
    reporting::steps::{Step, StepTotal},
};
use anyhow::Result;
use bad_econ_compute::testing::device;
use bad_econ_domain::{
    BAND_WORDS, CASH_WORDS, Detail, Economy, Experiment, Field, GroupTarget, ObservationSnapshot,
    PURSE_WORDS, Position, Scenario, State,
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
            let layers = || purse[1..CASH_WORDS].chunks_exact(4);
            let people = purse[0] + layers().map(|layer| layer[0]).sum::<u32>();
            let cash = layers()
                .map(|layer| u64::from(layer[1]) | u64::from(layer[2]) << u32::BITS)
                .sum::<u64>();
            assert_eq!(u64::from(people), state.get(Field::LivingMembers, row));
            assert_eq!(cash, state.get(Field::Cash, row), "cash in group {row}");
            let bands = || purse[CASH_WORDS..].chunks_exact(BAND_WORDS);
            let ranks = std::iter::once(purse[0]).chain(layers().map(|layer| layer[0]));
            for (band, members) in bands().zip(ranks) {
                assert_eq!(band[0], members);
                assert!(band[1] <= members);
                assert!(band[8] <= members);
                assert!(band[13] <= members);
            }
            for (field, word) in [
                (Field::Bread, 2),
                (Field::Coal, BAND_WORDS - 6),
                (Field::Wood, BAND_WORDS - 4),
                (Field::IncomeForecast, 4),
                (Field::RentArrears, 6),
            ] {
                let amount = bands()
                    .map(|band| u64::from(band[word]) | u64::from(band[word + 1]) << 32)
                    .sum::<u64>();
                assert_eq!(amount, state.get(field, row), "{field:?} in group {row}");
            }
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

fn check_distributions(simulation: &Simulation, state: &State) -> Result<()> {
    let recorded = &simulation.snapshot;
    let expected = ObservationSnapshot::from_state(simulation.scenario(), state)?;
    assert_eq!(recorded.wealth_bins, expected.wealth_bins);
    assert_eq!(recorded.income_bins, expected.income_bins);
    assert_eq!(recorded.food_by_savings, expected.food_by_savings);
    assert_eq!(recorded.firms_by_revenue, expected.firms_by_revenue);
    assert_eq!(recorded.revenue_by_size, expected.revenue_by_size);
    assert_eq!(recorded.arrivals_due, expected.arrivals_due);
    for counts in [&recorded.wealth_bins, &recorded.income_bins] {
        assert_eq!(counts.iter().sum::<u64>(), recorded.population.living);
    }
    Ok(())
}

#[test]
fn a_running_world_is_compressed_without_losing_anything_on_gpu() -> Result<()> {
    let mut alone = ungrouped(8)?;
    let before = alone.download()?;
    check_distributions(&alone, &before)?;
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
        let state = grouped.download()?;
        check_distributions(&grouped, &state)?;
        assert!(restored.download()? == state);
        Ok(())
    })
}

#[test]
fn compressing_households_preserves_the_opening_towns_on_gpu() -> Result<()> {
    use bad_econ_world::tables::Settlement;
    let open = |people| {
        let scenario = Scenario::for_people(
            5_000,
            Detail {
                people,
                firms: GroupTarget::EACH,
                orders: GroupTarget::EACH,
            },
            Economy::Industrial,
            42,
            Experiment::Shortage,
        )?;
        Simulation::new(scenario, device(64)?)
    };
    let alone = open(GroupTarget::EACH)?;
    let expected = &alone.world.config().towns.map;
    let mut grouped = open(GroupTarget::at_least_one(1_000))?;
    assert!(grouped.world.config().towns.map == *expected);
    let towns = grouped.world.read::<Settlement>()?;
    for (row, population) in expected.populations.iter().enumerate() {
        assert_eq!(towns.residents(row), *population);
    }
    let restored = Simulation::from_checkpoint(grouped.checkpoint()?, device(64)?)?;
    assert!(restored.world.config().towns.map == *expected);
    Ok(())
}

#[test]
fn farm_communities_keep_their_land_and_grain_when_compressed_on_gpu() -> Result<()> {
    let open = |people| {
        let scenario = Scenario::for_people(
            100_000,
            Detail {
                people,
                firms: GroupTarget::EACH,
                orders: GroupTarget::EACH,
            },
            Economy::Industrial,
            43,
            Experiment::Shortage,
        )?;
        Simulation::new(scenario, device(64)?)
    };
    let farms = |state: &State, field| {
        (0..state.actors.first_firm())
            .filter(|&row| state.get(Field::LandPlots, row) > 0)
            .fold(BTreeMap::<Position, u64>::new(), |mut sites, row| {
                *sites.entry(state.actors.position(row)).or_default() += state.get(field, row);
                sites
            })
    };
    let target = GroupTarget::at_least_one(40_000);
    let mut reference = open(GroupTarget::EACH)?;
    let before = reference.download()?;
    let mut compressed = reference.compressed_with_orders(target, GroupTarget::EACH)?;
    let mut generated = open(target)?;
    for after in [generated.download()?, compressed.download()?] {
        assert_eq!(after.actors.first_firm(), target.get() as usize);
        for field in [Field::LandPlots, Field::Grain] {
            let expected = farms(&before, field);
            let actual = farms(&after, field);
            assert!(expected.len() > 1);
            assert_eq!(actual.len(), expected.len());
            assert!(actual == expected, "{field:?} moved between farms");
        }
    }
    Ok(())
}

#[test]
fn a_new_town_survey_counts_living_residents_and_skips_vacancies_on_gpu() -> Result<()> {
    use anyhow::Context;
    let mut simulation = ungrouped(0)?.compressed(GroupTarget::at_least_one(500))?;
    simulation.advance()?;
    let mut state = simulation.download()?;
    let expected = households(&state, Field::LivingMembers) + state.actors.firms() as u64;
    assert!(expected > state.actors.len() as u64);
    assert!((0..state.actors.first_firm()).any(|row| state.get(Field::LivingMembers, row) == 0));
    simulation.world.clock.day = 30;
    let world = &simulation.world;
    let towns = &world.config().towns;
    let survey = towns
        .resurveyed(world, &state.actors)?
        .context("scheduled survey")?;
    towns.after_moves(world.clock.day, &mut state);
    assert_eq!(survey.towns.map.occupied, state.ground);
    assert_eq!(
        state
            .ground
            .iter()
            .map(|place| u64::from(place.rows))
            .sum::<u64>(),
        expected
    );
    Ok(())
}

fn independent_shoppers(state: &State, bill: u64) -> usize {
    (0..state.actors.first_firm())
        .filter(|&row| state.get(Field::LivingMembers, row) == 1)
        .filter(|&row| state.get(Field::Cash, row) < bill)
        .count()
}

#[test]
fn low_reserves_shift_rows_to_buyers_who_cannot_afford_a_full_order_on_gpu() -> Result<()> {
    let detail = Detail {
        people: GroupTarget::at_least_one(50_000),
        firms: GroupTarget::EACH,
        orders: GroupTarget::EACH,
    };
    let shoppers = |experiment| {
        let scenario = Scenario::for_people(100_000, detail, Economy::Industrial, 42, experiment)?;
        let config = scenario.config();
        let loaves = 2 * u64::from(config.coverage) * u64::from(config.household_need);
        let mut simulation = Simulation::new(scenario, device(64)?)?;
        let state = simulation.download()?;
        let rows = state.actors.first_firm();
        assert_eq!(rows, detail.people.get() as usize);
        check_wallets(&state);
        let independent = independent_shoppers(&state, loaves * state.get(Field::FoodPrice, 0));
        simulation.advance()?;
        let advanced = simulation.download()?;
        check_distributions(&simulation, &advanced)?;
        anyhow::Ok(independent)
    };
    let stocked = shoppers(Experiment::Baseline)?;
    let empty = shoppers(Experiment::Shortage)?;
    assert!(empty > stocked, "{empty} vs {stocked}");
    Ok(())
}

#[test]
fn compression_uses_the_bread_price_remembered_by_shoppers_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        100_000,
        GroupTarget::EACH,
        Economy::Industrial,
        42,
        Experiment::Shortage,
    )?;
    let opening = scenario.initial()?;
    let price = opening.get(Field::FoodPrice, 0);
    let config = scenario.config();
    let bill = 2 * u64::from(config.coverage) * u64::from(config.household_need) * price;
    let shoppers = |remembered| {
        let mut state = opening.clone();
        for row in 0..state.actors.first_firm() {
            state.set(Field::FoodPrice, row, remembered);
        }
        let alone = Simulation::from_state(scenario.clone(), state, device(64)?)?;
        let mut grouped =
            alone.compressed_with_orders(GroupTarget::at_least_one(50_000), GroupTarget::EACH)?;
        let grouped = grouped.download()?;
        check_wallets(&grouped);
        anyhow::Ok(independent_shoppers(&grouped, bill))
    };
    assert!(shoppers(price)? > shoppers(1)?);
    Ok(())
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
fn shared_shopping_restores_and_settles_sparse_household_accounts_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        20_000,
        Detail {
            people: GroupTarget::at_least_one(1_000),
            firms: GroupTarget::EACH,
            orders: GroupTarget::at_least_one(100),
        },
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut simulation = Simulation::new(scenario, device(64)?)?;
    (0..3).try_for_each(|_| simulation.advance())?;
    let mut restored = Simulation::from_checkpoint(simulation.checkpoint()?, device(64)?)?;
    simulation.advance()?;
    restored.advance()?;
    let state = simulation.download()?;
    assert_eq!(state.purses.len(), state.actors.len() * PURSE_WORDS);
    assert!(state == restored.download()?);
    check_distributions(&simulation, &state)?;
    let world = &restored.world;
    bad_econ_world::purses::settle_wallets(world, &world.play());
    world.check()?;
    check_wallets(&restored.download()?);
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

#[test]
fn compression_preserves_local_workplaces_on_gpu() -> Result<()> {
    let movers = |people| {
        let detail = Detail {
            people,
            firms: GroupTarget::EACH,
            orders: GroupTarget::EACH,
        };
        let scenario = Scenario::for_people(
            100_000,
            detail,
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut simulation = Simulation::new(scenario, device(64)?)?;
        simulation.advance()?;
        let state = simulation.download()?;
        let leaving = (0..state.actors.first_firm())
            .filter(|&row| state.get(Field::MoveDue, row) > 0)
            .map(|row| state.get(Field::LivingMembers, row))
            .sum::<u64>();
        anyhow::Ok(leaving)
    };
    let reference = movers(GroupTarget::EACH)?;
    let compressed = movers(GroupTarget::usual(100_000))?;
    assert!(
        compressed.abs_diff(reference) < 1_000,
        "{reference} vs {compressed}"
    );
    Ok(())
}
