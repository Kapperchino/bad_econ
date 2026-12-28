use super::fixtures::*;
use anyhow::Result;
use bad_econ_domain::*;
use std::collections::BTreeMap;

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

const SEEDS: [u64; 3] = [42, 7, 11];

#[derive(Clone, Copy, Default)]
struct Welfare {
    consumed: u64,
    homeless: u64,
}

fn shoppers(orders: u32, seed: u64) -> Result<Scenario> {
    Scenario::for_people(
        PEOPLE,
        Detail {
            orders: GroupTarget::at_least_one(orders),
            ..Detail::from(GroupTarget::averaging(PEOPLE, 10))
        },
        Economy::Industrial,
        seed,
        Experiment::Baseline,
    )
}

#[test]
fn people_change_groups_without_losing_anybody_or_anything_on_gpu() -> Result<()> {
    let mut simulation = simulate(&industrial(PEOPLE, 20)?)?;
    let mut seen = Regrouping::default();
    let mut merging = Vec::new();
    for _ in 0..30 {
        let state = next_day(&mut simulation)?;
        assert_audited(&simulation, &state)?;
        for &row in &merging {
            let left = Good::ALL.map(|good| state.get(Field::inventory(good), row));
            assert_eq!(state.get(Field::LivingMembers, row), 0);
            assert_eq!(left, Good::ALL.map(|_| 0), "row {row}");
        }
        seen = seen.plus(Regrouping::arranged(&state));
        merging = households(&state)
            .filter(|&row| {
                state.get(Field::JoinsGroup, row) > 0 && state.get(Field::PartingWorkers, row) == 0
            })
            .collect();
    }
    assert!(seen.splits > 100, "{seen:?}");
    assert!(seen.adoptions > 50, "{seen:?}");
    assert!(seen.mergers > 100, "{seen:?}");
    let mut restored = replica(&mut simulation)?;
    assert_same_day(&mut simulation, &mut restored)?;
    Ok(())
}

fn assert_chapters_hold_every_member(scenario: &Scenario, state: &State) {
    let words = scenario.config().chapters() as usize * labor::CHAPTER_WORDS;
    let killed = total(state, Field::MarkedWorkers);
    assert_eq!(
        state.chapters.len(),
        words * (state.actors.len() - scenario.population_rows())
    );
    let firms = state
        .chapters
        .chunks(words)
        .zip(scenario.population_rows()..)
        .filter(|&(_, row)| state.actors.kind(row).is_firm());
    for (chapters, row) in firms {
        let held = chapters.iter().step_by(labor::CHAPTER_WORDS);
        let held = held.copied().map(u64::from).sum::<u64>();
        let members = state.get(Field::UnionMembers, row);
        assert!(
            (members.saturating_sub(killed)..=members).contains(&held),
            "row {row}: {held} of {members}"
        );
    }
}

#[test]
fn grouped_firms_start_fail_and_open_without_losing_any_on_gpu() -> Result<()> {
    let people = PEOPLE * 10;
    let scenario = Scenario::for_people(
        people,
        Detail {
            firms: GroupTarget::at_least_one(66),
            ..Detail::from(GroupTarget::averaging(people, 100))
        },
        Economy::Industrial,
        1,
        Experiment::Baseline,
    )?;
    let firms = u64::from(people / ScenarioConfig::PEOPLE_PER_FIRM);
    let mut simulation = simulate(&scenario)?;
    assert_eq!(simulation.snapshot.firms, firms);
    assert_eq!(simulation.snapshot.firm_groups, scenario.firm_rows() as u64);
    assert!(simulation.snapshot.firm_groups < firms / 10);
    for _ in 0..120 {
        let state = next_day(&mut simulation)?;
        assert_audited(&simulation, &state)?;
        assert_eq!(
            simulation.snapshot.firms,
            firms + simulation.snapshot.firm_entries
        );
        assert_chapters_hold_every_member(&scenario, &state);
    }
    let establishments = simulation.actors().establishments();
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
fn trains_run_as_soon_and_as_often_however_firms_are_grouped_on_gpu() -> Result<()> {
    let service = |firms: GroupTarget| -> Result<u64> {
        let scenario = Scenario::for_people(
            1_000_000,
            Detail {
                firms,
                ..Detail::from(GroupTarget::at_least_one(10_000))
            },
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut simulation = simulate(&scenario)?;
        (0..60).try_for_each(|_| simulation.advance())?;
        Ok(simulation.snapshot.produced[Good::Railway])
    };
    let [alone, together] = [
        service(GroupTarget::EACH)?,
        service(GroupTarget::at_least_one(1_000))?,
    ];
    assert!(alone.min(together) > 0, "{alone} {together}");
    assert!(
        alone.max(together) < 4 * alone.min(together),
        "{alone} {together}"
    );
    Ok(())
}

#[test]
fn people_who_shop_together_lose_nothing_and_live_as_well_as_alone_on_gpu() -> Result<()> {
    let month = |orders: u32| -> Result<Welfare> {
        SEEDS
            .into_iter()
            .try_fold(Welfare::default(), |sum, seed| -> Result<Welfare> {
                let mut simulation = simulate(&shoppers(orders, seed)?)?;
                for _ in 0..30 {
                    let state = next_day(&mut simulation)?;
                    assert_audited(&simulation, &state)?;
                }
                Ok(Welfare {
                    consumed: sum.consumed + simulation.snapshot.consumed,
                    homeless: sum.homeless + simulation.snapshot.homeless,
                })
            })
    };
    let [alone, together] = [month(PEOPLE)?, month(100)?];
    assert!(
        together.consumed * 100 > alone.consumed * 98,
        "{} fell to {}",
        alone.consumed,
        together.consumed
    );
    let everyone = u64::from(PEOPLE) * SEEDS.len() as u64;
    assert!(
        together.homeless < alone.homeless + everyone / 20,
        "{} rose to {}",
        alone.homeless,
        together.homeless
    );
    Ok(())
}

#[test]
fn people_in_groups_keep_their_homes_through_a_slump_on_gpu() -> Result<()> {
    let people = PEOPLE * 5;
    let homeless = |groups: GroupTarget| -> Result<u64> {
        let scenario = Scenario::for_people(
            people,
            Detail {
                firms: GroupTarget::EACH,
                ..Detail::from(groups)
            },
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut simulation = simulate(&scenario)?;
        (0..60).try_for_each(|_| simulation.advance())?;
        Ok(simulation.snapshot.homeless)
    };
    let [alone, together] = [
        homeless(GroupTarget::EACH)?,
        homeless(GroupTarget::averaging(people, 100))?,
    ];
    assert!(
        together < alone + u64::from(people / 20),
        "{alone} rose to {together}"
    );
    Ok(())
}

#[test]
fn people_who_shop_together_buy_comforts_as_they_would_alone_on_gpu() -> Result<()> {
    let clothes = |state: &State| -> i64 {
        households(state)
            .map(|row| state.get(Field::LuxuryClothes, row) as i64)
            .sum()
    };
    let mut simulation = simulate(&shoppers(PEOPLE, 42)?)?;
    let mut gained = [0; 2];
    for _ in 0..8 {
        let opening = run_days(&mut simulation, 10)?;
        for (gained, orders) in gained.iter_mut().zip([PEOPLE, 100]) {
            let mut day = resume(Checkpoint::of(&shoppers(orders, 42)?, opening.clone())?)?;
            *gained += clothes(&next_day(&mut day)?) - clothes(&opening);
        }
    }
    let [alone, together] = gained;
    assert!(together * 100 > alone * 60, "{alone} fell to {together}");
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
fn people_firms_and_orders_are_each_grouped_or_not_on_gpu() -> Result<()> {
    let ways = |groups| [GroupTarget::EACH, GroupTarget::at_least_one(groups)];
    let mixes = ways(1_000).into_iter().flat_map(|people| {
        ways(66).into_iter().flat_map(move |firms| {
            ways(100).map(|orders| Detail {
                people,
                firms,
                orders,
            })
        })
    });
    for mix in mixes {
        let scenario =
            Scenario::for_people(PEOPLE, mix, Economy::Industrial, 4, Experiment::Baseline)?;
        let mut simulation = simulate(&scenario)?;
        let mut seen = Regrouping::default();
        for _ in 0..5 {
            let state = next_day(&mut simulation)?;
            assert_audited(&simulation, &state)?;
            seen = seen.plus(Regrouping::arranged(&state));
        }
        let ObservationSnapshot {
            firms, firm_groups, ..
        } = simulation.snapshot;
        assert_eq!(
            [seen == Regrouping::default(), firm_groups == firms],
            [mix.people, mix.firms].map(|target| target == GroupTarget::EACH),
            "{mix:?}"
        );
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
fn firms_may_use_as_many_rows_as_people_without_adding_groups_of_people() -> Result<()> {
    [1_000, 3_000, 10_000].into_iter().try_for_each(|firms| {
        let scenario = Scenario::for_people(
            10_000_000,
            Detail {
                firms: GroupTarget::at_least_one(firms),
                ..Detail::from(GroupTarget::at_least_one(10_000))
            },
            Economy::Industrial,
            1,
            Experiment::Baseline,
        )?;
        let [people, rows] = [scenario.population_rows(), scenario.firm_rows()];
        assert!(people <= 10_000, "{people} groups of people");
        assert!(
            rows.abs_diff(firms as usize) * 20 < rows,
            "{rows} rows of firms"
        );
        Ok(())
    })
}

#[test]
fn firms_change_rows_every_quarter_without_exceeding_their_limit_on_gpu() -> Result<()> {
    let limit = 1_000;
    let mut simulation = simulate(&Scenario::for_people(
        1_000_000,
        Detail {
            firms: GroupTarget::at_least_one(limit),
            ..Detail::from(GroupTarget::at_least_one(2_000))
        },
        Economy::Industrial,
        1,
        Experiment::Baseline,
    )?)?;
    let places = |state: &State| {
        state
            .actors
            .firm_indices()
            .map(|firm| state.actors.position(firm))
            .collect::<Vec<_>>()
    };
    (0..88).try_for_each(|_| simulation.advance())?;
    let before = next_day(&mut simulation)?;
    let after = next_day(&mut simulation)?;
    assert_audited(&simulation, &after)?;
    assert_eq!(places(&before).len(), limit as usize);
    assert_eq!(places(&after).len(), limit as usize);
    assert_ne!(places(&after), places(&before), "no firm changed rows");
    (0..3).try_for_each(|_| simulation.advance())?;
    let later = next_day(&mut simulation)?;
    assert_audited(&simulation, &later)
}

#[test]
fn a_big_world_can_be_saved_and_firms_seldom_change_hands_on_gpu() -> Result<()> {
    let mut simulation = simulate(&Scenario::for_people(
        10_000_000,
        Detail {
            firms: GroupTarget::at_least_one(1_000),
            ..Detail::from(GroupTarget::at_least_one(10_000))
        },
        Economy::Industrial,
        1,
        Experiment::Baseline,
    )?)?;
    let owners = |state: &State| {
        state
            .actors
            .firm_indices()
            .map(|firm| state.actors.at(firm))
            .map(|firm| (firm.identity, state.actors.at(firm.owner.0).identity))
            .collect::<BTreeMap<_, _>>()
    };
    let before = owners(&next_day(&mut simulation)?);
    (0..43).try_for_each(|_| simulation.advance())?;
    let state = next_day(&mut simulation)?;
    assert_audited(&simulation, &state)?;
    let after = owners(&state);
    let sold = before
        .iter()
        .filter(|(firm, owner)| after.get(firm) != Some(owner))
        .count();
    assert!(sold * 8 < before.len(), "{sold} of {}", before.len());
    Ok(())
}

#[test]
fn groups_have_as_many_children_as_separate_people_on_gpu() -> Result<()> {
    let births = |people: GroupTarget| -> Result<u64> {
        let mut simulation = simulate(&Scenario::for_people(
            200_000,
            Detail {
                firms: GroupTarget::EACH,
                ..Detail::from(people)
            },
            Economy::Industrial,
            1,
            Experiment::Baseline,
        )?)?;
        (0..60).try_for_each(|_| simulation.advance())?;
        Ok(simulation.snapshot.population.births)
    };
    let [alone, together] = [
        births(GroupTarget::EACH)?,
        births(GroupTarget::at_least_one(2_000))?,
    ];
    assert!(
        together.abs_diff(alone) * 5 < alone,
        "{alone} became {together}"
    );
    Ok(())
}

#[test]
fn a_group_rents_from_as_many_landlords_as_it_needs_on_gpu() -> Result<()> {
    let people = 1_000_000;
    let mut simulation = simulate(&Scenario::for_people(
        people,
        Detail::from(GroupTarget::at_least_one(2_000)),
        Economy::Industrial,
        1,
        Experiment::Baseline,
    )?)?;
    let state = next_day(&mut simulation)?;
    assert_audited(&simulation, &state)?;
    let homeless = simulation.snapshot.homeless;
    assert!(homeless < u64::from(people) / 1_000, "{homeless} homeless");
    Ok(())
}

#[test]
fn mills_that_share_a_row_buy_as_much_grain_as_separate_ones_on_gpu() -> Result<()> {
    let grain_bought = |firms: GroupTarget| -> Result<u64> {
        let scenario = Scenario::for_people(
            200_000,
            Detail {
                firms,
                ..Detail::from(GroupTarget::EACH)
            },
            Economy::Industrial,
            1,
            Experiment::Baseline,
        )?;
        let state = next_day(&mut simulate(&scenario)?)?;
        Ok((scenario.population_rows()..state.actors.len())
            .filter(|&row| state.actors.kind(row) == ActorKind::Firm(Good::Flour))
            .filter(|&row| state.get(Field::EnterpriseModel, row) == 0)
            .map(|row| state.get(Field::Purchased, row))
            .sum())
    };
    let separate = grain_bought(GroupTarget::EACH)?;
    let sharing = grain_bought(GroupTarget::at_least_one(1_000))?;
    assert!(
        sharing.abs_diff(separate) * 5 < separate,
        "{separate} became {sharing}"
    );
    Ok(())
}

#[test]
fn carriers_keep_pace_with_the_people_however_many_firms_share_a_row_on_gpu() -> Result<()> {
    let carriers_per_million = |people: u32| -> Result<u64> {
        let mut simulation = simulate(&Scenario::for_people(
            people,
            Detail {
                firms: GroupTarget::at_least_one(100),
                ..Detail::from(GroupTarget::at_least_one(2_000))
            },
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?)?;
        let worked = (0..10).try_fold(0, |worked, _| -> Result<u64> {
            next_day(&mut simulation)?;
            Ok(worked + simulation.snapshot.economy.transport_workers)
        })?;
        Ok(worked / u64::from(people / 1_000_000))
    };
    let [few, many] = [
        carriers_per_million(1_000_000)?,
        carriers_per_million(1_000_000_000)?,
    ];
    assert!(many * 2 > few, "{few} fell to {many}");
    Ok(())
}

#[test]
fn unions_fight_as_hard_however_many_firms_share_a_row_on_gpu() -> Result<()> {
    struct Unrest {
        killed: u64,
        strikers: u64,
        divided: u64,
    }
    let unrest = |firms: GroupTarget| -> Result<Unrest> {
        let mut simulation = simulate(&Scenario::for_people(
            1_000_000,
            Detail {
                firms,
                ..Detail::from(GroupTarget::at_least_one(10_000))
            },
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?)?;
        let calm = Unrest {
            killed: 0,
            strikers: 0,
            divided: 0,
        };
        (0..60).try_fold(calm, |so_far, _| {
            let state = next_day(&mut simulation)?;
            let rows = (0..state.actors.len()).filter(|&row| {
                state.get(Field::Dispute, row) == labor::Dispute::Strike as u64
                    && state.get(Field::StruckFirms, row)
                        < u64::from(state.actors.at(row).establishments.open)
            });
            Ok(Unrest {
                killed: so_far.killed + total(&state, Field::MarkedWorkers),
                strikers: so_far.strikers + simulation.snapshot.economy.labor.strikers,
                divided: so_far.divided + rows.count() as u64,
            })
        })
    };
    let alone = unrest(GroupTarget::EACH)?;
    let together = unrest(GroupTarget::at_least_one(1_000))?;
    assert_eq!(alone.divided, 0);
    assert!(together.divided > 0);
    assert!(alone.killed.min(alone.strikers) > 100);
    assert!(
        (alone.killed / 2..alone.killed * 2).contains(&together.killed),
        "{} {}",
        alone.killed,
        together.killed
    );
    assert!(
        together.strikers < 2 * alone.strikers,
        "{} {}",
        alone.strikers,
        together.strikers
    );
    Ok(())
}

#[test]
fn a_strike_fund_never_pays_out_more_than_it_holds_on_gpu() -> Result<()> {
    const EACH: u64 = 10;
    let scenario = Scenario::for_people(
        PEOPLE,
        Detail {
            firms: GroupTarget::at_least_one(60),
            ..Detail::from(GroupTarget::at_least_one(100))
        },
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut simulation = simulate(&scenario)?;
    let mut state = (0..5).try_fold(scenario.initial()?, |_, _| next_day(&mut simulation))?;
    let people = households(&state).collect::<Vec<_>>();
    let words = scenario.config().chapters() as usize * labor::CHAPTER_WORDS;
    let struck = (scenario.population_rows()..state.actors.len())
        .filter(|&row| {
            let members = state.get(Field::Workforce, row);
            state.actors.at(row).establishments.open > 2
                && members > 1
                && state.get(Field::Cash, row) > EACH * members
        })
        .collect::<Vec<_>>();
    people.iter().for_each(|&row| {
        state.crews[row * CREW_WORDS..][..CREW_SEATS * SEAT_WORDS]
            .chunks_exact_mut(SEAT_WORDS)
            .filter(|seat| seat[0] > 0)
            .for_each(|seat| seat[3] = seat[1]);
        let members = state.crews[row * CREW_WORDS..][..CREW_SEATS * SEAT_WORDS]
            .chunks_exact(SEAT_WORDS)
            .map(|seat| u64::from(seat[3]))
            .sum();
        state.set(Field::UnionMembers, row, members);
    });
    for &row in &struck {
        let members = state.get(Field::Workforce, row);
        let actor = state.actors.at(row);
        let unit = state.get(Field::WorkersPerPlot, row).max(1) as u32;
        state.actors.set(
            row,
            Actor {
                capacity: actor.capacity.min(unit * 2),
                establishments: Establishments {
                    open: 2,
                    closed: actor.establishments.closed + actor.establishments.open - 2,
                },
                ..actor
            },
        );
        [Field::Plan, Field::Slots]
            .into_iter()
            .for_each(|field| state.set(field, row, 0));
        let fund = EACH * members;
        let cash = state.get(Field::Cash, row) + state.get(Field::StrikeFund, row);
        state.set(Field::StrikeFund, row, fund);
        state.set(Field::Cash, row, cash - fund);
        state.set(Field::UnionMembers, row, members);
        let chapters = (row - scenario.population_rows()) * words;
        let wage = state.get(Field::Wage, row) as u32 + 1;
        state.chapters[chapters..][..labor::CHAPTER_WORDS].copy_from_slice(&[
            members as u32,
            labor::Dispute::Strike as u32,
            1,
            wage,
            0,
            0,
        ]);
    }
    assert!(!struck.is_empty());
    let mut simulation = resume_state(&scenario, &state)?;
    let after = next_day(&mut simulation)?;
    let paid = struck.iter().fold(0, |paid, &row| {
        let before = state.get(Field::StrikeFund, row);
        let left = after.get(Field::StrikeFund, row);
        assert!(
            left < 1 << 40,
            "row {row}: {before} fell to {}",
            left as i64
        );
        paid + before.saturating_sub(left)
    });
    assert!(paid > 0);
    Ok(())
}

#[test]
fn groups_in_use_stay_within_the_limit_however_many_people_invest_on_gpu() -> Result<()> {
    const MOST: u32 = 500;
    let scenario = Scenario::for_people(
        PEOPLE * 20,
        Detail {
            firms: GroupTarget::at_least_one(400),
            ..Detail::from(GroupTarget::at_least_one(MOST))
        },
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut simulation = simulate(&scenario)?;
    for _ in 0..90 {
        let state = next_day(&mut simulation)?;
        let used = households(&state)
            .filter(|&row| state.get(Field::LivingMembers, row) > 0)
            .count();
        assert!(used <= MOST as usize, "day {}: {used}", state.day);
        assert_eq!(
            total(&state, Field::LivingMembers),
            simulation.snapshot.population.living
        );
    }
    Ok(())
}
