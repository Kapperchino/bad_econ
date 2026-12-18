use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::*;
use bad_econ_simulation::{Simulation, Trace, runtime::SimulationCommand};
use std::ops::Range;

fn town(law: impl FnOnce(Legislation) -> Result<Legislation>) -> Result<Scenario> {
    settlement(3_000, 5, law)
}

fn settlement(
    people: u32,
    seed: u64,
    law: impl FnOnce(Legislation) -> Result<Legislation>,
) -> Result<Scenario> {
    let mut config = Scenario::for_people(
        people,
        CohortSizes::default(),
        Economy::Industrial,
        seed,
        Experiment::Baseline,
    )?
    .config()
    .clone();
    config.legislation = law(config.legislation)?;
    Scenario::new(config)
}

fn total(state: &State, field: Field, rows: Range<usize>) -> u64 {
    rows.map(|row| state.get(field, row)).sum()
}

fn everyone(state: &State) -> Range<usize> {
    0..state.actors.len()
}

fn firms(scenario: &Scenario, state: &State) -> Range<usize> {
    scenario.population_rows()..state.actors.len()
}

fn days(scenario: Scenario, count: usize) -> Result<Vec<State>> {
    let mut simulation = Simulation::new(scenario, support::device(64)?)?;
    (0..count)
        .map(|_| {
            simulation.advance()?;
            simulation.download()
        })
        .collect()
}

#[test]
fn enacted_law_waits_for_the_day_boundary_and_survives_checkpoints_on_gpu() -> Result<()> {
    let scenario = town(Ok)?;
    let reform = scenario
        .config()
        .legislation
        .enact(Statute::IncomeTax, 150)?
        .enact(Statute::IncomeFloor, 400)?
        .enact(Statute::Healthcare, 600)?
        .enact(Statute::WorkdayLimit, 480)?;
    let mut simulation = Simulation::new(scenario, support::device(64)?)?;
    simulation.advance()?;
    simulation.phase(Phase::Opening, Trace::Discard)?;
    assert!(
        simulation
            .command(SimulationCommand::Enact(reform))
            .is_err()
    );
    Phase::ALL
        .into_iter()
        .skip(1)
        .try_for_each(|phase| simulation.phase(phase, Trace::Discard).map(drop))?;
    simulation.command(SimulationCommand::Enact(reform))?;
    assert_eq!(simulation.legislation(), reform);
    let checkpoint: Checkpoint =
        serde_json::from_slice(&serde_json::to_vec(&simulation.checkpoint()?)?)?;
    let mut restored = Simulation::from_checkpoint(checkpoint, support::device(64)?)?;
    assert_eq!(restored.legislation(), reform);
    for _ in 0..3 {
        simulation.advance()?;
        restored.advance()?;
        assert_eq!(
            simulation.download()?.digest(),
            restored.download()?.digest()
        );
    }
    let state = simulation.download()?;
    assert!(total(&state, Field::PublicRevenue, everyone(&state)) > 0);
    Ok(())
}

#[test]
fn taxes_fill_one_public_fund_that_pays_every_programme_on_gpu() -> Result<()> {
    let scenario = town(|law| {
        law.enact(Statute::IncomeTax, 200)?
            .enact(Statute::CorporateTax, 200)?
            .enact(Statute::IncomeFloor, 600)?
            .enact(Statute::Pensions, 300)?
            .enact(Statute::UnemploymentBenefit, 1_000)?
            .enact(Statute::Healthcare, 1_000)
    })?;
    let households = 0..scenario.population_rows();
    let states = days(scenario, 4)?;
    for state in &states {
        let revenue = total(state, Field::PublicRevenue, everyone(state));
        let benefits = total(state, Field::PoorRelief, everyone(state));
        let wages = total(state, Field::PublicWages, everyone(state));
        let funds = total(state, Field::PublicFunds, everyone(state));
        assert_eq!(revenue, benefits + wages + funds);
    }
    let last = states.last().expect("simulated days");
    assert!(total(last, Field::PoorRelief, households.clone()) > 0);
    assert!(total(last, Field::MedicalCare, households) > 0);
    Ok(())
}

#[test]
fn the_poor_rate_only_raises_what_the_public_funds_cannot_cover_on_gpu() -> Result<()> {
    let rated = |law: Legislation| -> Result<u64> {
        let scenario = town(|_| Ok(law))?;
        let state = days(scenario.clone(), 1)?.remove(0);
        Ok(total(&state, Field::PoorRate, firms(&scenario, &state)))
    };
    let relief = Legislation::poor_law().enact(Statute::IncomeFloor, 800)?;
    let untaxed = rated(relief)?;
    let taxed = rated(relief.enact(Statute::IncomeTax, 300)?)?;
    let unrated = rated(relief.enact(Statute::PoorRate, 0)?)?;
    assert!(untaxed > 0);
    assert!(taxed < untaxed, "taxed {taxed} untaxed {untaxed}");
    assert_eq!(unrated, 0);
    Ok(())
}

#[test]
fn corporate_tax_takes_its_share_of_daily_profit_before_dividends_on_gpu() -> Result<()> {
    let scenario = town(|_| Legislation::default().enact(Statute::CorporateTax, 300))?;
    let state = days(scenario.clone(), 1)?.remove(0);
    let households = 0..scenario.population_rows();
    assert_eq!(total(&state, Field::PublicRevenue, households), 0);
    let taxed = firms(&scenario, &state)
        .filter(|&firm| state.get(Field::PublicRevenue, firm) > 0)
        .count();
    assert!(taxed > 0);
    for firm in firms(&scenario, &state) {
        let tax = state.get(Field::PublicRevenue, firm);
        let profit = (state.get(Field::BusinessClosingCash, firm) + tax)
            .saturating_sub(state.get(Field::BusinessOpeningCash, firm));
        assert_eq!(tax, profit * 300 / 1000, "firm {firm}");
        assert_eq!(state.get(Field::PublicFunds, firm), tax, "firm {firm}");
    }
    Ok(())
}

#[test]
fn a_minimum_wage_floors_every_posted_wage_on_gpu() -> Result<()> {
    let scenario = town(|law| law.enact(Statute::MinimumWage, 20))?;
    let state = days(scenario.clone(), 1)?.remove(0);
    let staffed = firms(&scenario, &state)
        .filter(|&firm| state.get(Field::LaborMinutes, firm) > 0)
        .collect::<Vec<_>>();
    assert!(!staffed.is_empty());
    for firm in staffed {
        assert!(state.get(Field::Wage, firm) >= 20, "firm {firm}");
    }
    Ok(())
}

#[test]
fn lowering_the_working_age_counts_older_children_as_workers_on_gpu() -> Result<()> {
    let workers = |age: u32| -> Result<(u64, u64)> {
        let scenario = town(|law| law.enact(Statute::ChildLabor, age))?;
        let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
        simulation.advance()?;
        let state = simulation.download()?;
        Ok((
            total(
                &state,
                Field::EligibleWorkers,
                0..scenario.population_rows(),
            ),
            simulation.snapshot.population.dependents,
        ))
    };
    let (customary, dependents) = workers(15)?;
    let (factory, fewer) = workers(10)?;
    let (schooled, more) = workers(17)?;
    assert!(factory > customary);
    assert!(fewer < dependents);
    assert!(schooled < customary);
    assert!(more > dependents);
    Ok(())
}

#[test]
fn labour_protection_raises_firms_to_the_safety_standard_on_gpu() -> Result<()> {
    let scenario = town(|law| law.enact(Statute::LaborProtection, 900))?;
    let state = days(scenario.clone(), 2)?.remove(1);
    let provided = firms(&scenario, &state)
        .map(|firm| state.get(Field::SafetyProvision, firm))
        .filter(|&safety| safety > 0)
        .collect::<Vec<_>>();
    assert!(!provided.is_empty());
    assert!(provided.iter().all(|&safety| safety >= 900));
    Ok(())
}

#[test]
fn union_protection_stops_firms_cutting_wages_on_gpu() -> Result<()> {
    let cuts = |protection: u32| -> Result<usize> {
        let scenario = town(|law| law.enact(Statute::UnionProtection, protection))?;
        let states = days(scenario.clone(), 10)?;
        Ok(states
            .windows(2)
            .map(|pair| {
                firms(&scenario, &pair[0])
                    .filter(|&firm| pair[1].get(Field::Wage, firm) < pair[0].get(Field::Wage, firm))
                    .count()
            })
            .sum())
    };
    let open = cuts(0)?;
    let closed = cuts(1000)?;
    assert!(open > 0);
    assert!(closed < open, "protected {closed} unprotected {open}");
    Ok(())
}

#[test]
fn funded_healthcare_cuts_deaths_from_illness_on_gpu() -> Result<()> {
    let deaths = |care: u32| -> Result<u64> {
        let mut config = Scenario::for_people(
            30_000,
            CohortSizes::default(),
            Economy::Industrial,
            9,
            Experiment::Baseline,
        )?
        .config()
        .clone();
        config.legislation = config
            .legislation
            .enact(Statute::IncomeTax, 300)?
            .enact(Statute::Healthcare, care)?;
        let mut simulation = Simulation::new(Scenario::new(config)?, support::device(64)?)?;
        (0..10).try_for_each(|_| simulation.advance())?;
        Ok(simulation.snapshot.population.deaths[demography::DeathCause::Background])
    };
    let uncared = deaths(0)?;
    let cared = deaths(1000)?;
    assert!(uncared > 0);
    assert!(cared < uncared, "cared {cared} uncared {uncared}");
    Ok(())
}

fn audited(scenario: &Scenario, simulation: &mut Simulation) -> Result<State> {
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(
        simulation.snapshot,
        ObservationSnapshot::from_state(scenario, &state)?
    );
    Ok(state)
}

fn employers(state: &State) -> impl Iterator<Item = (usize, usize)> + '_ {
    everyone(state).filter_map(|household| {
        state
            .assigned(Field::Employer, household)
            .row()
            .filter(|_| state.get(Field::Hours, household) > 0)
            .map(|firm| (household, firm))
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Workshop {
    worked: u64,
    finished: u64,
    banked: u64,
}

impl Workshop {
    fn of(state: &State, firm: usize) -> Self {
        let labor = state.get(Field::LaborMinutes, firm);
        let workers = state.get(Field::Plan, firm) - state.get(Field::Slots, firm);
        Self {
            worked: workers * state.shift_minutes(firm),
            finished: state.get(Field::BatchesFinished, firm)
                * labor
                * state.get(Field::BatchCrew, firm).max(1),
            banked: state.get(Field::BatchWork, firm),
        }
    }
}

fn works(scenario: &Scenario, state: &State) -> Vec<usize> {
    (scenario.population_rows()..scenario.actors())
        .filter(|&firm| state.actors.at(firm).kind != ActorKind::Firm(Good::Railway))
        .collect()
}

#[test]
fn a_workday_limit_shortens_shifts_and_keeps_every_minute_of_batch_work_on_gpu() -> Result<()> {
    let customary = town(Ok)?;
    let scenario = town(|law| law.enact(Statute::WorkdayLimit, 480))?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let mut free = Simulation::new(customary.clone(), support::device(64)?)?;
    let longest = |state: &State| {
        employers(state)
            .map(|(household, _)| {
                state.get(Field::Hours, household) / state.get(Field::Employed, household)
            })
            .max()
    };
    assert!(longest(&audited(&customary, &mut free)?) > Some(480));
    let mut before = scenario.initial()?;
    let mut unfinished = 0;
    for _ in 0..8 {
        let state = audited(&scenario, &mut simulation)?;
        assert_eq!(longest(&state), Some(480));
        for (household, firm) in employers(&state) {
            assert_eq!(
                state.get(Field::Hours, household),
                state.get(Field::Employed, household) * state.shift_minutes(firm)
            );
        }
        for firm in works(&scenario, &state) {
            let day = Workshop::of(&state, firm);
            let held = before.get(Field::BatchWork, firm);
            assert_eq!(held + day.worked, day.finished + day.banked, "firm {firm}");
            unfinished += day.banked;
        }
        before = state;
    }
    assert!(unfinished > 0);
    Ok(())
}

#[test]
fn businesses_relay_shifts_only_within_their_opening_hours_on_gpu() -> Result<()> {
    let scenario = settlement(6_000, 7, |law| law.enact(Statute::WorkdayLimit, 480))?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let mut relayed = Vec::new();
    for _ in 0..6 {
        let state = audited(&scenario, &mut simulation)?;
        for firm in firms(&scenario, &state) {
            let get = |field| state.get(field, firm);
            let positions = u64::from(state.actors.at(firm).capacity);
            let merchant = enterprise::EnterpriseModel::at(&state, firm).is_merchant();
            let day = state.business_day(firm);
            let shift = state.shift_minutes(firm);
            assert!(shift <= 480);
            if !merchant && positions > 0 && get(Field::LaborMinutes) > 480 {
                assert!(day.turns(shift) * shift <= get(Field::OpeningMinutes));
                assert!(
                    get(Field::BatchesFinished) * get(Field::BatchCrew).max(1) <= positions,
                    "firm {firm} outran its customary day"
                );
            }
            if get(Field::Plan) > positions {
                relayed.push((state.actors.at(firm).kind, merchant));
            }
        }
    }
    let relays = |good| relayed.contains(&(ActorKind::Firm(good), false));
    assert!(
        relays(Good::Bread),
        "a bakehouse open 18 hours changes shifts"
    );
    assert!(
        relays(Good::Coal),
        "a colliery open 12 hours changes shifts"
    );
    assert!(
        !relays(Good::Cloth),
        "a mill shuts at six under the 1850 Act"
    );
    assert!(!relays(Good::Construction), "builders stop after ten hours");
    assert!(relayed.iter().any(|&(_, merchant)| merchant), "shops relay");
    Ok(())
}

#[test]
fn lifting_the_workday_limit_restores_full_shifts_and_finishes_started_batches_on_gpu() -> Result<()>
{
    let scenario = town(|law| law.enact(Statute::WorkdayLimit, 360))?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let mut before = audited(&scenario, &mut simulation)?;
    for _ in 0..2 {
        before = audited(&scenario, &mut simulation)?;
    }
    let started = works(&scenario, &before)
        .into_iter()
        .filter(|&firm| before.get(Field::BatchWork, firm) > 0)
        .collect::<Vec<_>>();
    assert!(!started.is_empty());
    let free = simulation
        .legislation()
        .enact(Statute::WorkdayLimit, shifts::MAXIMUM_WORKDAY)?;
    simulation.command(SimulationCommand::Enact(free))?;
    let after = audited(&scenario, &mut simulation)?;
    assert!(employers(&after).any(|(household, firm)| {
        after.get(Field::LaborMinutes, firm) > 480
            && after.get(Field::Hours, household)
                == after.get(Field::Employed, household) * after.get(Field::LaborMinutes, firm)
    }));
    for firm in works(&scenario, &after) {
        let day = Workshop::of(&after, firm);
        assert_eq!(
            before.get(Field::BatchWork, firm) + day.worked,
            day.finished + day.banked,
            "firm {firm}"
        );
        [
            Field::BasicLaborMinutes,
            Field::BasicFirstInputTicks,
            Field::BasicSecondInputTicks,
            Field::BasicOutputTicks,
        ]
        .into_iter()
        .for_each(|field| assert_eq!(before.get(field, firm), after.get(field, firm)));
    }
    Ok(())
}

#[test]
fn medical_officers_leave_the_labour_market_and_are_paid_before_benefits_on_gpu() -> Result<()> {
    let scenario = town(|law| {
        law.enact(Statute::IncomeTax, 200)?
            .enact(Statute::IncomeFloor, 800)?
            .enact(Statute::Healthcare, 1_000)
    })?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let mut salaries = 0;
    for _ in 0..4 {
        let state = audited(&scenario, &mut simulation)?;
        let sum = |field| total(&state, field, everyone(&state));
        let officers = sum(Field::MedicalOfficers);
        let minutes = sum(Field::MedicalMinutes);
        salaries += sum(Field::PublicPay);
        assert!(officers > 0);
        assert!(minutes > 0 && minutes <= officers * 600);
        assert_eq!(salaries, sum(Field::PublicWages));
        assert_eq!(simulation.snapshot.public_wages, salaries);
        assert_eq!(
            simulation.snapshot.population.occupations[demography::Occupation::MedicalOfficer],
            officers
        );
        for household in 0..scenario.population_rows() {
            let get = |field| state.get(field, household);
            assert!(get(Field::Employed) <= get(Field::EligibleWorkers));
            assert_eq!(
                get(Field::PublicPay) * minutes,
                get(Field::MedicalMinutes) * sum(Field::PublicPay)
            );
        }
        let claims = sum(Field::PublicClaims);
        assert!(claims > 0);
    }
    Ok(())
}

#[test]
fn care_follows_the_minutes_officers_work_and_ends_with_repeal_on_gpu() -> Result<()> {
    let scenario = town(|law| {
        law.enact(Statute::IncomeTax, 300)?
            .enact(Statute::Healthcare, 1_000)
    })?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let posts = |state: &State| total(state, Field::MedicalOfficers, everyone(state));
    let mut states = Vec::new();
    for coverage in [1_000, 500, 0] {
        let law = simulation
            .legislation()
            .enact(Statute::Healthcare, coverage)?;
        simulation.command(SimulationCommand::Enact(law))?;
        let state = audited(&scenario, &mut simulation)?;
        let minutes = total(&state, Field::MedicalMinutes, everyone(&state));
        let care = total(&state, Field::MedicalCare, everyone(&state));
        let people = scenario
            .config()
            .people
            .map_or(0, |people| u64::from(people) + 100);
        assert!(care <= minutes);
        assert!(care <= people * 10 * u64::from(coverage) / 1_000);
        assert!(minutes < care + 600 + people);
        states.push(state);
    }
    let [full, half, none] = states.as_slice() else {
        panic!("three laws ran");
    };
    assert!(posts(full) > posts(half));
    assert!(posts(half) > 0);
    assert_eq!(posts(none), 0);
    assert_eq!(total(none, Field::PublicPay, everyone(none)), 0);
    Ok(())
}

#[test]
fn an_unfunded_health_service_appoints_nobody_on_gpu() -> Result<()> {
    let scenario = town(|_| Legislation::default().enact(Statute::Healthcare, 1_000))?;
    for state in days(scenario, 3)? {
        assert_eq!(total(&state, Field::MedicalOfficers, everyone(&state)), 0);
        assert_eq!(total(&state, Field::MedicalCare, everyone(&state)), 0);
    }
    Ok(())
}

#[test]
fn the_workday_limit_binds_medical_officers_too_on_gpu() -> Result<()> {
    let staff = |limit: u32| -> Result<(u64, u64)> {
        let scenario = town(|law| {
            law.enact(Statute::IncomeTax, 300)?
                .enact(Statute::Healthcare, 1_000)?
                .enact(Statute::WorkdayLimit, limit)
        })?;
        let state = days(scenario, 1)?.remove(0);
        Ok((
            total(&state, Field::MedicalOfficers, everyone(&state)),
            total(&state, Field::MedicalMinutes, everyone(&state)),
        ))
    };
    let (customary, long) = staff(shifts::MAXIMUM_WORKDAY)?;
    let (limited, short) = staff(360)?;
    assert_eq!(long, customary * 600);
    assert_eq!(short, limited * 360);
    assert!(limited > customary);
    Ok(())
}

#[test]
fn a_registered_person_can_hold_the_parish_medical_post_on_gpu() -> Result<()> {
    let mut config: ScenarioConfig =
        serde_json::from_str(include_str!("../scenarios/property.json"))?;
    config.legislation = config
        .legislation
        .enact(Statute::IncomeTax, 400)?
        .enact(Statute::Healthcare, 1_000)?;
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    audited(&scenario, &mut simulation)?;
    let state = audited(&scenario, &mut simulation)?;
    let household = everyone(&state)
        .find(|&row| state.get(Field::MedicalOfficers, row) == 1)
        .expect("a medical officer");
    let officer = &state.people[state.get(Field::Worker, household) as usize];
    assert_eq!(officer.employer, None);
    assert!(u64::from(officer.work_minutes) >= state.get(Field::MedicalMinutes, household));
    assert!(state.get(Field::MedicalMinutes, household) > 0);
    assert_eq!(state.get(Field::Employed, household), 0);
    Ok(())
}

#[test]
fn nobody_works_more_than_fourteen_hours_a_day_on_gpu() -> Result<()> {
    let longest = u64::from(shifts::MAXIMUM_WORKDAY);
    let scenario = settlement(6_000, 7, |law| {
        law.enact(Statute::IncomeTax, 200)?
            .enact(Statute::Healthcare, 1_000)
    })?;
    assert!(u64::from(scenario.config().work_cap) > longest);
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let mut full_days = 0;
    for _ in 0..8 {
        let state = audited(&scenario, &mut simulation)?;
        for household in 0..scenario.population_rows() {
            let get = |field| state.get(field, household);
            let workers = get(Field::EligibleWorkers) + get(Field::MedicalOfficers);
            let worked = [
                Field::Hours,
                Field::MedicalMinutes,
                Field::HomeMinutes,
                Field::CartageMinutes,
                Field::ResearchMinutes,
            ]
            .into_iter()
            .map(get)
            .sum::<u64>();
            assert!(
                worked + get(Field::Time) <= workers * longest,
                "household {household} has {workers} workers, {worked} worked"
            );
            full_days += u64::from(
                get(Field::Hours) == get(Field::Employed) * longest && get(Field::Employed) > 0,
            );
        }
    }
    assert!(
        full_days > 0,
        "bakers and shop workers still reach fourteen hours"
    );
    Ok(())
}
