use super::fixtures::{Households, ScenarioFixture, resume_state};
use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::{
    labor::{Dispute, EmployerTactic, LaborRelations, UnionStanding},
    *,
};
use bad_econ_simulation::{Simulation, Trace};

const HANDS: usize = 8;
const OUTSIDERS: usize = 4;
const HOUSEHOLDS: usize = HANDS + OUTSIDERS;
const WORKS: usize = HOUSEHOLDS;
const OWNER: usize = HOUSEHOLDS - 1;
const WAGE: u64 = 100;
const SHIFT: u64 = 400;
const MORNING: [Phase; 2] = [Phase::Opening, Phase::Observation];
const HIRING: [Phase; 4] = [
    Phase::Opening,
    Phase::Observation,
    Phase::Proposal,
    Phase::Commitment,
];

struct Works {
    scenario: Scenario,
    opening: State,
}

impl Works {
    fn new(labor: LaborRelations) -> Result<Self> {
        let mut config = ScenarioFixture::baseline(HOUSEHOLDS as u32, 1, Experiment::Concentrated)?
            .stable_population()
            .without_famine()
            .without_cold()
            .without_entrepreneurs()
            .retained_profits()
            .fixed_forecasts()
            .fixed_prices()
            .config();
        let position = Position { x: 0, y: 0 };
        config.economy = Economy::Industrial;
        config.household_production = enterprise::HouseholdProduction::industrial();
        config.land_access = Some(enterprise::LandAccess {
            total_plots: 0,
            allocations: Vec::new(),
        });
        config.coverage = 30;
        config.labor = Some(labor);
        config.resources = ResourceMap::Explicit {
            regions: vec![ResourceRegion::new(
                Good::Wood,
                position,
                Position {
                    x: config.map_size,
                    y: config.map_size,
                },
                config.map_size,
            )?],
        };
        config.population = Some(Population {
            households: Households {
                position,
                cash: 100_000,
                inventories: Good::food([0; 3]),
            }
            .seeds(1..=HOUSEHOLDS as u64),
            firms: (0..3)
                .map(|firm| FirmSeed {
                    identity: Identity((HOUSEHOLDS + firm + 1) as u64),
                    position,
                    owner: Identity(HOUSEHOLDS as u64),
                    good: Good::Wood,
                    cash: [100_000_000, 0, 0][firm],
                    inventories: Good::food([0; 3]),
                    capacity: [HANDS as u32, 1, 1][firm],
                    technique: Technique::new(400, 0, 1).expect("wood technique"),
                    wage: 100,
                    price: 1000,
                })
                .collect(),
        });
        let scenario = Scenario::new(config)?;
        let mut opening = scenario.initial()?;
        (0..HANDS).for_each(|hand| {
            opening.set(Field::Job, hand, WORKS as u64 + 1);
            opening.set(Field::JobDaysRemaining, hand, 10);
        });
        opening.set(Field::Demand, WORKS, 1_000);
        opening.set(Field::Plan, WORKS, HANDS as u64);
        Ok(Self { scenario, opening })
    }

    fn seeded(labor: LaborRelations, seed: u64) -> Result<Self> {
        let works = Self::new(labor)?;
        let mut config = works.scenario.config().clone();
        config.seed = seed;
        Ok(Self {
            scenario: Scenario::new(config)?,
            ..works
        })
    }

    fn under(mut self, law: Legislation) -> Result<Self> {
        let mut config = self.scenario.config().clone();
        config.legislation = law;
        self.scenario = Scenario::new(config)?;
        self.opening.legislation = law;
        Ok(self)
    }

    fn organized(mut self, members: std::ops::Range<usize>) -> Self {
        members.for_each(|household| {
            self.opening.set_code(household, UnionStanding::Member);
        });
        self
    }

    fn aggrieved(mut self) -> Self {
        (0..HANDS).for_each(|hand| self.opening.set(Field::Grievance, hand, 1000));
        self
    }

    fn run(&self) -> Result<Simulation> {
        resume_state(&self.scenario, &self.opening)
    }

    fn after(&self, phases: &[Phase]) -> Result<State> {
        let mut simulation = self.run()?;
        phases
            .iter()
            .try_for_each(|&phase| simulation.phase(phase, Trace::Record).map(drop))?;
        simulation.download()
    }

    fn morning(&self) -> Result<State> {
        self.after(&MORNING)
    }
}

fn standings(state: &State) -> Result<Vec<UnionStanding>> {
    (0..HOUSEHOLDS).map(|row| state.code(row)).collect()
}

fn count(state: &State, standing: UnionStanding) -> Result<usize> {
    Ok(standings(state)?
        .into_iter()
        .filter(|&held| held == standing)
        .count())
}

fn at_work(state: &State, rows: std::ops::Range<usize>) -> Vec<usize> {
    rows.filter(|&row| state.assigned(Field::Employer, row).row() == Some(WORKS))
        .collect()
}

fn total(state: &State, field: Field) -> u64 {
    (0..state.actors.len())
        .map(|row| state.get(field, row))
        .sum()
}

fn bitter(hostile: u32, ruthless: u32) -> LaborRelations {
    LaborRelations {
        organizing: PerMille::ZERO,
        dues: PerMille::ZERO,
        informers: PerMille::ZERO,
        hostile_owners: PerMille::literal(hostile),
        ruthless_owners: PerMille::literal(ruthless),
        ..LaborRelations::default()
    }
}

#[test]
fn aggrieved_workers_organize_until_fear_silences_them_on_gpu() -> Result<()> {
    let joined = |intimidation: u64| -> Result<usize> {
        let mut works = Works::new(LaborRelations {
            organizing: PerMille::WHOLE,
            militancy: PerMille::WHOLE,
            ..LaborRelations::default()
        })?
        .aggrieved();
        works.opening.set(Field::Workforce, WORKS, HANDS as u64);
        works.opening.set(Field::UnionMembers, WORKS, HANDS as u64);
        works.opening.set(Field::Intimidation, WORKS, intimidation);
        let state = works.morning()?;
        let members = count(&state, UnionStanding::Member)?;
        assert_eq!(state.get(Field::Workforce, WORKS), HANDS as u64);
        assert_eq!(state.get(Field::UnionMembers, WORKS), members as u64);
        Ok(members)
    };
    assert!(joined(0)? > HANDS / 2);
    assert_eq!(joined(1000)?, 0);
    Ok(())
}

#[test]
fn a_tolerant_owner_shuts_the_gates_and_hungry_strikers_give_in_on_gpu() -> Result<()> {
    let mut works = Works::new(bitter(0, 0))?.organized(0..HANDS).aggrieved();
    let bread = works.opening.get(Field::FoodPrice, 0).max(450);
    for hand in 0..HANDS {
        let cash = works.opening.get(Field::Cash, hand);
        works.opening.set(Field::Cash, hand, 2 * bread);
        works.opening.set(
            Field::Cash,
            WORKS,
            works.opening.get(Field::Cash, WORKS) + cash - 2 * bread,
        );
    }
    let state = works.after(&HIRING)?;
    assert_eq!(state.code::<Dispute>(WORKS)?, Dispute::Strike);
    assert_eq!(
        state.code::<EmployerTactic>(WORKS)?,
        EmployerTactic::Tolerate
    );
    assert_eq!(count(&state, UnionStanding::Striking)?, HANDS);
    assert!(at_work(&state, 0..HOUSEHOLDS).is_empty());

    let mut simulation = works.run()?;
    simulation.advance()?;
    works.opening = simulation.download()?;
    for hand in 0..HANDS {
        let cash = works.opening.get(Field::Cash, hand);
        works.opening.set(Field::Cash, hand, 0);
        works.opening.set(
            Field::Cash,
            WORKS,
            works.opening.get(Field::Cash, WORKS) + cash,
        );
    }
    let mut simulation = works.run()?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(count(&state, UnionStanding::Unorganized)?, HOUSEHOLDS);
    assert_eq!(at_work(&state, 0..HANDS).len(), HANDS);
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(state.code::<Dispute>(WORKS)?, Dispute::Defeat);
    Ok(())
}

#[test]
fn the_parish_feeds_the_unemployed_but_not_strikers_on_gpu() -> Result<()> {
    let law = Legislation::poor_law().enact(Statute::UnemploymentBenefit, 1_000)?;
    let mut works = Works::new(bitter(0, 0))?
        .under(law)?
        .organized(0..HANDS)
        .aggrieved();
    for household in 0..HOUSEHOLDS {
        let cash = works.opening.get(Field::Cash, household);
        let till = works.opening.get(Field::Cash, WORKS);
        works.opening.set(Field::Cash, household, 900);
        works.opening.set(Field::Cash, WORKS, till + cash - 900);
    }
    let state = works.after(&[
        Phase::Opening,
        Phase::Observation,
        Phase::Proposal,
        Phase::Commitment,
        Phase::WorkPayment,
    ])?;
    assert_eq!(count(&state, UnionStanding::Striking)?, HANDS);
    for hand in 0..HANDS {
        assert_eq!(state.get(Field::PoorRelief, hand), 0);
    }
    for outsider in HANDS..OWNER {
        assert!(state.get(Field::PoorRelief, outsider) > 1_000);
    }
    Ok(())
}

#[test]
fn strikebreakers_cross_the_picket_line_by_the_day_and_union_members_do_not_on_gpu() -> Result<()> {
    let works = Works::new(bitter(1000, 0))?
        .organized(0..HANDS + 1)
        .aggrieved();
    let mut simulation = works.run()?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(
        state.code::<EmployerTactic>(WORKS)?,
        EmployerTactic::Strikebreak
    );
    assert_eq!(
        at_work(&state, 0..HOUSEHOLDS),
        (HANDS + 1..HOUSEHOLDS).collect::<Vec<_>>()
    );
    for breaker in HANDS + 1..HOUSEHOLDS {
        assert_eq!(state.get(Field::Job, breaker), 0);
    }
    for hand in 0..HANDS {
        assert_eq!(state.assigned(Field::Job, hand).row(), Some(WORKS));
    }
    let labor = &simulation.snapshot.economy.labor;
    assert_eq!(labor.strikers, HANDS as u64);
    assert_eq!(labor.strikebreakers, OUTSIDERS as u64 - 1);
    assert_eq!(labor.disputes[Dispute::Strike], 1);
    Ok(())
}

#[test]
fn strikebreakers_let_a_hostile_owner_hold_out_longer_before_signing_on_gpu() -> Result<()> {
    let signed_on = |organized: usize| -> Result<u64> {
        let works = Works::new(bitter(1000, 0))?
            .organized(0..organized)
            .aggrieved();
        let mut simulation = works.run()?;
        let state = (0..30).try_fold(works.opening.clone(), |state, _| {
            match state.code::<Dispute>(WORKS)? {
                Dispute::Agreement => Ok(state),
                _ => {
                    simulation.advance()?;
                    simulation.download()
                }
            }
        })?;
        assert_eq!(state.code::<Dispute>(WORKS)?, Dispute::Agreement);
        assert_eq!(state.get(Field::AgreedWage, WORKS), WAGE + WAGE / 10);
        assert_eq!(at_work(&state, 0..HANDS).len(), HANDS);
        assert_eq!(count(&state, UnionStanding::Striking)?, 0);
        simulation.advance()?;
        simulation.advance()?;
        assert_eq!(
            simulation.download()?.get(Field::Wage, WORKS),
            WAGE + WAGE / 10
        );
        Ok(state.day)
    };
    assert_eq!(signed_on(HOUSEHOLDS)?, 11);
    assert_eq!(signed_on(HANDS)?, 20);
    Ok(())
}

#[test]
fn informers_get_members_dismissed_and_blacklisted_on_gpu() -> Result<()> {
    let works = Works::new(LaborRelations {
        informers: PerMille::WHOLE,
        blacklist_days: 1,
        ..bitter(1000, 0)
    })?
    .organized(0..HANDS);
    let mut simulation = works.run()?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(count(&state, UnionStanding::Blacklisted)?, HANDS);
    assert_eq!(
        at_work(&state, 0..HOUSEHOLDS),
        (HANDS..HOUSEHOLDS).collect::<Vec<_>>()
    );
    for hand in 0..HANDS {
        assert_eq!(state.get(Field::Job, hand), 0);
    }
    assert_eq!(simulation.snapshot.economy.labor.blacklisted, HANDS as u64);
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(count(&state, UnionStanding::Blacklisted)?, 0);
    assert_eq!(at_work(&state, 0..HOUSEHOLDS).len(), HANDS);
    Ok(())
}

#[test]
fn union_protection_keeps_members_in_their_jobs_on_gpu() -> Result<()> {
    let dismissed = |protection: u32| -> Result<usize> {
        let state = Works::new(LaborRelations {
            informers: PerMille::WHOLE,
            ..bitter(1000, 0)
        })?
        .under(Legislation::default().enact(Statute::UnionProtection, protection)?)?
        .organized(0..HANDS)
        .morning()?;
        assert_eq!(state.code::<EmployerTactic>(WORKS)?, EmployerTactic::Bust);
        count(&state, UnionStanding::Blacklisted)
    };
    assert_eq!(dismissed(0)?, HANDS);
    assert_eq!(dismissed(1000)?, 0);
    Ok(())
}

#[test]
fn union_protection_defends_wages_only_where_a_union_exists_on_gpu() -> Result<()> {
    let wage = |members: usize| -> Result<u64> {
        let works = Works::new(bitter(0, 0))?
            .under(Legislation::default().enact(Statute::UnionProtection, 1000)?)?
            .organized(0..members);
        let mut simulation = works.run()?;
        simulation.advance()?;
        let state = simulation.download()?;
        assert_eq!(state.code::<Dispute>(WORKS)?, Dispute::Peace);
        Ok(state.get(Field::Wage, WORKS))
    };
    assert!(wage(0)? < WAGE);
    assert!(wage(HANDS)? > WAGE);
    Ok(())
}

#[test]
fn a_ruthless_owner_kills_only_when_likely_to_get_away_with_it_on_gpu() -> Result<()> {
    let works = |protection: u32| -> Result<Works> {
        let labor = LaborRelations {
            demand: PerMille::WHOLE,
            agreement_days: 365,
            ..bitter(1000, 1000)
        };
        let law = Legislation::default().enact(Statute::LaborProtection, protection)?;
        Ok(Works::new(labor)?.under(law)?.organized(0..HANDS))
    };
    for protection in [450, 900] {
        let state = works(protection)?.morning()?;
        assert_eq!(state.code::<EmployerTactic>(WORKS)?, EmployerTactic::Bust);
        assert_eq!(total(&state, Field::MarkedWorkers), 0);
    }
    let works = works(0)?;
    let mut simulation = works.run()?;
    let state = (0..20).try_fold(works.opening.clone(), |state, _| {
        match total(&state, Field::MarkedWorkers) {
            0 => {
                simulation.advance()?;
                simulation.download()
            }
            _ => Ok(state),
        }
    })?;
    let killed = total(&state, Field::MarkedWorkers);
    assert!(killed > 0);
    let population = &simulation.snapshot.population;
    assert_eq!(population.deaths[demography::DeathCause::Violence], killed);
    assert_eq!(population.living, HOUSEHOLDS as u64 - killed);
    assert!(state.get(Field::Intimidation, WORKS) >= 300);
    assert!(state.get(Field::Notoriety, WORKS) >= 200);
    assert_eq!(state.get(Field::LivingMembers, OWNER), 1);
    Ok(())
}

#[test]
fn a_murder_that_is_solved_hangs_the_owner_and_compensates_the_bereaved_on_gpu() -> Result<()> {
    let labor = LaborRelations {
        demand: PerMille::WHOLE,
        agreement_days: 365,
        compensation_days: 30,
        ..bitter(1000, 1000)
    };
    let hanged = (1..40u64).try_fold(None, |found, seed| match found {
        Some(_) => anyhow::Ok(found),
        None => {
            let works = Works::seeded(labor, seed)?
                .under(Legislation::default().enact(Statute::LaborProtection, 300)?)?
                .organized(0..HANDS);
            let state = works.morning()?;
            Ok((state.get(Field::Notoriety, WORKS) == 1000).then_some((works, state)))
        }
    })?;
    let (works, state) = hanged.expect("one of the murders is solved");
    let victims = (0..HANDS)
        .filter(|&hand| state.get(Field::MarkedWorkers, hand) > 0)
        .collect::<Vec<_>>();
    assert!(!victims.is_empty());
    for &victim in &victims {
        assert_eq!(
            state.get(Field::Cash, victim),
            works.opening.get(Field::Cash, victim) + 30 * WAGE * SHIFT
        );
    }
    assert_eq!(state.get(Field::MarkedWorkers, OWNER), 1);
    assert_eq!(state.code::<Dispute>(WORKS)?, Dispute::Agreement);
    assert_eq!(
        state.code::<EmployerTactic>(WORKS)?,
        EmployerTactic::Tolerate
    );
    assert_eq!(state.get(Field::Intimidation, WORKS), 0);
    let mut simulation = works.run()?;
    simulation.advance()?;
    let night = simulation.download()?;
    assert_eq!(night.get(Field::LivingMembers, OWNER), 0);
    assert_eq!(
        simulation.snapshot.population.deaths[demography::DeathCause::Violence],
        victims.len() as u64 + 1
    );
    Ok(())
}

#[test]
fn dues_fill_the_strike_fund_and_a_broken_union_forfeits_it_on_gpu() -> Result<()> {
    let labor = LaborRelations {
        dues: PerMille::literal(20),
        ..bitter(0, 0)
    };
    for (limit, shift) in [(shifts::MAXIMUM_WORKDAY, SHIFT), (360, 300)] {
        let works = Works::new(labor)?
            .under(Legislation::default().enact(Statute::WorkdayLimit, limit)?)?
            .organized(0..HANDS);
        let state = works.morning()?;
        let dues = WAGE * shift / 50;
        assert_eq!(state.get(Field::StrikeFund, WORKS), dues * HANDS as u64);
        for hand in 0..HANDS {
            assert_eq!(
                state.get(Field::Cash, hand),
                works.opening.get(Field::Cash, hand) - dues
            );
        }
    }
    let mut forfeited = Works::new(labor)?;
    forfeited.opening.set(Field::StrikeFund, WORKS, 5_000);
    forfeited.opening.set(
        Field::Cash,
        WORKS,
        forfeited.opening.get(Field::Cash, WORKS) - 5_000,
    );
    let state = forfeited.morning()?;
    assert_eq!(state.get(Field::StrikeFund, WORKS), 0);
    assert_eq!(
        state.get(Field::Cash, WORKS),
        forfeited.opening.get(Field::Cash, WORKS) + 5_000
    );
    Ok(())
}

#[test]
fn an_owner_who_closes_the_works_pockets_the_strike_fund_on_gpu() -> Result<()> {
    const CLOSING: usize = WORKS + 1;
    let mut works = Works::new(bitter(0, 0))?.organized(0..1);
    works.opening.set(Field::Job, 0, CLOSING as u64 + 1);
    works.opening.set(Field::StrikeFund, CLOSING, 5_000);
    works.opening.set(
        Field::Cash,
        WORKS,
        works.opening.get(Field::Cash, WORKS) - 5_000,
    );
    works
        .opening
        .set_code(CLOSING, enterprise::EnterpriseState::Dormant);
    works.opening.set(Field::IdleDays, CLOSING, 89);
    let mut simulation = works.run()?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(
        state.code::<enterprise::EnterpriseState>(CLOSING)?,
        enterprise::EnterpriseState::Closed
    );
    assert_eq!(state.get(Field::StrikeFund, CLOSING), 0);
    assert_eq!(
        state.get(Field::Cash, OWNER),
        works.opening.get(Field::Cash, OWNER) + 5_000
    );
    let inspected = simulation.inspect(InspectionRequest::new(Identity(1), &works.scenario)?)?;
    assert_eq!(
        inspected.labor.map(|labor| labor.to_string()),
        Some(format!(
            "Union member | grievance {}/1000",
            state.get(Field::Grievance, 0)
        ))
    );
    Ok(())
}

#[test]
fn labor_wars_balance_the_books_and_replay_from_a_checkpoint_on_gpu() -> Result<()> {
    let reform = Legislation::poor_law()
        .enact(Statute::IncomeTax, 200)?
        .enact(Statute::Healthcare, 1000)?
        .enact(Statute::UnemploymentBenefit, 500)?
        .enact(Statute::UnionProtection, 300)?
        .enact(Statute::WorkdayLimit, 480)?
        .enact(Statute::ChildLabor, 10)?;
    labor_war(Legislation::poor_law())?;
    let state = labor_war(reform)?;
    assert!(total(&state, Field::MedicalOfficers) > 0);
    Ok(())
}

fn labor_war(law: Legislation) -> Result<State> {
    let mut config = Scenario::for_people(
        4_000,
        CohortSizes::default(),
        Economy::Industrial,
        7,
        Experiment::Baseline,
    )?
    .config()
    .clone();
    config.labor = Some(LaborRelations {
        organizing: PerMille::WHOLE,
        militancy: PerMille::literal(200),
        recognition: PerMille::literal(300),
        hostile_owners: PerMille::literal(700),
        ruthless_owners: PerMille::literal(700),
        ..LaborRelations::default()
    });
    config.legislation = law;
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let opening = simulation.snapshot.cash;
    let mut strikes = 0;
    for _ in 0..40 {
        simulation.advance()?;
        strikes += simulation.snapshot.economy.labor.disputes[Dispute::Strike];
    }
    let state = simulation.download()?;
    assert_eq!(
        simulation.snapshot,
        ObservationSnapshot::from_state(&scenario, &state)?
    );
    assert_eq!(simulation.snapshot.cash, opening);
    assert!(strikes > 0);
    assert!(simulation.snapshot.population.deaths[demography::DeathCause::Violence] > 0);
    let mut resumed = Simulation::from_checkpoint(simulation.checkpoint()?, support::device(64)?)?;
    for _ in 0..3 {
        simulation.advance()?;
        resumed.advance()?;
    }
    assert_eq!(simulation.download()?, resumed.download()?);
    Ok(state)
}

#[test]
fn labor_relations_need_an_industrial_economy_with_posted_wages() -> Result<()> {
    let mut config = Scenario::baseline(6, 1, Experiment::Baseline)?
        .config()
        .clone();
    config.labor = Some(LaborRelations::default());
    assert!(Scenario::new(config).is_err());
    Ok(())
}
