use anyhow::Result;
use bad_econ::diagnostics::{Report, Stream};
use bad_econ_core::Device;
use bad_econ_domain::*;
use bad_econ_simulation::Simulation;
use clap::{Parser, ValueEnum};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;

#[derive(Clone, Copy, ValueEnum)]
enum ResearchPolicy {
    Enabled,
    Disabled,
}

#[derive(Parser)]
struct Arguments {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[arg(long)]
    scenario: Option<PathBuf>,
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, default_value_t = 1000)]
    households: u32,
    #[arg(long, default_value_t = 365)]
    days: u32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 128)]
    workgroup: u32,
    #[arg(long, value_enum, default_value = "enabled")]
    research: ResearchPolicy,
}

bad_econ_domain::enumerated! {
    #[derive(Clone, Copy, Serialize)]
    #[repr(usize)]
    enum HouseholdClass {
        Landless,
        LandlessOwner,
        Farming,
        FarmingOwner,
        Formed,
    }
}

impl HouseholdClass {
    fn new(state: &State, index: usize, owners: &BTreeSet<Identity>) -> Self {
        match (
            state.get(Field::LandPlots, index),
            owners.contains(&state.actors.at(index).identity),
        ) {
            (0, false) => Self::Landless,
            (0, true) => Self::LandlessOwner,
            (_, false) => Self::Farming,
            (_, true) => Self::FarmingOwner,
        }
    }
}

fn shareholders(state: &State) -> BTreeSet<Identity> {
    let active = state
        .actors
        .iter()
        .enumerate()
        .filter(|(index, actor)| {
            actor.kind.is_firm()
                && state.get(Field::EnterpriseStatus, *index)
                    != enterprise::EnterpriseState::Closed as u64
        })
        .map(|(_, actor)| actor.identity)
        .collect::<BTreeSet<_>>();
    state
        .ownership
        .iter()
        .filter(|firm| active.contains(&firm.firm))
        .flat_map(|firm| firm.shares.iter().map(|share| share.household))
        .collect()
}

#[derive(Default, Serialize)]
struct Accounts {
    count: usize,
    living_accounts: usize,
    members: u64,
    cash: u64,
    cash_median: u64,
    cash_p90: u64,
    paid: u64,
    daily_salary: u64,
    expected_income: u64,
    food_need: u64,
    deficit: u64,
    grain: u64,
    bread: u64,
    minutes: u64,
    home_minutes: u64,
    budget: u64,
    coal: u64,
    wood: u64,
    heating_need: u64,
    heating_served: u64,
}

#[derive(Serialize)]
struct HouseholdSummary {
    class: HouseholdClass,
    accounts: Accounts,
}

fn household_summaries(
    state: &State,
    members: &BTreeMap<Identity, u64>,
    classify: impl Fn(usize, Identity) -> HouseholdClass,
) -> [HouseholdSummary; 5] {
    let mut households = HouseholdClass::ALL.map(|class| HouseholdSummary {
        class,
        accounts: Accounts::default(),
    });
    let mut balances = HouseholdClass::ALL.map(|_| Vec::new());
    for (index, actor) in state
        .actors
        .iter()
        .enumerate()
        .filter(|(_, actor)| actor.kind.is_household())
    {
        let group = classify(index, actor.identity) as usize;
        let summary = &mut households[group].accounts;
        summary.count += 1;
        let living = members.get(&actor.identity).copied().unwrap_or(0);
        let cash = state.get(Field::Cash, index);
        summary.members += living;
        if living > 0 {
            summary.living_accounts += 1;
            balances[group].push(cash);
        }
        summary.cash += cash;
        summary.paid += state.get(Field::Employed, index);
        summary.daily_salary += state
            .get(Field::GrossIncome, index)
            .saturating_sub(state.get(Field::OpeningGrossIncome, index));
        summary.expected_income += state.get(Field::IncomeForecast, index) / 1000;
        summary.food_need += state.get(Field::FoodNeed, index);
        summary.deficit += state.get(Field::Shortage, index);
        summary.grain += state.get(Field::Grain, index);
        summary.bread += state.get(Field::Bread, index);
        summary.minutes += state.get(Field::Hours, index);
        summary.home_minutes += state.get(Field::HomeMinutes, index);
        summary.budget += state.get(Field::HouseholdBudget, index);
        summary.coal += state.get(Field::Coal, index);
        summary.wood += state.get(Field::Wood, index);
        summary.heating_need += state.get(Field::HeatingNeed, index);
        summary.heating_served += state.get(Field::HeatingServed, index);
    }
    for (HouseholdSummary { accounts, .. }, balances) in households.iter_mut().zip(&mut balances) {
        balances.sort_unstable();
        accounts.cash_median = balances.get(balances.len() / 2).copied().unwrap_or(0);
        accounts.cash_p90 = balances.get(balances.len() * 9 / 10).copied().unwrap_or(0);
    }
    households
}

struct InitialCohorts {
    households: BTreeMap<Identity, HouseholdClass>,
    people: BTreeMap<demography::PersonIdentity, HouseholdClass>,
}

#[derive(Serialize)]
struct PeopleCohort {
    class: HouseholdClass,
    initial_people: u64,
    living_initial_people: u64,
    deaths: demography::DeathCounts,
}

impl InitialCohorts {
    fn new(state: &State) -> Self {
        let owners = shareholders(state);
        let households = state
            .actors
            .iter()
            .enumerate()
            .filter(|(_, actor)| actor.kind.is_household())
            .map(|(index, actor)| (actor.identity, HouseholdClass::new(state, index, &owners)))
            .collect::<BTreeMap<_, _>>();
        let people = state
            .people
            .iter()
            .map(|person| (person.identity, households[&person.household]))
            .collect();
        Self { households, people }
    }

    fn population(&self, state: &State) -> [PeopleCohort; 5] {
        let mut cohorts = HouseholdClass::ALL.map(|class| PeopleCohort {
            class,
            initial_people: 0,
            living_initial_people: 0,
            deaths: demography::DeathCounts::default(),
        });
        for person in &state.people {
            if let Some(&group) = self.people.get(&person.identity) {
                let cohort = &mut cohorts[group as usize];
                cohort.initial_people += 1;
                match person.state {
                    demography::LivingState::Living => cohort.living_initial_people += 1,
                    demography::LivingState::Deceased { cause, .. } => cohort.deaths[cause] += 1,
                }
            }
        }
        cohorts
    }
}

#[derive(Serialize)]
struct Industry {
    good: Good,
    #[serde(flatten)]
    totals: IndustryTotals,
}

#[derive(Default, Serialize)]
struct IndustryTotals {
    firms: usize,
    cash: u64,
    capacity: u64,
    plan: u64,
    vacancies: u64,
    demand: u64,
    sales: u64,
    unfilled: u64,
    stock: u64,
    produced: u64,
    states: [usize; 5],
    upgraded: usize,
    price: u64,
    wage: u64,
}

fn industries(state: &State) -> [Industry; Good::COUNT] {
    let mut industries = Good::ALL.map(|good| Industry {
        good,
        totals: IndustryTotals::default(),
    });
    for (index, actor, good) in state
        .actors
        .iter()
        .enumerate()
        .filter_map(|(index, actor)| actor.kind.good().map(|good| (index, actor, good)))
        .filter(|(index, _, _)| {
            state.get(Field::EnterpriseModel, *index)
                == enterprise::EnterpriseModel::Producer as u64
        })
    {
        let industry = &mut industries[good.index()];
        let totals = &mut industry.totals;
        let value = |field| state.get(field, index);
        totals.firms += 1;
        totals.cash += value(Field::Cash);
        totals.capacity += u64::from(actor.capacity);
        totals.plan += value(Field::Plan);
        totals.vacancies += value(Field::Slots);
        totals.demand += value(Field::Demand);
        totals.sales += value(Field::Sales);
        totals.unfilled += value(Field::Unfilled);
        totals.stock += value(Field::inventory(industry.good));
        totals.produced += value(Field::Produced);
        totals.states[value(Field::EnterpriseStatus) as usize] += 1;
        totals.upgraded += usize::from(value(Field::ActiveMethod) > 0);
        totals.price += value(Field::Price);
        totals.wage += value(Field::Wage);
    }
    industries
}

#[derive(Serialize)]
struct DayInspection<'a> {
    day: u32,
    snapshot: &'a ObservationSnapshot,
    households: [HouseholdSummary; 5],
    initial_households: [HouseholdSummary; 5],
    initial_people: [PeopleCohort; 5],
    industries: [Industry; Good::COUNT],
}

const REPORTED_DAYS: [u32; 9] = [1, 4, 8, 16, 32, 60, 90, 180, 270];

fn reported(day: u32, last: u32) -> bool {
    REPORTED_DAYS.contains(&day) || day.is_multiple_of(365) || day == last
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let mut config = match arguments.scenario {
        Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
        None => Scenario::industrial(arguments.households, arguments.seed, Experiment::Baseline)?
            .config()
            .clone(),
    };
    if let ResearchPolicy::Disabled = arguments.research {
        config.research = None;
    }
    let mut simulation = Simulation::new(
        Scenario::new(config)?,
        Device::headless(arguments.workgroup)?,
    )?;
    let database = arguments.diagnostics.db();
    let run = database.begin(Report::Run)?;
    let mut samples = run.stream(Stream::Inspection)?;
    let cohorts = InitialCohorts::new(&simulation.download()?);
    for day in 1..=arguments.days {
        simulation.advance()?;
        if reported(day, arguments.days) {
            let state = simulation.download()?;
            let owners = shareholders(&state);
            let members = state
                .people
                .iter()
                .filter(|person| matches!(person.state, demography::LivingState::Living))
                .fold(BTreeMap::<Identity, u64>::new(), |mut counts, person| {
                    *counts.entry(person.household).or_default() += 1;
                    counts
                });
            let households = household_summaries(&state, &members, |index, _| {
                HouseholdClass::new(&state, index, &owners)
            });
            let initial_households = household_summaries(&state, &members, |_, identity| {
                cohorts
                    .households
                    .get(&identity)
                    .copied()
                    .unwrap_or(HouseholdClass::Formed)
            });
            let report = DayInspection {
                day,
                snapshot: &simulation.snapshot,
                households,
                initial_households,
                initial_people: cohorts.population(&state),
                industries: industries(&state),
            };
            serde_json::to_writer(&mut samples, &report)?;
            writeln!(samples)?;
        }
    }
    samples.flush()?;
    drop(samples);
    if let Some(path) = arguments.checkpoint {
        std::fs::write(
            bad_econ::cli::json_path(&path)?,
            serde_json::to_vec(&simulation.checkpoint()?)?,
        )?;
    }
    run.finish(&serde_json::json!({
        "device": simulation.device().name,
        "workgroup": simulation.device().workgroup(),
        "days": arguments.days,
        "scenario_hash": simulation.scenario().fingerprint()?,
    }))?;
    Ok(())
}
