use super::fixtures::resume_state;
use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::{calendar::Weather, *};
use bad_econ_simulation::{Simulation, Trace};

const BEFORE_RELIEF: [Phase; 4] = [
    Phase::Opening,
    Phase::Observation,
    Phase::Proposal,
    Phase::Commitment,
];

struct Parish {
    scenario: Scenario,
    opening: State,
}

impl Parish {
    fn new(law: Legislation) -> Result<Self> {
        let mut config = Scenario::industrial(2_000, 7, Experiment::Baseline)?
            .config()
            .clone();
        config.legislation = law;
        let scenario = Scenario::new(config)?;
        let mut opening = scenario.initial()?;
        let ratepayer = scenario.population_rows();
        for household in (0..ratepayer).step_by(3) {
            for field in [Field::Cash, Field::Bread, Field::Coal, Field::Wood] {
                let held = opening.get(field, household);
                opening.set(field, household, 0);
                opening.set(field, ratepayer, opening.get(field, ratepayer) + held);
            }
        }
        let layout = scenario.layout();
        let stores = scenario
            .config()
            .stores
            .iter()
            .filter_map(|site| scenario.row_of(site.firm))
            .map(|Row(store)| store)
            .collect::<Vec<_>>();
        for (index, &store) in stores.iter().enumerate() {
            let dearness = index as u64 % 4 + 2;
            for (good, markup) in [(Good::Wood, 3), (Good::Coal, dearness)] {
                let price = u64::from(scenario.initial_price(good)) * markup;
                opening.set(layout.column(quote(good)), store, price);
            }
        }
        for household in (0..ratepayer).filter(|household| household % 4 > 0) {
            let store = stores[household % stores.len()];
            opening.set(Field::BreadShop, household, store as u64 + 1);
        }
        Ok(Self { scenario, opening })
    }

    fn after_work(&self) -> Result<State> {
        let mut simulation = resume_state(&self.scenario, &self.opening)?;
        for phase in BEFORE_RELIEF {
            simulation.phase(phase, Trace::Record)?;
        }
        simulation.phase(Phase::WorkPayment, Trace::Record)?;
        simulation.download()
    }

    fn households(&self) -> std::ops::Range<usize> {
        0..self.scenario.population_rows()
    }

    fn week(&self, state: &State, household: usize) -> u64 {
        let days = 7;
        let ration = match state.get(Field::NutritionNeed, household) {
            0 => state.get(Field::FoodNeed, household),
            nutrition => nutrition,
        };
        let frost = u64::from(
            Weather::on_day(0)
                .heating_units_per_person
                .saturating_sub(2),
        );
        let price = |good: Good| match state.get(Field::BreadShop, household) {
            0 => u64::from(self.scenario.initial_price(good)),
            shop => state.get(
                self.scenario.layout().column(quote(good)),
                shop as usize - 1,
            ),
        };
        let fuel = price(Good::Wood).min(price(Good::Coal).div_ceil(2));
        let heat = 2 * state.get(Field::Coal, household) + state.get(Field::Wood, household);
        (days * ration).saturating_sub(state.get(Field::Bread, household))
            * state.get(Field::FoodPrice, household)
            + (days * frost * state.get(Field::LivingMembers, household)).saturating_sub(heat)
                * fuel
    }
}

fn quote(good: Good) -> LayoutColumn {
    LayoutColumn::Retail {
        account: RetailAccount::Quote,
        good,
    }
}

fn total(state: &State, field: Field) -> u64 {
    (0..state.actors.len())
        .map(|actor| state.get(field, actor))
        .sum()
}

#[test]
fn the_poor_rate_brings_destitute_households_up_to_a_weeks_bread_and_fuel_on_gpu() -> Result<()> {
    let parish = Parish::new(Legislation::poor_law())?;
    let state = parish.after_work()?;
    let relieved = parish
        .households()
        .filter(|&household| state.get(Field::PoorRelief, household) > 0)
        .collect::<Vec<_>>();
    assert!(!relieved.is_empty());
    assert_eq!(
        total(&state, Field::PoorRelief),
        total(&state, Field::PoorRate)
    );
    for household in parish.households() {
        let week = parish.week(&state, household);
        let cash = state.get(Field::Cash, household);
        match (
            state.get(Field::PoorRelief, household),
            state.get(Field::LandPlots, household),
        ) {
            (0, 0) => assert!(cash >= week, "household {household} was left short"),
            (0, _) => (),
            (_, 0) => assert_eq!(cash, week, "household {household}"),
            _ => panic!("household {household} holds land and was relieved"),
        }
    }
    for firm in parish.scenario.population_rows()..state.actors.len() {
        assert_eq!(
            state.get(Field::PoorRelief, firm),
            0,
            "firm {firm} was relieved"
        );
    }
    Ok(())
}

#[test]
fn scenarios_without_a_poor_law_raise_no_rate_on_gpu() -> Result<()> {
    let parish = Parish::new(Legislation::default())?;
    let state = parish.after_work()?;
    assert_eq!(total(&state, Field::PoorRelief), 0);
    assert_eq!(total(&state, Field::PoorRate), 0);
    Ok(())
}

#[test]
fn every_town_sells_its_exported_goods_abroad_and_still_makes_them() -> Result<()> {
    for people in [1_000, 5_000, 10_000, 20_000, 50_000] {
        let scenario = Scenario::for_people(
            people,
            CohortSizes::default(),
            Economy::Industrial,
            7,
            Experiment::Baseline,
        )?;
        let state = scenario.initial()?;
        for good in Good::ALL
            .into_iter()
            .filter(|good| good.exported_per_mille() > 0)
        {
            let (exporters, others) = (scenario.population_rows()..state.actors.len())
                .filter(|&firm| state.actors.kind(firm).good() == Some(good))
                .partition::<Vec<_>, _>(|&firm| state.get(Field::ForeignOrders, firm) > 0);
            let works = others
                .into_iter()
                .filter(|&firm| state.get(Field::EnterpriseModel, firm) == 0)
                .count();
            assert!(!exporters.is_empty(), "{people} people export no {good:?}");
            assert!(works > 0, "{people} people make no {good:?}");
        }
    }
    Ok(())
}

#[test]
fn foreign_buyers_pay_the_road_price_while_no_track_runs_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        20_000,
        CohortSizes::default(),
        Economy::Industrial,
        7,
        Experiment::Baseline,
    )?;
    let opening = scenario.initial()?;
    let exporters = (scenario.population_rows()..opening.actors.len())
        .filter(|&firm| opening.get(Field::ForeignOrders, firm) > 0)
        .collect::<Vec<_>>();
    assert!(!exporters.is_empty());
    let mut simulation = Simulation::new(scenario, support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(total(&state, Field::RailOperating), 0);
    for firm in exporters {
        assert_eq!(
            state.get(Field::ForeignPrice, firm),
            opening.get(Field::ForeignPrice, firm),
            "firm {firm}"
        );
    }
    Ok(())
}
