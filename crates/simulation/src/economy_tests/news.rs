use crate::Simulation;
use anyhow::{Context, Result};
use bad_econ_compute::testing::device;
use bad_econ_core::{
    system,
    system::Clock,
    table,
    table::{Mirror, Reading, Ref, Table},
    world::TableStore,
};
use bad_econ_domain::{
    Experiment, Field, Good, PerMille, Scenario, State,
    enterprise::{EnterpriseModel, EnterpriseState},
};
use bad_econ_economy::market::news::{Hearsay, News, Sourcing};
use bad_econ_world::{
    Ticks,
    tables::{Actor, Actors, Bulletin, LocalMarket, Profiles},
};
use cubecl::prelude::*;
use std::collections::BTreeMap;

const DAY: u64 = 40;

#[table]
pub struct Question {
    person: u32,
    good: u32,
    known: bool,
    price: u32,
    shortage: Ticks,
}

#[system(over = Question)]
fn answer(
    mut question: QuestionRow,
    profiles: Profiles<Reading>,
    actors: Actors,
    news: News,
    clock: Clock,
) {
    let person = actors.at(Ref::<Actor>::new(question.person()));
    let home = profiles.at(Ref::beside(person.id())).location();
    let hearsay = Hearsay::of(&news, &actors, &person, home, clock.day());
    let good = question.good();
    let supplier = hearsay.supplier(good);
    let shortage = hearsay.shortage(good);
    question.set_known(supplier.known);
    question.set_price(supplier.price);
    question.set_shortage(shortage);
}

pub(crate) fn revise<T: Table>(
    simulation: &Simulation,
    change: impl FnOnce(&mut T::Mirror),
) -> Result<()> {
    let mut mirror = simulation.world.read::<T>()?;
    change(&mut mirror);
    let mirror: Mirror = mirror.into();
    simulation.world.overwrite::<T>(&mirror.words);
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct Answer {
    known: bool,
    price: u32,
    shortage: u64,
}

impl Answer {
    const IGNORANT: Self = Self {
        known: false,
        price: 0,
        shortage: 0,
    };
}

struct Place {
    town: usize,
    firm: usize,
    family: usize,
    shop_worker: usize,
}

struct Country {
    simulation: Simulation,
    home: Place,
    market: Place,
    stranger: Place,
}

impl Country {
    fn new() -> Result<Self> {
        Self::run_by(EnterpriseModel::Store)
    }

    fn run_by(business: EnterpriseModel) -> Result<Self> {
        let mut config = Scenario::industrial(5_000, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.entrepreneurship.interested_per_mille = PerMille::WHOLE;
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        let simulation = Simulation::new(scenario, device(64)?)?;
        let mut places = Self::places(&simulation, &state, business).into_iter();
        let mut next = || places.next().context("a town with a firm and two families");
        let mut country = Self {
            home: next()?,
            market: next()?,
            stranger: next()?,
            simulation,
        };
        for place in [&country.home, &country.market, &country.stranger] {
            state.set_code(place.firm, business);
            state.set_code(place.firm, EnterpriseState::Operating);
            state.set(Field::Employer, place.shop_worker, place.firm as u64 + 1);
        }
        country.simulation.world.write_state(&state.values);
        Ok(country)
    }

    fn places(simulation: &Simulation, state: &State, business: EnterpriseModel) -> Vec<Place> {
        let map = &simulation.world.config().towns.map;
        let mut towns = BTreeMap::<usize, (Vec<usize>, Vec<usize>)>::new();
        (0..state.actors.len()).for_each(|row| {
            let (firms, families) = towns
                .entry(map.town(state.actors.at(row).position))
                .or_default();
            match state.actors.kind(row).is_household() {
                true => families.push(row),
                false => firms.push(row),
            }
        });
        let suits = |&firm: &usize| match business {
            EnterpriseModel::Distributor => {
                state.get(Field::EnterpriseModel, firm) == EnterpriseModel::Distributor as u64
            }
            _ => true,
        };
        towns
            .into_iter()
            .filter_map(|(town, (firms, mut families))| {
                let firm = firms.into_iter().find(suits)?;
                let shop = state.actors.at(firm).position;
                families.sort_by_key(|&row| {
                    let home = state.actors.at(row).position;
                    home.x.abs_diff(shop.x) + home.y.abs_diff(shop.y)
                });
                Some(Place {
                    town,
                    firm,
                    family: *families.first()?,
                    shop_worker: *families.get(1)?,
                })
            })
            .collect()
    }

    fn open_market(&self) -> Result<()> {
        let residents = self.simulation.world.config().towns.map.populations[self.market.town];
        revise::<LocalMarket>(&self.simulation, |markets| {
            let [coal, tools] =
                [Good::Coal, Good::Tools].map(|good| self.market.town * Good::COUNT + good.index());
            markets.set_unserved(coal, 90 * u64::from(residents));
            markets.set_seekers(coal, residents);
            markets.set_sellers(tools, 2);
            markets.set_asking(tools, 80);
        })
    }

    fn buy(&self, buyer: usize, seller: usize) -> Result<()> {
        let first = self.simulation.world.config().first_firm as usize;
        revise::<Sourcing>(&self.simulation, |sourcings| {
            sourcings.set_supplier(buyer - first, Good::Wood.index(), seller as u32 + 1);
        })
    }

    fn end_day(&mut self, day: u64) -> Result<()> {
        self.simulation.world.begin(day)?;
        self.simulation.run_stage("carry_news")?;
        self.simulation.run_stage("clear_feedback")
    }

    fn ask(&self, person: usize) -> Result<Answer> {
        let ask = |good: Good| {
            let questions = TableStore::filled::<Question, QuestionMirror, _>(
                &self.simulation.world.device,
                [person],
                |questions, row, person| {
                    questions.set_person(row, person as u32);
                    questions.set_good(row, good as u32);
                },
            );
            let asked = self.simulation.world.aside([questions]);
            asked.play().run(answer);
            asked.read::<Question>()
        };
        let tools = ask(Good::Tools)?;
        Ok(Answer {
            known: tools.known(0),
            price: tools.price(0),
            shortage: ask(Good::Coal)?.shortage(0),
        })
    }

    fn shortage_in_market(&self) -> u64 {
        90 * u64::from(self.simulation.world.config().towns.map.populations[self.market.town])
    }
}

#[test]
fn a_town_hears_of_another_only_by_dealing_with_it_on_gpu() -> Result<()> {
    let mut country = Country::new()?;
    country.open_market()?;
    country.end_day(DAY)?;
    assert_eq!(country.ask(country.home.shop_worker)?, Answer::IGNORANT);
    country.open_market()?;
    country.buy(country.home.firm, country.market.firm)?;
    country.end_day(DAY + 1)?;
    assert_eq!(
        country.ask(country.home.shop_worker)?,
        Answer {
            known: true,
            price: 40,
            shortage: country.shortage_in_market(),
        }
    );
    assert_eq!(country.ask(country.stranger.shop_worker)?, Answer::IGNORANT);
    let news = country.simulation.world.read::<Bulletin>()?;
    let seat = news.seller_at(country.market.town, Good::Tools.index());
    assert_eq!(news.seller_at(country.home.town, Good::Tools.index()), seat);
    country.buy(country.stranger.firm, country.home.firm)?;
    country.end_day(DAY + 2)?;
    assert_eq!(country.ask(country.stranger.shop_worker)?, Answer::IGNORANT);
    Ok(())
}

#[test]
fn shop_workers_hear_more_than_families_on_gpu() -> Result<()> {
    let mut country = Country::new()?;
    country.open_market()?;
    country.buy(country.market.firm, country.home.firm)?;
    country.simulation.world.begin(DAY)?;
    country.simulation.run_stage("carry_news")?;
    let everything = Answer {
        known: true,
        price: 40,
        shortage: country.shortage_in_market(),
    };
    assert_eq!(country.ask(country.market.shop_worker)?, everything);
    assert_eq!(
        country.ask(country.market.family)?,
        Answer {
            shortage: country.shortage_in_market() * 4 / 5,
            ..everything
        }
    );
    assert_eq!(
        country.ask(country.home.shop_worker)?,
        Answer {
            known: true,
            price: 40,
            shortage: country.shortage_in_market(),
        }
    );
    assert_eq!(country.ask(country.home.family)?, Answer::IGNORANT);
    Ok(())
}

#[test]
fn old_news_fades_until_it_is_forgotten_or_corrected_on_gpu() -> Result<()> {
    let mut country = Country::new()?;
    country.open_market()?;
    country.buy(country.home.firm, country.market.firm)?;
    country.end_day(DAY)?;
    let heard = country.shortage_in_market();
    for (age, known, shortage) in [
        (0, true, heard),
        (15, true, heard / 2),
        (29, true, heard / 30),
        (30, false, 0),
    ] {
        country.simulation.world.begin(DAY + age)?;
        assert_eq!(
            country.ask(country.home.shop_worker)?,
            Answer {
                known,
                price: 40 * u32::from(known),
                shortage,
            },
            "after {age} days"
        );
    }
    country.buy(country.home.firm, country.market.firm)?;
    country.end_day(DAY + 3)?;
    assert_eq!(country.ask(country.home.shop_worker)?, Answer::IGNORANT);
    Ok(())
}

#[test]
fn news_travels_with_trade_and_survives_a_checkpoint_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(5_000, 42, Experiment::Baseline)?;
    let mut original = Simulation::new(scenario, device(64)?)?;
    for _ in 0..8 {
        original.advance()?;
    }
    let map = original.world.config().towns.map.clone();
    let news = original.world.read::<Bulletin>()?;
    let abroad = (0..map.populations.len())
        .flat_map(|town| Good::ALL.map(|good| (town, good.index())))
        .filter(|&(town, good)| news.seller_seen(town, good) > 0)
        .filter(|&(town, good)| map.town_at(news.seller_at(town, good)) != town)
        .count();
    assert!(abroad > 0, "no town heard of a seller elsewhere");
    let mut restored = Simulation::from_checkpoint(original.checkpoint()?, device(64)?)?;
    assert_eq!(restored.download()?.news, original.download()?.news);
    for _ in 0..2 {
        original.advance()?;
        restored.advance()?;
    }
    assert_eq!(restored.download()?, original.download()?);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Desk {
    Shut = 0,
    Open = 100_000,
}

#[test]
fn founders_pay_an_open_broker_for_the_news_it_hears_on_gpu() -> Result<()> {
    let mut country = Country::run_by(EnterpriseModel::Distributor)?;
    let mut state = country.simulation.download()?;
    let [broker, family, worker] = [
        country.home.firm,
        country.home.family,
        country.home.shop_worker,
    ];
    for founder in [family, worker] {
        state.set(Field::Cash, founder, 10_000_000);
        state.set(Field::LivingMembers, founder, 1);
        state.set(Field::InvestmentGood, founder, Good::Coal as u64);
    }
    state.set(Field::Employer, family, 0);
    state.set(Field::Wage, broker, 4);
    state.set(Field::RetailMargin, broker, 200);
    for desk in [Desk::Shut, Desk::Open] {
        state.set(Field::RetailOpen, broker, desk as u64);
        country.simulation.world.write_state(&state.values);
        country.open_market()?;
        country.buy(broker, country.market.firm)?;
        country.simulation.world.begin(DAY)?;
        country.simulation.run_stage("carry_news")?;
        country.simulation.run_stage("consult_brokers")?;
        let after = country.simulation.download()?;
        let paid = |row: usize| state.get(Field::Cash, row) - after.get(Field::Cash, row);
        let earned = |field: Field| after.get(field, broker) - state.get(field, broker);
        let cash = |state: &State| {
            (0..state.actors.len())
                .map(|row| state.get(Field::Cash, row))
                .sum::<u64>()
        };
        assert_eq!(cash(&after), cash(&state), "{desk:?}");
        assert_eq!(paid(worker), 0, "{desk:?}");
        assert_eq!(earned(Field::Cash), earned(Field::BusinessRevenue));
        let (fee, heard) = match desk {
            Desk::Shut => (0, Answer::IGNORANT),
            Desk::Open => (
                72,
                Answer {
                    known: true,
                    price: 40,
                    shortage: country.shortage_in_market(),
                },
            ),
        };
        assert_eq!(paid(family), fee, "{desk:?}");
        assert!(earned(Field::Cash) >= fee, "{desk:?}");
        assert_eq!(country.ask(family)?, heard, "{desk:?}");
        country.simulation.run_stage("clear_feedback")?;
    }
    Ok(())
}
