use crate::opportunities::{EntryPlan, Founder, NO_QUOTE, Prospect, batch_cost};
use anyhow::Result;
use bad_econ_core::model::prelude::*;
use bad_econ_core::{Device, storage::words::*};
use bad_econ_core::{table, table::Ref, world::TableStore};
use bad_econ_domain::{
    Good, Scenario, SiteArea, enterprise::EnterpriseModel, industry::Recipe, shifts::Trade,
};
use bad_econ_world::{
    configuration::{EconomyConfig, PropertyModel},
    location::Location,
};

#[table]
pub struct Venture {
    good: u32,
    crew: u32,
    labor: u32,
    output: u32,
    first_good: u32,
    first_input: u32,
    second_good: u32,
    second_input: u32,
    lower_x: u32,
    lower_y: u32,
    upper_x: u32,
    upper_y: u32,
}

#[derive(Clone, Copy)]
struct Opening {
    good: Good,
    crew: u32,
    recipe: Recipe,
    area: SiteArea,
}

impl Opening {
    fn of(scenario: &Scenario, good: Good) -> Result<Vec<Self>> {
        let recipe = EntryPlan::first_recipe(scenario, good)?;
        let crew = EntryPlan::crew(scenario, EnterpriseModel::Producer, good);
        Ok(scenario
            .site_areas(good)
            .into_iter()
            .map(|area| Self {
                good,
                crew,
                recipe,
                area,
            })
            .collect())
    }
}

pub fn table(device: &Device, scenario: &Scenario) -> Result<TableStore> {
    let openings = Good::ALL
        .into_iter()
        .filter(|&good| Trade::producing(good).is_some())
        .map(|good| Opening::of(scenario, good))
        .collect::<Result<Vec<_>>>()?
        .concat();
    Ok(TableStore::filled::<Venture, VentureMirror, _>(
        device,
        openings,
        |ventures, row, opening| {
            let Opening {
                good,
                crew,
                recipe: Recipe { technique, inputs },
                area: SiteArea { lower, upper },
            } = opening;
            let [first_input, second_input] = technique.input_ticks.into_array();
            let used = |input: Option<Good>, units: u32| {
                input.filter(|_| units > 0).map_or(0, |good| good as u32)
            };
            let first = used(inputs[0], first_input);
            let second = used(inputs[1], second_input);
            ventures.set_good(row, good as u32);
            ventures.set_crew(row, crew);
            ventures.set_labor(row, technique.labor_minutes * technique.crew);
            ventures.set_output(row, technique.output_ticks);
            ventures.set_first_good(row, first);
            ventures.set_first_input(row, first_input);
            ventures.set_second_good(row, second);
            ventures.set_second_input(row, second_input);
            ventures.set_lower_x(row, lower.x);
            ventures.set_lower_y(row, lower.y);
            ventures.set_upper_x(row, upper.x);
            ventures.set_upper_y(row, upper.y);
        },
    ))
}

#[calculation]
fn site_in_reach(config: &EconomyConfig, venture: &VentureView, home: &Location) -> bool {
    let site = Location::new(
        clamp(home.x, venture.lower_x, venture.upper_x - 1),
        clamp(home.y, venture.lower_y, venture.upper_y - 1),
    );
    let reach = match const { config.property } {
        PropertyModel::Regional => 0u32,
        PropertyModel::Implicit => config.search_radius,
    };
    home.distance(&site) <= reach
}

#[calculation]
pub(crate) fn fill_gaps(founder: &Founder<'_, '_>, ventures: &Ventures, best: &mut Prospect) {
    let config = founder.traders.config;
    for row in 0..ventures.count() {
        let venture = ventures.at(Ref::<Venture>::new(row));
        let good = venture.good();
        let missing = founder.shortage(good);
        if !equal(missing, zero())
            && site_in_reach(config, &venture, &founder.home)
            && founder.finds_tools(venture.crew())
        {
            let first = founder.input_price(venture.first_good());
            let second = founder.input_price(venture.second_good());
            if first < (const { NO_QUOTE }) && second < const { NO_QUOTE } {
                let cost = batch_cost(
                    config,
                    times32(venture.labor(), config.starting_wage),
                    times32(venture.first_input(), first),
                    times32(venture.second_input(), second),
                );
                let sales = minimum(missing, ticks(venture.output(), 0));
                let price = founder.traders.tables.opening_price(good - 1);
                let revenue = times(sales, price).value;
                let margin = minus(revenue, minimum(revenue, cost));
                let needed = plus(
                    times(cost, config.coverage + config.ring).value,
                    founder.founding_cost(venture.crew()),
                )
                .value;
                if lt(best.margin, margin) && founder.affords(needed) {
                    best.request = good;
                    best.margin = margin;
                    best.first_cost = first;
                    best.second_cost = second;
                }
            }
        }
    }
}
