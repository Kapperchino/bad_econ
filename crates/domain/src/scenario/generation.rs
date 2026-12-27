use super::{Experiment, Scenario, ScenarioConfig};
use crate::firms::Firms;
use crate::resources::ResourceGeography;
use crate::{
    Detail, Economy, Good, GroupTarget, HouseholdLiquidity, Identity, Legislation, PerMille,
    ProductionMethod, RentPolicy, Technique, Technology, enterprise, food,
    labor::LaborRelations,
    prices, railway, research,
    shifts::{ShiftLengths, Trade},
};
use anyhow::{Result, anyhow};

pub(super) struct IndustrialPopulation {
    pub(super) households: u32,
    pub(super) seed: u64,
    pub(super) experiment: Experiment,
    pub(super) detail: Option<Detail>,
}

impl IndustrialPopulation {
    pub(super) fn scenario(self) -> Result<Scenario> {
        let Self {
            households,
            seed,
            experiment,
            detail,
        } = self;
        if detail.is_none() && !ScenarioConfig::HOUSEHOLDS.contains(&households) {
            Err(anyhow!("legacy household count must be in 1..=1000000"))?;
        }
        let mut config = ScenarioConfig::baseline(households, seed, experiment)?;
        config.people = detail.map(|_| households);
        config.groups = detail.map(|detail| detail.people);
        config.economy = Economy::Industrial;
        config.commercial_networks = enterprise::CommercialNetworks::Enabled;
        config.rent = Some(RentPolicy::default());
        config.legislation = Legislation::poor_law();
        config.labor = Some(LaborRelations::default());
        let transport_scale = config.map_size / 1000;
        config.search_radius *= transport_scale;
        config.commute_speed *= transport_scale;
        config.shipment_speed = match experiment {
            Experiment::Transport => 50,
            _ => 100,
        } * transport_scale;
        config.demography.initial_household_members = match detail {
            Some(_) => 1,
            None => 3,
        };
        config.household_production = enterprise::HouseholdProduction::industrial();
        let fewest = 3 * Good::produced().count() as u32;
        config.firms = detail
            .map_or(config.firms, |_| {
                households / ScenarioConfig::PEOPLE_PER_FIRM
            })
            .max(fewest);
        let fewest_rows = fewest.max(config.firms.div_ceil(ScenarioConfig::MOST_FIRMS_PER_ROW));
        config.firm_groups =
            detail.map(|detail| GroupTarget::at_least_one(detail.firms.get().max(fewest_rows)));
        config.order_groups = detail.map(|detail| detail.orders);
        config.capacity = 1000;
        config.firm_cash = 1_000_000;
        config.reserve = config.firm_cash;
        config.coverage = 6;
        config.producer_buffer_days = Some(2);
        config.buffer_days = match experiment {
            Experiment::Shortage => 0,
            _ => 6,
        };
        config.packet_minutes = 20;
        config.shifts = ShiftLengths::Historical;
        config.work_cap =
            Trade::longest() + 2 * config.search_radius.div_ceil(config.commute_speed);
        config.reserved_minutes = 1440 - config.work_cap;
        config.packet_output = 20;
        config.durable_packet_output = Some(1);
        config.wage = 12;
        config.household_cash = 7
            * (u64::from(config.household_need)
                * u64::from(config.demography.initial_household_members)
                * u64::from(food::FoodPolicy::PRICES[2])
                + u64::from(config.rent.map_or(0, |rent| rent.household_daily)));
        config.food = Some(food::FoodPolicy::industrial());
        if let enterprise::HouseholdProduction::Available {
            annual_yield_per_plot,
            cultivation_minutes,
            ..
        } = &mut config.household_production
        {
            *annual_yield_per_plot = food::FoodPolicy::industrial().rotated_wheat_per_hectare();
            *cultivation_minutes = food::WheatHusbandry::HOUSEHOLD_WORK_MINUTES_PER_UNIT;
        }
        config.prices = prices::StartingPrices::production(&config).food();
        config.household_liquidity = HouseholdLiquidity::PaycheckToPaycheck;
        let firms = Firms::generated(&config, &ResourceGeography::new(&config)?);
        let sites = |model| {
            firms
                .groups()
                .iter()
                .map(|group| (group.first, firms.firm(group.first)))
                .filter(|(_, firm)| firm.model == model)
                .map(|(first, firm)| (first, firm.good))
                .collect::<Vec<_>>()
        };
        let merchants = |model| {
            let shift = config.shifts.merchant(
                model,
                Technique {
                    labor_minutes: 5,
                    input_ticks: crate::inputs::InputTicks::NONE,
                    crew: Technique::SINGLE,
                    output_ticks: 24,
                },
            );
            sites(model)
                .into_iter()
                .map(|(firm, good)| enterprise::MerchantSite {
                    firm: generated_firm_identity(&config, firm),
                    good,
                    handling_minutes: shift.labor_minutes,
                    units_per_shift: shift.output_ticks,
                    reserve_days: match good {
                        Good::Grain => crate::calendar::DAYS_PER_YEAR,
                        _ if firm % 3 == 0 => 3,
                        _ => config.coverage,
                    },
                    margin_per_mille: PerMille::literal(enterprise::MerchantSite::starting_margin(
                        model, good,
                    )),
                })
                .collect::<Vec<_>>()
        };
        let stores = merchants(enterprise::EnterpriseModel::Store);
        let distributors = merchants(enterprise::EnterpriseModel::Distributor);
        config.stores = stores;
        config.distributors = distributors;
        let labs = sites(enterprise::EnterpriseModel::Producer)
            .into_iter()
            .filter(|&(firm, good)| {
                firm < households as usize
                    && firms.leader(&config, firm) == firm
                    && !matches!(good, Good::Housing | Good::Railway)
            })
            .map(|(firm, good)| {
                let researcher = Identity(firms.owner(&config, firm) as u64 + 1);
                (
                    firm as u64,
                    researcher,
                    generated_firm_identity(&config, firm),
                    good,
                )
            })
            .map(|(firm, researcher, owner, good)| research::ResearchLab {
                owner,
                researcher,
                discovered: 0,
                mastered: 0,
                permitted: 31,
                adopted: 0,
                consent: research::Consent::Granted,
                production_requirements: 0,
                adoption: research::AdoptionPolicy::MasterAndAdoptPermitted,
                methods: ProductionMethod::available(good).into_iter().collect(),
                projects: Technology::ALL
                    .into_iter()
                    .enumerate()
                    .map(|(index, technology)| research::ResearchProject {
                        identity: research::ProjectIdentity(10_000_000 + firm * 5 + index as u64),
                        prerequisites: technology.prerequisites().bits(),
                        outcomes: technology as u32,
                        inputs: [0; Good::COUNT],
                        labor_minutes: 30,
                        minimum_effort: 30_000,
                        pioneer_effort: 60_000,
                        capacity: 1000,
                        relatedness: 500,
                        shape: 1,
                        exposure: 0,
                        exposure_signal: 50,
                    })
                    .collect(),
            })
            .collect();
        config.research = Some(research::ResearchConfig {
            labs,
            ..Default::default()
        });
        let scenario = Scenario::new(config)?;
        let railway = railway::RailwayConfig::generated(
            &scenario.basis.firm_sites(),
            &scenario.initial_actors,
            scenario.basis.config.map_size,
        );
        scenario.with_railway(railway)
    }
}

pub(crate) fn generated_firm_identity(config: &ScenarioConfig, firm: usize) -> Identity {
    Identity(u64::from(config.population_size()) + firm as u64 + 1)
}

pub(crate) fn generated_good(config: &ScenarioConfig, firm: usize) -> Good {
    let produced = Good::produced().collect::<Vec<_>>();
    let count = produced.len();
    match config.economy {
        Economy::Agrarian => Good::ALL[firm % 3],
        Economy::Industrial => match firm {
            index if index < count => produced[index],
            _ => match (firm - count) % 20 {
                0..=3 => Good::Grain,
                4..=7 => Good::Flour,
                8..=11 => Good::Bread,
                slot => produced[3 + ((firm - count) / 20 * 8 + slot - 12) % (count - 3)],
            },
        },
    }
}
