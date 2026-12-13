use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::{
    gpu::device::WordRange,
    storage::layout::{TICK_WORDS, decode},
};
use bad_econ_domain::{
    Actor, ColumnIndex, Field, Identity,
    company::{BusinessLine, CompanySize},
    enterprise::{EnterpriseModel, EnterpriseState},
};
use bad_econ_enterprise::acquisitions::CompanyFounders;
use std::{collections::BTreeMap, ops::Range};

pub struct FirmSite {
    pub actor: Actor,
    pub company: Identity,
    pub state: EnterpriseState,
    pub model: EnterpriseModel,
    pub profit: i128,
}

impl FirmSite {
    pub fn read_all(simulation: &Simulation) -> Result<Vec<Self>> {
        let actors = &simulation.world.metadata.actors;
        let start = actors.firm_indices().next().unwrap_or(actors.len());
        let read = |field: Field| -> Result<Vec<u64>> {
            let range = column_words(simulation, field, start..actors.len());
            Ok(decode(&simulation.world.device.read_range(
                range.tensor,
                range.start,
                range.words,
            )?))
        };
        let statuses = read(Field::EnterpriseStatus)?;
        let models = read(Field::EnterpriseModel)?;
        let opening = read(Field::BusinessOpeningCash)?;
        let closing = read(Field::BusinessClosingCash)?;
        let founders = CompanyFounders::from(simulation.world.metadata.company_founders());
        actors
            .firm_indices()
            .map(|index| {
                let actor = actors.at(index);
                let row = index - start;
                Ok(Self {
                    company: founders.company(actor.identity),
                    state: EnterpriseState::try_from(statuses[row])?,
                    model: EnterpriseModel::try_from(models[row])?,
                    profit: i128::from(closing[row]) - i128::from(opening[row]),
                    actor,
                })
            })
            .collect()
    }
}

fn column_words(
    simulation: &Simulation,
    column: impl Into<ColumnIndex>,
    rows: Range<usize>,
) -> WordRange<'_> {
    WordRange {
        tensor: &simulation.world.economy.state,
        start: simulation
            .world
            .economy
            .config
            .shape()
            .cell(column, rows.start)
            .expect("every actor holds this column")
            * TICK_WORDS,
        words: rows.len() * TICK_WORDS,
    }
}

pub struct Business {
    pub identity: Identity,
    pub open_site: Identity,
    pub line: Option<BusinessLine>,
    pub size: CompanySize,
    pub profit: i128,
}

impl Business {
    fn founded(identity: Identity, site: Identity) -> Self {
        Self {
            identity,
            open_site: site,
            line: None,
            size: CompanySize::default(),
            profit: 0,
        }
    }

    fn open(&mut self, site: &FirmSite) -> Result<()> {
        let line = BusinessLine::from_site(site.actor.kind, site.model)?;
        self.line = match self.size.sites {
            0 => Some(line),
            _ => self.line.filter(|&previous| previous == line),
        };
        self.open_site = match (self.size.sites, site.actor.identity == self.identity) {
            (0, _) | (_, true) => site.actor.identity,
            _ => self.open_site,
        };
        self.size.count_site(site.actor.capacity);
        Ok(())
    }
}

pub struct CompanyReport {
    pub firms: Vec<Actor>,
    pub companies: Vec<Business>,
}

impl CompanyReport {
    pub fn new(sites: Vec<FirmSite>) -> Result<Self> {
        let (companies, firms) = sites.into_iter().try_fold(
            (BTreeMap::new(), Vec::new()),
            |(mut companies, mut firms), site| {
                let business = companies
                    .entry(site.company)
                    .or_insert_with(|| Business::founded(site.company, site.actor.identity));
                business.profit += site.profit;
                match site.state {
                    EnterpriseState::Closed => (),
                    _ => {
                        business.open(&site)?;
                        firms.push(site.actor);
                    }
                }
                anyhow::Ok((companies, firms))
            },
        )?;
        Ok(Self {
            firms,
            companies: companies
                .into_values()
                .filter(|company: &Business| company.size.sites > 0)
                .collect(),
        })
    }
}
