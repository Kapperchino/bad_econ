use crate::Simulation;
use anyhow::{Result, anyhow};
use bad_econ_core::world::CellCache;
use bad_econ_domain::{
    Actor, Field, Identity,
    company::{BusinessLine, CompanySize},
    enterprise::{EnterpriseModel, EnterpriseState},
};
use bad_econ_enterprise::acquisitions::CompanyFounders;
use std::collections::BTreeMap;

pub struct FirmSite {
    pub actor: Actor,
    pub company: Identity,
    pub state: EnterpriseState,
    pub model: EnterpriseModel,
    pub profit: i128,
}

impl FirmSite {
    pub fn read_all(simulation: &Simulation) -> Result<Vec<Self>> {
        FirmView::default().read(simulation)
    }
}

#[derive(Default)]
pub struct FirmView(CellCache);

impl FirmView {
    pub fn read(&mut self, simulation: &Simulation) -> Result<Vec<FirmSite>> {
        let world = &simulation.world;
        let actors = &world.metadata.actors;
        let start = actors.firm_indices().next().unwrap_or(actors.len());
        let columns = [
            Field::EnterpriseStatus,
            Field::EnterpriseModel,
            Field::BusinessOpeningCash,
            Field::BusinessClosingCash,
        ]
        .map(Into::into);
        let [statuses, models, opening, closing]: [Vec<u64>; 4] = world
            .cached_columns(&mut self.0, &columns, start..actors.len())?
            .try_into()
            .map_err(|_| anyhow!("incomplete firm columns"))?;
        let founders = CompanyFounders::of(&world.metadata);
        actors
            .firm_indices()
            .map(|index| {
                let actor = actors.at(index);
                let row = index - start;
                Ok(FirmSite {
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
