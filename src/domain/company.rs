use super::{ActorKind, Good, Identity, State, enterprise::EnterpriseModel};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Company {
    pub identity: Identity,
    pub sites: Vec<Identity>,
}

impl Company {
    pub fn new(company: Self) -> Result<Self> {
        let sites = company.sites.iter().copied().collect::<BTreeSet<_>>();
        (company.identity.0 > 0
            && sites.contains(&company.identity)
            && !sites.contains(&Identity(0))
            && sites.len() == company.sites.len())
        .then_some(company)
        .context("a company requires unique sites including its founding site")
    }

    pub fn initialize(&self, state: &mut State) -> Result<()> {
        let shares = state
            .ownership
            .iter()
            .find(|ownership| ownership.firm == self.identity)
            .context("company references a missing founding site")?
            .shares
            .clone();
        for ownership in &mut state.ownership {
            if self.sites.contains(&ownership.firm) {
                ownership.shares = shares.clone();
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BusinessLine {
    Production(Good),
    Distribution(Good),
    Retail(Good),
}

impl BusinessLine {
    pub fn from_site(kind: ActorKind, model: u64) -> Result<Self> {
        let good = kind.good().context("households have no business line")?;
        Ok(match EnterpriseModel::try_from(model)? {
            EnterpriseModel::Producer => Self::Production(good),
            EnterpriseModel::Distributor => Self::Distribution(good),
            EnterpriseModel::Store => Self::Retail(good),
        })
    }
}

impl std::fmt::Display for BusinessLine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Production(Good::Housing) => formatter.write_str("Housing landlord"),
            Self::Production(Good::Railway) => formatter.write_str("Railway operator"),
            Self::Production(good) => write!(formatter, "{good} producer"),
            Self::Retail(good) => write!(formatter, "{good} store"),
            Self::Distribution(good) => write!(formatter, "{good} distributor"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompanySize {
    pub sites: usize,
    pub worker_capacity: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquisitionScope {
    ExistingLines,
    MayDiversify,
}

impl CompanySize {
    pub fn count_site(&mut self, capacity: u32) {
        self.sites += 1;
        self.worker_capacity += u64::from(capacity);
    }

    pub fn acquisition_scope(self) -> AcquisitionScope {
        match (self.worker_capacity, self.sites) {
            (250.., _) | (_, 25..) => AcquisitionScope::MayDiversify,
            _ => AcquisitionScope::ExistingLines,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct OwnerStubbornness(u64);

impl OwnerStubbornness {
    pub fn from_seed(seed: u64, household: Identity) -> Self {
        Self(
            crate::arithmetic::DrawKey::opening(
                seed,
                household.0,
                crate::arithmetic::DrawPurpose::OwnerStubbornness,
            )
            .draw()
                % 1000,
        )
    }

    pub fn per_mille(self) -> u64 {
        self.0
    }
}

pub struct CompanyRegistry<'a> {
    pub companies: &'a [Company],
}

impl<'a> CompanyRegistry<'a> {
    pub fn new(state: &'a State) -> Result<Self> {
        if !state.companies.is_empty() {
            let sites = state
                .companies
                .iter()
                .flat_map(|company| company.sites.iter().copied())
                .collect::<BTreeSet<_>>();
            let actors = state
                .actors
                .iter()
                .filter(|actor| sites.contains(&actor.identity))
                .map(|actor| (actor.identity, actor))
                .collect::<BTreeMap<_, _>>();
            let ownership = state
                .ownership
                .iter()
                .filter(|entry| sites.contains(&entry.firm))
                .map(|entry| (entry.firm, entry))
                .collect::<BTreeMap<_, _>>();
            let mut assigned = BTreeSet::new();
            for company in &state.companies {
                Company::new(company.clone())?;
                let issued = ownership
                    .get(&company.identity)
                    .context("company has no issued ownership")?;
                for site in &company.sites {
                    let actor = actors
                        .get(site)
                        .context("company references a missing facility")?;
                    let owner = state
                        .actors
                        .get(actor.owner.0)
                        .context("facility has no owner")?;
                    let admitted = actor.kind.is_firm()
                        && assigned.insert(*site)
                        && ownership
                            .get(site)
                            .is_some_and(|entry| entry.shares == issued.shares)
                        && issued
                            .shares
                            .iter()
                            .any(|share| share.household == owner.identity);
                    admitted.then_some(()).context(
                        "company facilities must be distinct and share company ownership",
                    )?;
                }
            }
        }
        Ok(Self {
            companies: &state.companies,
        })
    }
}

impl State {
    pub(crate) fn company_founders(&self) -> BTreeMap<Identity, Identity> {
        self.companies
            .iter()
            .flat_map(|company| company.sites.iter().map(|&id| (id, company.identity)))
            .collect()
    }

    pub fn company(&self, site: Identity) -> Option<&Company> {
        self.companies
            .iter()
            .find(|company| company.sites.contains(&site))
    }

    pub fn company_identity(&self, site: Identity) -> Identity {
        self.company(site).map_or(site, |company| company.identity)
    }

    pub fn company_sites(&self, site: Identity) -> Vec<Identity> {
        self.company(site)
            .map_or_else(|| vec![site], |company| company.sites.clone())
    }
}
