use bad_econ_compute::{Device, storage::tiles::Words, system::AsBufferArg};
use bad_econ_core::system::{FrameArg, Resource};
use bad_econ_domain::{
    ActorRows, Identity,
    company::{Company, DIVERSIFYING_SITES, DIVERSIFYING_WORKERS},
    enterprise::{EnterpriseModel, EnterpriseState},
};
use bad_econ_world::kinds::{Kind, KindExpand};
use bad_econ_world::state::*;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

const HEADER: u32 = 2;

#[derive(Clone)]
pub struct CompanyRoster {
    words: CubeTensor,
}

impl CompanyRoster {
    pub fn new(device: &Device, actors: &ActorRows, companies: &[Company]) -> Self {
        Self {
            words: device.tensor(&Self::layout(actors, companies)),
        }
    }

    pub fn words(&self) -> &CubeTensor {
        &self.words
    }

    pub fn launch(&self) -> CompaniesLaunch {
        CompaniesLaunch {
            roster: self.words.buffer_arg(),
        }
    }

    fn layout(actors: &ActorRows, companies: &[Company]) -> Vec<u32> {
        let rows = Self::rows(actors, companies);
        let groups = companies
            .iter()
            .map(|company| {
                company
                    .sites
                    .iter()
                    .filter_map(|site| rows.get(site).copied())
                    .collect::<Vec<_>>()
            })
            .filter(|sites| sites.len() > 1)
            .collect::<Vec<_>>();
        let base = groups.iter().flatten().copied().min().unwrap_or(0);
        let span = groups
            .iter()
            .flatten()
            .copied()
            .max()
            .map_or(0, |last| last - base + 1);
        let (entries, members) = groups.iter().fold(
            (vec![0; span as usize], Vec::new()),
            |(mut entries, mut members), sites| {
                let group = members.len() as u32 + 1;
                sites
                    .iter()
                    .for_each(|&site| entries[(site - base) as usize] = group);
                members.push(sites.len() as u32);
                members.extend(sites);
                (entries, members)
            },
        );
        [base, span]
            .into_iter()
            .chain(entries)
            .chain(members)
            .collect()
    }

    fn rows(actors: &ActorRows, companies: &[Company]) -> BTreeMap<Identity, u32> {
        let sites = companies
            .iter()
            .flat_map(|company| company.sites.iter().copied())
            .collect::<BTreeSet<_>>();
        actors
            .identities()
            .iter()
            .enumerate()
            .filter(|(_, identity)| sites.contains(identity))
            .map(|(row, &identity)| (identity, row as u32))
            .collect()
    }
}

#[derive(CubeType, CubeLaunch, FrameArg)]
pub struct Companies {
    roster: Words,
}

impl Resource for Companies {
    const NAME: &'static str = "companies";
}

#[derive(CubeType)]
struct CompanyMembers {
    group: u32,
    count: u32,
    site: u32,
}

#[cube]
impl CompanyMembers {
    fn of(roster: &Words, site: u32) -> CompanyMembers {
        let base = roster.get(0);
        let span = roster.get(1);
        let offset = site - min(site, base);
        let group = select(
            site >= base && offset < span,
            roster.get(comptime!(HEADER) + offset),
            0u32,
        );
        let groups = comptime!(HEADER) + span;
        CompanyMembers {
            group,
            count: select(group > 0, roster.get(groups + group - 1), 1u32),
            site,
        }
    }

    fn member(&self, roster: &Words, index: u32) -> u32 {
        let groups = comptime!(HEADER) + roster.get(1);
        select(
            self.group > 0,
            roster.get(groups + self.group + index),
            self.site,
        )
    }
}

#[derive(CubeType)]
pub struct CompanyHoldings {
    group: u32,
    site: u32,
    diversified: bool,
    production: u32,
    distribution: u32,
    retail: u32,
}

#[cube]
impl CompanyHoldings {
    pub fn of(companies: &Companies, economy: &EconomyView<'_>, site: u32) -> CompanyHoldings {
        let roster = &companies.roster;
        let members = CompanyMembers::of(roster, site);
        let mut workers = 0u32;
        let mut sites = 0u32;
        let mut production = 0u32;
        let mut distribution = 0u32;
        let mut retail = 0u32;
        for index in 0..members.count {
            let row = members.member(roster, index);
            let open = !economy
                .ledger
                .code::<EnterpriseState>(row)
                .is(EnterpriseState::Closed);
            let model = economy.ledger.code::<EnterpriseModel>(row);
            let line = select(open, 1u32 << economy.actors.kind(row).bits(), 0u32);
            workers += select(open, economy.actors.capacity(row), 0u32);
            sites += u32::cast_from(open);
            production |= select(model.is(EnterpriseModel::Producer), line, 0u32);
            distribution |= select(model.is(EnterpriseModel::Distributor), line, 0u32);
            retail |= select(model.is(EnterpriseModel::Store), line, 0u32);
        }
        CompanyHoldings {
            group: members.group,
            site,
            diversified: economy.actors.kind(site).is_household()
                || workers >= comptime!(DIVERSIFYING_WORKERS)
                || sites >= comptime!(DIVERSIFYING_SITES),
            production,
            distribution,
            retail,
        }
    }

    pub fn permits(&self, target: &CompanyHoldings) -> bool {
        let familiar = (target.production | self.production) == self.production
            && (target.distribution | self.distribution) == self.distribution
            && (target.retail | self.retail) == self.retail;
        !self.owns(target) && (self.diversified || familiar)
    }

    fn owns(&self, target: &CompanyHoldings) -> bool {
        select(
            self.group > 0,
            self.group == target.group,
            self.site == target.site,
        )
    }
}
