use bad_econ_compute::Device;
use bad_econ_core::{
    index::Partition,
    table,
    table::{Reading, Ref, TableName},
    world::TableStore,
};
use bad_econ_domain::{
    ActorRows, Identity, company,
    company::{DIVERSIFYING_SITES, DIVERSIFYING_WORKERS},
    enterprise::{EnterpriseModel, EnterpriseState},
};
use bad_econ_world::{
    kinds::{Kind, KindExpand},
    tables::{Actor, Actors, Profiles},
};
use cubecl::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

pub struct Company;

impl TableName for Company {
    const NAME: &'static str = "Company";
}

#[table]
pub struct Site {
    company: Ref<Company>,
    firm: Ref<Actor>,
}

pub type SitesByFirm = Partition<site::firm>;
pub type SitesByCompany = Partition<site::company>;

struct Holding {
    company: u32,
    firm: u32,
}

pub fn roster(
    device: &Device,
    actors: &ActorRows,
    companies: &[company::Company],
) -> [TableStore; 2] {
    let rows = site_rows(actors, companies);
    let groups = companies
        .iter()
        .map(|company| {
            company
                .sites
                .iter()
                .filter_map(|site| rows.get(site).copied())
                .collect::<Vec<_>>()
        })
        .filter(|firms| firms.len() > 1)
        .collect::<Vec<_>>();
    let holdings = (0..)
        .zip(&groups)
        .flat_map(|(company, firms)| firms.iter().map(move |&firm| Holding { company, firm }))
        .collect::<Vec<_>>();
    [
        TableStore::numbered::<Company>(device, groups.len()),
        TableStore::filled::<Site, SiteMirror, _>(device, &holdings, |sites, row, holding| {
            sites.set_company(row, holding.company);
            sites.set_firm(row, holding.firm);
        }),
    ]
}

fn site_rows(actors: &ActorRows, companies: &[company::Company]) -> BTreeMap<Identity, u32> {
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

#[derive(CubeType)]
pub struct Companies<'a> {
    sites: &'a Sites,
    by_firm: &'a SitesByFirm,
    by_company: &'a SitesByCompany,
}

#[cube]
impl<'a> Companies<'a> {
    pub fn new(sites: &'a Sites, by_firm: &'a SitesByFirm, by_company: &'a SitesByCompany) -> Self {
        Companies::<'a> {
            sites,
            by_firm,
            by_company,
        }
    }
}

#[derive(CubeType)]
struct CompanyMembers {
    group: u32,
    first: u32,
    count: u32,
    site: u32,
}

#[cube]
impl CompanyMembers {
    fn of(companies: &Companies<'_>, site: u32) -> CompanyMembers {
        let mut members = CompanyMembers {
            group: 0u32,
            first: 0u32,
            count: 1u32,
            site,
        };
        if companies.by_firm.count(site) > 0 {
            let company = companies
                .sites
                .at(companies.by_firm.nth(site, 0u32))
                .company()
                .row();
            members.group = company + 1;
            members.first = companies.by_company.first(company);
            members.count = companies.by_company.count(company);
        }
        members
    }

    fn member(&self, companies: &Companies<'_>, index: u32) -> Ref<Actor> {
        let mut firm = self.site;
        if self.group > 0 {
            firm = companies
                .sites
                .at(companies.by_company.listed(self.first + index))
                .firm()
                .row();
        }
        Ref::<Actor>::new(firm)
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
    pub fn of(
        companies: &Companies<'_>,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        site: Ref<Actor>,
    ) -> CompanyHoldings {
        let site_row = site.row();
        let members = CompanyMembers::of(companies, site_row);
        let mut workers = 0u32;
        let mut sites = 0u32;
        let mut production = 0u32;
        let mut distribution = 0u32;
        let mut retail = 0u32;
        for index in 0..members.count {
            let firm = actors.at(members.member(companies, index));
            let open = !firm.code::<EnterpriseState>().is(EnterpriseState::Closed);
            let model = firm.code::<EnterpriseModel>();
            let profile = profiles.at(Ref::beside(firm.id()));
            let line = select(open, 1u32 << profile.kind().bits(), 0u32);
            workers += select(open, profile.typical_capacity(), 0u32);
            sites += u32::cast_from(open);
            production |= select(model.is(EnterpriseModel::Producer), line, 0u32);
            distribution |= select(model.is(EnterpriseModel::Distributor), line, 0u32);
            retail |= select(model.is(EnterpriseModel::Store), line, 0u32);
        }
        CompanyHoldings {
            group: members.group,
            site: site_row,
            diversified: profiles.at(Ref::beside(site)).kind().is_household()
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
