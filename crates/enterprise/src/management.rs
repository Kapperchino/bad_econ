use crate::companies::CompanyRoster;
use bad_econ_compute::{
    Device,
    storage::{codes::code_word, layout::LOW_WORD, words::*},
};
use bad_econ_core::{
    index::Partition,
    system,
    system::Clock,
    table,
    table::{Ref, Unique},
    world::TableStore,
};
use bad_econ_domain::{Row, State, enterprise::EnterpriseState};
use bad_econ_world::tables::{Actor, Actors, actor};
use cubecl::prelude::*;

#[table]
pub struct Owner {
    household: Unique<Actor>,
}

#[table]
pub struct OwnedFirm {
    owner: Ref<Owner>,
    firm: Ref<Actor>,
}

#[derive(Clone, Copy)]
struct Holding {
    owner: u32,
    firm: u32,
}

#[derive(Clone)]
pub struct EnterpriseManagement {
    owners: TableStore,
    firms: TableStore,
    companies: CompanyRoster,
}

impl EnterpriseManagement {
    pub fn new(device: &Device, state: &State) -> Self {
        let holder = |firm: usize| {
            let Row(owner) = state.actors.at(firm).owner;
            owner as u32
        };
        let mut owners = state.actors.firm_indices().map(holder).collect::<Vec<_>>();
        owners.sort_unstable();
        owners.dedup();
        let holdings = state
            .actors
            .firm_indices()
            .map(|firm| Holding {
                owner: owners.partition_point(|&owner| owner < holder(firm)) as u32,
                firm: firm as u32,
            })
            .collect::<Vec<_>>();
        Self {
            owners: TableStore::filled::<Owner, OwnerMirror, _>(
                device,
                &owners,
                |owners, row, &household| owners.set_household(row, household),
            ),
            firms: TableStore::filled::<OwnedFirm, OwnedFirmMirror, _>(
                device,
                &holdings,
                |firms, row, holding| {
                    firms.set_owner(row, holding.owner);
                    firms.set_firm(row, holding.firm);
                },
            ),
            companies: CompanyRoster::new(device, state),
        }
    }

    pub fn companies(&self) -> &CompanyRoster {
        &self.companies
    }

    pub fn tables(&self) -> [TableStore; 2] {
        [self.owners.clone(), self.firms.clone()]
    }
}

#[system(over = Owner)]
#[access(
    reads(
        household,
        Actor::enterprise_status,
        Actor::living_members,
        OwnedFirm::firm
    ),
    writes(Actor::investment_firm),
    index(Partition<owned_firm::owner>)
)]
pub fn assign_owner_firms(
    row: OwnerRow,
    firms: OwnedFirms,
    actors: Actors,
    held: Partition<owned_firm::owner>,
    clock: Clock,
) {
    let owner = row.id().row();
    let mut household = actors.claim(row.household());
    let count = held.count(owner);
    let mut active = 0;
    for offset in 0..count {
        let firm = firms
            .at(held.nth(owner, (offset + clock.day()) % count))
            .firm();
        let status = actors.at(firm).enterprise_status().extract(LOW_WORD);
        if status != code_word::<EnterpriseState>(EnterpriseState::Closed) && active == 0 {
            active = firm.row() + 1;
        }
    }
    let living = household.living_members();
    household.set_investment_firm(ticks(select(equal(living, zero()), 0, active), 0));
}
