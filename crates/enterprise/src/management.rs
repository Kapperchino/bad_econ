use super::ITEM;
use bad_econ_compute::{
    Device,
    storage::{codes::code_word, rows::word_layout, segments::Segmented, tiles::Words, words::*},
    system::{AsBufferArg, Members, Tiling},
};
use bad_econ_core::{
    system,
    system::{Clock, Config},
};
use bad_econ_domain::{Field, State, enterprise::EnterpriseState};
use bad_econ_world::configuration::HomeProduction;
use bad_econ_world::host::{Books, EconomyHost};
use bad_econ_world::state::*;
use bad_econ_world::tables::actor;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::BTreeMap;

word_layout!(
    struct OwnerGroup {
        owner: u32 => OWNER,
        start: u32 => START,
        end: u32 => END,
    }
);

struct OwnerGroups {
    groups: Vec<OwnerGroup>,
    firms: Vec<u32>,
}

impl OwnerGroups {
    fn new(state: &State) -> Self {
        let owners = state.actors.firm_indices().fold(
            BTreeMap::<u32, Vec<u32>>::new(),
            |mut owners, index| {
                owners
                    .entry(state.actors.at(index).owner.word())
                    .or_default()
                    .push(index as u32);
                owners
            },
        );
        let headers = (owners.len() * OwnerGroup::WORDS) as u32;
        let firms = Segmented::new(owners.values(), |firms| firms.iter().copied());
        Self {
            groups: owners
                .keys()
                .zip(&firms.segments)
                .map(|(&owner, segment)| OwnerGroup {
                    owner,
                    start: headers + segment.first,
                    end: headers + segment.end(),
                })
                .collect(),
            firms: firms.entries,
        }
    }

    fn words(&self) -> Vec<u32> {
        bytemuck::cast_slice(&self.groups)
            .iter()
            .chain(&self.firms)
            .copied()
            .collect()
    }
}

#[derive(CubeType, CubeLaunch)]
struct OwnerTable {
    words: Words,
    groups: u32,
}

#[cube]
impl OwnerTable {
    fn field(&self, group: u32, #[comptime] field: usize) -> u32 {
        self.words
            .get(group * comptime!(OwnerGroup::WORDS as u32) + comptime!(field as u32))
    }

    fn firm(&self, start: u32, index: u32) -> u32 {
        self.words.get(start + index)
    }

    fn assign(&self, ledger: &mut Ledger<'_>, day: u32, group: u32) {
        let config = ledger.config;
        if group < self.groups && comptime!(config.home_production == HomeProduction::Available) {
            let owner = self.field(group, OwnerGroup::OWNER);
            let start = self.field(group, OwnerGroup::START);
            let end = self.field(group, OwnerGroup::END);
            let mut active = 0;
            for offset in 0..end - start {
                let firm = self.firm(start, (offset + day) % (end - start));
                let status = ledger.code::<EnterpriseState>(firm);
                if status.bits() != code_word::<EnterpriseState>(EnterpriseState::Closed)
                    && active == 0
                {
                    active = firm + 1;
                }
            }
            let living = ledger.value(Field::LivingMembers, owner);
            ledger.set(
                Field::InvestmentFirm,
                owner,
                ticks(select(equal(living, zero()), 0, active), 0),
            );
        }
    }
}

pub struct EnterpriseManagement {
    groups: u32,
    firms: CubeTensor,
}

#[system(threads)]
#[access(
    reads(Actor::enterprise_status, Actor::living_members),
    writes(Actor::investment_firm)
)]
fn assign_owner_firms(books: Books, firms: Config<OwnerTable>, clock: Clock, members: Members) {
    let mut ledger = Ledger::new(&books.words, &books.config);
    firms.value.assign(&mut ledger, clock.day(), members.item);
}

impl EnterpriseManagement {
    pub fn new(device: &Device, state: &State) -> Self {
        let table = OwnerGroups::new(state);
        Self {
            groups: table.groups.len() as u32,
            firms: device.tensor(&table.words()),
        }
    }

    pub fn assign(&self, host: &EconomyHost<'_>) {
        if self.groups > 0 {
            host.dispatch::<_, OwnerTable>(
                assign_owner_firms,
                Tiling::over(ITEM, self.groups as usize, host.device().workgroup()),
                |_| OwnerTableLaunch {
                    words: self.firms.buffer_arg(),
                    groups: self.groups,
                },
            );
        }
    }
}
