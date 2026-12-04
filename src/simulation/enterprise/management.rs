use crate::domain::{Field, State, enterprise::EnterpriseState};
use crate::simulation::economy::configuration::{Configuration, EconomyConfig, Feature};
use crate::simulation::{
    Device,
    storage::{
        codes::code_word,
        rows::{WordWindow, word_layout},
        segments::Segmented,
        state::{Ledger, ReadLedger, ReadLedgerExpand},
        words::*,
    },
    system::{AsBufferArg, Kernel, System},
};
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
                    .entry(state.actors.at(index).owner)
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

#[cube]
fn group_word(firms: &[u32], group: u32, #[comptime] field: usize) -> u32 {
    firms[(group * comptime!(OwnerGroup::WORDS as u32) + comptime!(field as u32)) as usize]
}

pub(in crate::simulation) struct EnterpriseManagement {
    groups: u32,
    firms: CubeTensor,
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct AssignmentInput {
    state: Box<[u32]>,
    config: EconomyConfig,
    firms: Box<[u32]>,
    groups: u32,
    day: u32,
}

#[cube]
impl Kernel for EnterpriseManagement {
    type Input = AssignmentInput;

    fn execute(mut input: AssignmentInput) {
        assign(
            &mut Ledger::new(&mut input.state, &input.config),
            &input.firms,
            input.groups,
            input.day,
        );
    }
}

impl EnterpriseManagement {
    pub fn new(device: &Device, state: &State) -> Self {
        let table = OwnerGroups::new(state);
        Self {
            groups: table.groups.len() as u32,
            firms: device.tensor(&table.words()),
        }
    }

    pub fn assign(&self, device: &Device, state: &CubeTensor, config: &Configuration, day: u32) {
        if self.groups > 0 {
            Self::launch_elements(
                device,
                self.groups as usize,
                AssignmentInputLaunch {
                    state: state.buffer_arg(),
                    config: config.launch(),
                    firms: self.firms.buffer_arg(),
                    groups: self.groups,
                    day,
                },
            );
        }
    }
}

#[cube]
fn assign(ledger: &mut Ledger<'_>, firms: &[u32], groups: u32, day: u32) {
    let config = ledger.config;
    let group = ABSOLUTE_POS as u32;
    if group < groups && comptime!(config.home_mode == Feature::Enabled) {
        let owner = group_word(firms, group, OwnerGroup::OWNER);
        let start = group_word(firms, group, OwnerGroup::START);
        let end = group_word(firms, group, OwnerGroup::END);
        let mut active = 0;
        for offset in 0..end - start {
            let firm = WordWindow::at(firms, start).get((offset + day) % (end - start));
            let status = ledger.code::<EnterpriseState>(firm);
            if status.bits() != code_word::<EnterpriseState>(EnterpriseState::Closed) && active == 0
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
