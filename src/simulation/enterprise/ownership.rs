use super::firm_reserve;
#[cfg(test)]
use crate::domain::Good;
use crate::domain::{Field, State, enterprise::EstateStatus};
use crate::simulation::DeviceEconomy;
use crate::simulation::economy::configuration::EconomyConfig;
#[cfg(test)]
use crate::simulation::gpu::control::ControlBuffer;
use crate::simulation::{
    Device,
    storage::{
        codes::{code_word, field_word},
        segments::{Member, Segmented},
        state::{ActorTable, ReadLedger, ReadLedgerExpand, TickLedger},
        words::*,
    },
    system::{AsBufferArg, Kernel, System},
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::HashMap;

enum IdentityIndex<'a> {
    Ordered(&'a [u64]),
    Unordered(HashMap<u64, usize>),
}

impl<'a> IdentityIndex<'a> {
    fn new(identities: &'a [u64]) -> Self {
        match identities.is_sorted() {
            true => Self::Ordered(identities),
            false => Self::Unordered(
                identities
                    .iter()
                    .enumerate()
                    .map(|(index, &identity)| (identity, index))
                    .collect(),
            ),
        }
    }

    fn actor(&self, identity: u64) -> Option<usize> {
        match self {
            Self::Ordered(identities) => identities.binary_search(&identity).ok(),
            Self::Unordered(identities) => identities.get(&identity).copied(),
        }
    }
}

struct ShareAccount {
    firm: usize,
    household: usize,
    units: u32,
}

impl ShareAccount {
    fn parties(&self) -> [usize; 2] {
        [self.firm, self.household]
    }
}

fn share_index(accounts: &[ShareAccount], actors: usize) -> Result<Segmented<u32>> {
    let entries = accounts
        .len()
        .checked_mul(2)
        .context("too many share accounts")?;
    Ok(u32::try_from(entries).map(|_| {
        Segmented::grouped(
            actors,
            accounts.iter().enumerate().flat_map(|(index, account)| {
                account.parties().map(|actor| Member {
                    group: actor,
                    entry: index as u32,
                })
            }),
        )
    })?)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DistributionShare {
    firm: u32,
    units: u32,
}

pub(in crate::simulation) struct OwnershipRuntime {
    shares: CubeTensor,
    beneficiaries: CubeTensor,
    offsets: CubeTensor,
    entries: CubeTensor,
    payments: CubeTensor,
}
impl OwnershipRuntime {
    pub fn new(device: &Device, state: &State) -> Result<Self> {
        let actors = IdentityIndex::new(state.actors.identities());
        let accounts = state
            .ownership
            .iter()
            .try_fold(Vec::new(), |accounts, ownership| {
                let firm = actors
                    .actor(ownership.firm)
                    .context("missing ownership firm")?;
                ownership
                    .shares
                    .iter()
                    .try_fold(accounts, |mut accounts, share| {
                        accounts.push(ShareAccount {
                            firm,
                            household: actors
                                .actor(share.household)
                                .context("missing shareholder")?,
                            units: share.units,
                        });
                        anyhow::Ok(accounts)
                    })
            })?;
        let index = share_index(&accounts, state.actors.len())?;
        let shares = accounts
            .iter()
            .map(|account| {
                Ok(DistributionShare {
                    firm: u32::try_from(account.firm)?,
                    units: account.units,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            payments: device.empty(shares.len().max(1) * 2),
            shares: device.tensor(bytemuck::cast_slice(&shares)),
            beneficiaries: device.tensor(
                &accounts
                    .iter()
                    .map(|account| account.household as u32)
                    .collect::<Vec<_>>(),
            ),
            offsets: device.tensor(&index.offsets(0).collect::<Vec<_>>()),
            entries: device.tensor(&index.entries),
        })
    }
    pub fn distribute(
        &self,
        DeviceEconomy {
            device,
            state,
            actors,
            config,
        }: DeviceEconomy<'_>,
        control: &CubeTensor,
    ) {
        OwnershipPayments::launch_elements(
            device,
            self.shares.meta.num_elements() / 2,
            PaymentInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                shares: self.shares.buffer_arg(),
                beneficiaries: self.beneficiaries.buffer_arg(),
                payments: self.payments.buffer_arg(),
                control: control.buffer_arg(),
            },
        );
        OwnershipDistribution::launch_elements(
            device,
            config.actors as usize,
            DistributionInputLaunch {
                state: state.buffer_arg(),
                config: config.launch(),
                shares: self.shares.buffer_arg(),
                offsets: self.offsets.buffer_arg(),
                entries: self.entries.buffer_arg(),
                payments: self.payments.buffer_arg(),
                control: control.buffer_arg(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct PaymentInput {
    state: Box<[Ticks]>,
    actors: Box<[u32]>,
    config: EconomyConfig,
    shares: Box<[Vector<u32, Const<2>>]>,
    beneficiaries: Box<[u32]>,
    payments: Box<[Ticks]>,
    control: Box<[Atomic<u32>]>,
}

#[derive(CubeType, CubeLaunch)]
struct DistributionInput {
    state: Box<[Ticks]>,
    config: EconomyConfig,
    shares: Box<[Vector<u32, Const<2>>]>,
    offsets: Box<[u32]>,
    entries: Box<[u32]>,
    payments: Box<[Ticks]>,
    control: Box<[Atomic<u32>]>,
}

struct OwnershipPayments;
struct OwnershipDistribution;

#[cube]
impl Kernel for OwnershipPayments {
    type Input = PaymentInput;

    fn execute(mut input: PaymentInput) {
        payments(
            &TickLedger::new(&input.state, &input.config),
            &ActorTable::with_stride(&input.actors, input.config.actors as usize),
            &input.shares,
            &input.beneficiaries,
            &mut input.payments,
            &input.control,
        );
    }
}

#[cube]
impl Kernel for OwnershipDistribution {
    type Input = DistributionInput;

    fn execute(mut input: DistributionInput) {
        distribute(
            &mut input.state,
            &input.config,
            &input.shares,
            &input.offsets,
            &input.entries,
            &input.payments,
            &input.control,
        );
    }
}

#[cube]
fn payments(
    ledger: &TickLedger<'_>,
    actors: &ActorTable<'_>,
    shares: &[Vector<u32, Const<2>>],
    beneficiaries: &[u32],
    payments: &mut [Ticks],
    control: &[Atomic<u32>],
) {
    let index = ABSOLUTE_POS;
    if index < shares.len() {
        let share = shares[index];
        let firm = share.extract(0usize);
        let units = share.extract(1usize);
        let config = ledger.config;
        let cash = ledger.value(Field::Cash, firm);
        let kind = actors.kind(firm);
        let reserve = firm_reserve(config, kind, ledger.value(Field::OperatingReserve, firm));
        let amount = ratio(positive(cash, reserve), config.distribution_rate, 1000);
        amount.faults.record(control);
        let payment = ratio(amount.value, units, 1_000_000);
        payment.faults.record(control);
        let beneficiary = beneficiaries[index];
        let estate = ledger.value(Field::EstateSettled, beneficiary);
        payments[index] = select(
            estate.extract(0usize) == code_word::<EstateStatus>(EstateStatus::Unclaimed),
            zero(),
            payment.value,
        );
    }
}

#[cube]
fn distribute(
    state: &mut [Ticks],
    config: &EconomyConfig,
    shares: &[Vector<u32, Const<2>>],
    offsets: &[u32],
    entries: &[u32],
    payments: &[Ticks],
    control: &[Atomic<u32>],
) {
    let actor = ABSOLUTE_POS as u32;
    if actor < config.actors && offsets[actor as usize] < offsets[actor as usize + 1] {
        let start = offsets[actor as usize];
        let end = offsets[actor as usize + 1];
        let mut total = zero();
        for index in start..end {
            let accrued = plus(total, payments[entries[index as usize] as usize]);
            accrued.faults.record(control);
            total = accrued.value;
        }
        let coordinate = config.coordinate(field_word(Field::Cash), actor);
        state[coordinate as usize] = account_balance(
            state[coordinate as usize],
            total,
            shares[entries[start as usize] as usize].extract(0usize),
            actor,
            control,
        );
    }
}

#[cube]
fn account_balance(
    cash: Ticks,
    total: Ticks,
    firm: u32,
    actor: u32,
    control: &[Atomic<u32>],
) -> Ticks {
    let mut balance = minus(cash, total);
    if firm != actor {
        let credited = plus(cash, total);
        credited.faults.record(control);
        balance = credited.value;
    }
    balance
}

#[cfg(test)]
#[derive(CubeType, CubeLaunch)]
struct OriginalDistributionInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomyConfig,
    shares: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
}

#[cfg(test)]
struct OriginalDistribution;

#[cfg(test)]
#[cube]
impl Kernel for OriginalDistribution {
    type Input = OriginalDistributionInput;

    fn execute(mut input: OriginalDistributionInput) {
        let state: &mut [u32] = &mut input.state;
        let actors: &[u32] = &input.actors;
        let config = &input.config;
        let shares: &[u32] = &input.shares;
        let control: &[Atomic<u32>] = &input.control;
        if ABSOLUTE_POS == 0 {
            let table = ActorTable::with_stride(actors, config.actors as usize);
            let mut cursor = 1usize;
            for _ in 0..shares[0usize] {
                let firm = shares[cursor];
                let count = shares[cursor + 1];
                cursor += 2;
                let cash = load(state, config.coordinate(field_word(Field::Cash), firm));
                let kind = table.kind(firm);
                let reserve = maximum(
                    load(
                        state,
                        config.coordinate(field_word(Field::OperatingReserve), firm),
                    ),
                    select(
                        kind.produces(Good::Housing),
                        zero(),
                        ticks(config.reserve_low, config.reserve_high),
                    ),
                );
                let amount = ratio(positive(cash, reserve), config.distribution_rate, 1000);
                amount.faults.record(control);
                let mut distributed = zero();
                for _ in 0..count {
                    let owner = shares[cursor];
                    let units = shares[cursor + 1];
                    cursor += 2;
                    let estate = load(
                        state,
                        config.coordinate(field_word(Field::EstateSettled), owner),
                    );
                    let eligible = estate.extract(0usize)
                        != code_word::<EstateStatus>(EstateStatus::Unclaimed);
                    let payment = ratio(select(eligible, amount.value, zero()), units, 1_000_000);
                    payment.faults.record(control);
                    let prior = load(state, config.coordinate(field_word(Field::Cash), owner));
                    let next = plus(prior, payment.value);
                    next.faults.record(control);
                    store(
                        state,
                        config.coordinate(field_word(Field::Cash), owner),
                        next.value,
                    );
                    let accrued = plus(distributed, payment.value);
                    accrued.faults.record(control);
                    distributed = accrued.value;
                }
                store(
                    state,
                    config.coordinate(field_word(Field::Cash), firm),
                    minus(cash, distributed),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        Experiment, Scenario,
        enterprise::{Ownership, OwnershipShare},
    };
    use crate::simulation::economy::configuration::Configuration;
    use crate::simulation::{
        encode,
        storage::layout::{ActorLayout, ActorMetadataRows},
        system::LaunchShape,
    };
    use std::collections::BTreeMap;

    #[test]
    fn parallel_dividends_match_serial_with_ordered_and_unordered_identities_on_gpu() -> Result<()>
    {
        let mut scenario_config = Scenario::baseline(193, 42, Experiment::Baseline)?
            .config()
            .clone();
        scenario_config.firms = 65;
        let scenario = Scenario::new(scenario_config)?;
        let mut initial = scenario.initial()?;
        initial.ownership = initial
            .actors
            .iter()
            .enumerate()
            .filter(|(_, actor)| actor.kind.is_firm())
            .map(|(index, actor)| {
                Ownership::new(Ownership {
                    firm: actor.identity,
                    shares: vec![
                        OwnershipShare {
                            household: initial.actors.at(0).identity,
                            units: 333_333,
                        },
                        OwnershipShare {
                            household: initial.actors.at(index % 192 + 1).identity,
                            units: 666_667,
                        },
                    ],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let actors = initial
            .actors
            .iter()
            .enumerate()
            .map(|(index, actor)| (actor.identity, index as u32))
            .collect::<BTreeMap<_, _>>();
        let mut original = vec![initial.ownership.len() as u32];
        for ownership in &initial.ownership {
            original.extend([actors[&ownership.firm], ownership.shares.len() as u32]);
            original.extend(
                ownership
                    .shares
                    .iter()
                    .flat_map(|share| [actors[&share.household], share.units]),
            );
        }
        for actor in 193..initial.actors.len() {
            initial.set(Field::Cash, actor, (1 << 40) + actor as u64 * 101);
            initial.set(Field::OperatingReserve, actor, (actor as u64 % 3) << 40);
        }
        initial.set(Field::EstateSettled, 2, EstateStatus::Unclaimed as u64);
        initial.set(Field::LivingMembers, 2, 0);
        let workgroup = 64;
        let mut initial = initial.clone();
        if workgroup >= 128 {
            let reverse = |identity| u64::MAX - identity;
            for index in 0..initial.actors.len() {
                let mut actor = initial.actors.at(index);
                actor.identity = reverse(actor.identity);
                initial.actors.set(index, actor);
            }
            for ownership in &mut initial.ownership {
                ownership.firm = reverse(ownership.firm);
                for share in &mut ownership.shares {
                    share.household = reverse(share.household);
                }
            }
        }
        let device = crate::simulation::tests::device(workgroup)?;
        let original = device.tensor(&original);
        let runtime = OwnershipRuntime::new(&device, &initial)?;
        let rows = initial
            .actors
            .iter()
            .map(|actor| ActorLayout::new(&actor, &scenario))
            .collect::<ActorMetadataRows>();
        let actors = device.tensor(&rows.words());
        let mut config = Configuration::new(&device, &scenario, &initial);
        for rate in [0, 333, 1000] {
            config.distribution_rate = rate;
            for cash in [5000, u64::MAX] {
                initial.set(Field::Cash, 0, cash);
                let words = encode(&initial.values);
                let actual = device.tensor(bytemuck::cast_slice(&words));
                let expected = device.tensor(bytemuck::cast_slice(&words));
                let control = ControlBuffer::new(&device);
                OriginalDistribution::launch(
                    &device,
                    LaunchShape::new(CubeCount::Static(1, 1, 1), CubeDim::new_1d(workgroup)),
                    OriginalDistributionInputLaunch {
                        state: expected.buffer_arg(),
                        actors: actors.buffer_arg(),
                        config: config.launch(),
                        shares: original.buffer_arg(),
                        control: control.tensor().buffer_arg(),
                    },
                );
                let actual_control = ControlBuffer::new(&device);
                runtime.distribute(
                    DeviceEconomy {
                        device: &device,
                        state: &actual,
                        actors: &actors,
                        config: &config,
                    },
                    actual_control.tensor(),
                );
                let expected_faults = control.read(&device)?.fault_flags()?;
                assert_eq!(
                    actual_control.read(&device)?.fault_flags()?,
                    expected_faults
                );
                assert_eq!(
                    device.read(&actual)?,
                    device.read(&expected)?,
                    "workgroup {workgroup}, rate {rate}, cash {cash}"
                );
            }
        }
        Ok(())
    }
}
