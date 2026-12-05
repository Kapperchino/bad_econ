use super::{ITEM, RECORD_WORD, StateWords, firm_reserve, word_count};
#[cfg(test)]
use crate::domain::Good;
use crate::domain::{Field, State, enterprise::EstateStatus};
use crate::ledger::TickLayout;
use crate::simulation::DeviceEconomy;
use crate::simulation::economy::configuration::{EconomyConfig, EconomySettings};
#[cfg(test)]
use crate::simulation::gpu::control::ControlBuffer;
use crate::simulation::{
    Device,
    storage::{
        codes::{KernelActorKind, code_word},
        layout::ActorLayout,
        rows::word_layout,
        segments::{Member, Segmented},
        tiles::{Row, RowMut, Words},
        words::*,
    },
    system::{AsBufferArg, Kernel, Partitioning, System, Tiling},
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensor;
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

word_layout!(
    struct DistributionShare {
        firm: u32 => FIRM,
        units: u32 => UNITS,
    }
);

word_layout!(
    struct PaymentRecord {
        amount: TickLayout => AMOUNT,
    }
);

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
            payments: device.empty(shares.len().max(1) * PaymentRecord::WORDS),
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
        let shares = word_count(&self.shares) / DistributionShare::WORDS;
        OwnershipPayments::launch_tiled(
            device,
            Tiling::over(ITEM, shares, device.workgroup).axis(
                RECORD_WORD,
                DistributionShare::WORDS.max(PaymentRecord::WORDS),
            ),
            |binder| PaymentInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                shares: binder.bind(
                    &self.shares,
                    &[ITEM, RECORD_WORD],
                    &[shares, DistributionShare::WORDS],
                ),
                beneficiaries: binder.bind(&self.beneficiaries, &[ITEM], &[shares]),
                payments: binder.bind(
                    &self.payments,
                    &[ITEM, RECORD_WORD],
                    &[shares, PaymentRecord::WORDS],
                ),
                control: control.buffer_arg(),
                count: shares as u32,
            },
        );
        OwnershipDistribution::launch_tiled(
            device,
            Tiling::over(ITEM, config.actors as usize, device.workgroup),
            |_| DistributionInputLaunch {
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
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    shares: TileTensor<'static>,
    beneficiaries: TileTensor<'static>,
    payments: TileTensor<'static>,
    control: Box<[Atomic<u32>]>,
    count: u32,
}

#[derive(CubeType, CubeLaunch)]
struct DistributionInput {
    state: Box<[u32]>,
    config: EconomySettings,
    shares: Box<[u32]>,
    offsets: Box<[u32]>,
    entries: Box<[u32]>,
    payments: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
}

#[derive(CubeType, Clone)]
struct ActorKinds {
    words: Words,
    stride: u32,
}

#[cube]
impl ActorKinds {
    fn kind(&self, actor: u32) -> KernelActorKind {
        KernelActorKind::load(
            self.words
                .get(comptime!(ActorLayout::KIND as u32) * self.stride + actor),
        )
    }
}

#[derive(CubeType, Clone)]
struct ShareAccounts {
    shares: Words,
    offsets: Words,
    entries: Words,
    payments: Words,
}

#[cube]
impl ShareAccounts {
    fn entry(&self, index: u32) -> u32 {
        self.entries.get(index)
    }

    fn firm(&self, entry: u32) -> u32 {
        self.shares.get(
            entry * comptime!(DistributionShare::WORDS as u32)
                + comptime!(DistributionShare::FIRM as u32),
        )
    }

    fn payment(&self, entry: u32) -> Ticks {
        self.payments.amount(
            entry * comptime!(PaymentRecord::WORDS as u32)
                + comptime!(PaymentRecord::AMOUNT as u32),
        )
    }
}

struct OwnershipPayments;
struct OwnershipDistribution;

#[cube]
impl Kernel for OwnershipPayments {
    type Input = PaymentInput;

    fn execute(mut input: PaymentInput, space: &Partitioning) {
        let config = EconomyConfig::of(input.config);
        let ledger = StateWords::new(Words::buffer(&input.state), &config);
        let actors = ActorKinds {
            words: Words::buffer(&input.actors),
            stride: config.actors,
        };
        let shares = input.shares.tile(space);
        let beneficiaries = Words::of(&input.beneficiaries.tile(space), ITEM);
        let payments = input.payments.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(ITEM) as u32;
                if index < input.count {
                    let share = Row::of(&shares.at(&unit), RECORD_WORD);
                    let amount = payment(
                        &ledger,
                        &actors,
                        share.number(DistributionShare::FIRM),
                        share.number(DistributionShare::UNITS),
                        beneficiaries.get(index),
                        &input.control,
                    );
                    RowMut::of(payments.at(&unit)).set_amount(PaymentRecord::AMOUNT, amount);
                }
            }
        }
    }
}

#[cube]
impl Kernel for OwnershipDistribution {
    type Input = DistributionInput;

    fn execute(input: DistributionInput, space: &Partitioning) {
        let config = EconomyConfig::of(input.config);
        let mut ledger = StateWords::new(Words::buffer(&input.state), &config);
        let accounts = ShareAccounts {
            shares: Words::buffer(&input.shares),
            offsets: Words::buffer(&input.offsets),
            entries: Words::buffer(&input.entries),
            payments: Words::buffer(&input.payments),
        };
        for group in space {
            for unit in &group {
                distribute(
                    &mut ledger,
                    &accounts,
                    unit.origin(ITEM) as u32,
                    &input.control,
                );
            }
        }
    }
}

#[cube]
fn payment(
    ledger: &StateWords<'_>,
    actors: &ActorKinds,
    firm: u32,
    units: u32,
    beneficiary: u32,
    control: &[Atomic<u32>],
) -> Ticks {
    let config = ledger.config;
    let cash = ledger.value(Field::Cash, firm);
    let kind = actors.kind(firm);
    let reserve = firm_reserve(config, kind, ledger.value(Field::OperatingReserve, firm));
    let amount = ratio(positive(cash, reserve), config.distribution_rate, 1000);
    amount.faults.record(control);
    let payment = ratio(amount.value, units, 1_000_000);
    payment.faults.record(control);
    let estate = ledger.value(Field::EstateSettled, beneficiary);
    select(
        estate.extract(0usize) == code_word::<EstateStatus>(EstateStatus::Unclaimed),
        zero(),
        payment.value,
    )
}

#[cube]
fn distribute(
    ledger: &mut StateWords<'_>,
    accounts: &ShareAccounts,
    actor: u32,
    control: &[Atomic<u32>],
) {
    let start = accounts.offsets.get(actor);
    let end = accounts.offsets.get(actor + 1);
    if actor < ledger.config.actors && start < end {
        let mut total = zero();
        for index in start..end {
            let accrued = plus(total, accounts.payment(accounts.entry(index)));
            accrued.faults.record(control);
            total = accrued.value;
        }
        let cash = ledger.value(Field::Cash, actor);
        ledger.set(
            Field::Cash,
            actor,
            account_balance(
                cash,
                total,
                accounts.firm(accounts.entry(start)),
                actor,
                control,
            ),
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
    config: EconomySettings,
    shares: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
}

#[cfg(test)]
struct OriginalDistribution;

#[cfg(test)]
#[cube]
impl Kernel for OriginalDistribution {
    type Input = OriginalDistributionInput;

    fn execute(input: OriginalDistributionInput, space: &Partitioning) {
        let config = EconomyConfig::of(input.config);
        let mut ledger = StateWords::new(Words::buffer(&input.state), &config);
        let actors = ActorKinds {
            words: Words::buffer(&input.actors),
            stride: config.actors,
        };
        let shares = Words::buffer(&input.shares);
        for group in space {
            for unit in &group {
                if unit.origin(ITEM) == 0 {
                    serial_distribution(&mut ledger, &actors, &shares, &input.control);
                }
            }
        }
    }
}

#[cfg(test)]
#[cube]
fn serial_distribution(
    ledger: &mut StateWords<'_>,
    actors: &ActorKinds,
    shares: &Words,
    control: &[Atomic<u32>],
) {
    let config = ledger.config;
    let mut cursor = 1u32;
    for _ in 0..shares.get(0u32) {
        let firm = shares.get(cursor);
        let count = shares.get(cursor + 1);
        cursor += 2;
        let cash = ledger.value(Field::Cash, firm);
        let kind = actors.kind(firm);
        let reserve = maximum(
            ledger.value(Field::OperatingReserve, firm),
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
            let owner = shares.get(cursor);
            let units = shares.get(cursor + 1);
            cursor += 2;
            let estate = ledger.value(Field::EstateSettled, owner);
            let eligible =
                estate.extract(0usize) != code_word::<EstateStatus>(EstateStatus::Unclaimed);
            let payment = ratio(select(eligible, amount.value, zero()), units, 1_000_000);
            payment.faults.record(control);
            let next = plus(ledger.value(Field::Cash, owner), payment.value);
            next.faults.record(control);
            ledger.set(Field::Cash, owner, next.value);
            let accrued = plus(distributed, payment.value);
            accrued.faults.record(control);
            distributed = accrued.value;
        }
        ledger.set(Field::Cash, firm, minus(cash, distributed));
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
    use crate::simulation::{encode, storage::layout::ActorMetadataRows};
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
        let rows = ActorMetadataRows::from_actors(&scenario, &initial.actors);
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
                OriginalDistribution::launch_tiled(
                    &device,
                    Tiling::over(ITEM, 1, workgroup),
                    |_| OriginalDistributionInputLaunch {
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
