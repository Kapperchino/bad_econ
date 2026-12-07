use super::{ITEM, RECORD_WORD, StateWords, firm_reserve, word_count};
use crate::domain::{Field, State, enterprise::EstateStatus};
use crate::ledger::TickLayout;
use crate::simulation::DeviceEconomy;
use crate::simulation::economy::configuration::{EconomyConfig, EconomySettings};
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
    control: Box<[u32]>,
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
    control: Box<[u32]>,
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
                        &mut input.control,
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

    fn execute(mut input: DistributionInput, space: &Partitioning) {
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
                    &mut input.control,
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
    control: &mut [u32],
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
    control: &mut [u32],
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
fn account_balance(cash: Ticks, total: Ticks, firm: u32, actor: u32, control: &mut [u32]) -> Ticks {
    let mut balance = minus(cash, total);
    if firm != actor {
        let credited = plus(cash, total);
        credited.faults.record(control);
        balance = credited.value;
    }
    balance
}
