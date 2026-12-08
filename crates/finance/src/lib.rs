use bad_econ_compute::system::{ITEM, ITEM_WORD, LOAN, LOAN_WORD, OUTCOME_WORD, TICK_WORD, WORD};
use bad_econ_domain::enumerated;
use bad_econ_domain::{Phase, PhaseEvidence, ledger::Decision};
use bad_econ_economy::subsystem::{Slot, Step, Subsystem, Trace};
use bad_econ_economy::world::World;
mod bank;
mod credit;
mod scan;
mod support;
mod systems;

use anyhow::{Context, Result};
pub use bad_econ_compute::storage::rows::word_layout;
pub use bad_econ_compute::{
    Device,
    storage::{
        codes::code_word,
        flags::FaultFlags,
        layout::{TICK_WORDS, decode},
        words::*,
    },
    system::{Binder, System, Tiling},
};
use bad_econ_domain::{Identity, codes::word_codes, finance::*, ledger::Coordinate};
use bank::{BankAccounting, BankTilesLaunch};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::BTreeMap;
use support::{
    SupportNeedTilesLaunch, SupportNeeds, SupportPlanTilesLaunch, SupportPlanning,
    SupportPostTilesLaunch, SupportPosting,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinancialActorKind {
    Household,
    Firm,
}

#[derive(Clone, Copy, Debug)]
pub struct FinancialActor {
    pub identity: Identity,
    pub cash: Coordinate,
    pub kind: FinancialActorKind,
}

enumerated! {
    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum BankTotal {
        Reserve,
        Principal,
        Interest,
        Active,
        Overdue,
    }
}

word_layout!(BankMeta {
    state: u32 => STATE,
    first_loan: u32 => FIRST_LOAN,
    loan_count: u32 => LOAN_COUNT,
    minimum_capital: u32 => MINIMUM_CAPITAL,
    risk_weight: u32 => RISK_WEIGHT,
});

word_layout!(LoanMeta {
    state: u32 => STATE,
    cash: u32 => CASH,
    requested: bad_econ_domain::ledger::TickLayout => REQUESTED,
    target_cash: bad_econ_domain::ledger::TickLayout => TARGET_CASH,
    first_day: u32 => FIRST_DAY,
    term: u32 => TERM,
    daily_rate: u32 => DAILY_RATE,
    surplus: bad_econ_domain::ledger::TickLayout => SURPLUS,
    debt_service: bad_econ_domain::ledger::TickLayout => DEBT_SERVICE,
    service_fraction: u32 => SERVICE_FRACTION,
    advance: u32 => ADVANCE,
    collateral: bad_econ_domain::ledger::TickLayout => COLLATERAL,
    secured: bad_econ_domain::ledger::TickLayout => SECURED,
    consent: u32 => CONSENT,
});

word_layout!(SupportMeta {
    cash: u32 => CASH,
    target: bad_econ_domain::ledger::TickLayout => TARGET,
    consent: u32 => CONSENT,
});

word_layout!(PhaseOutcome {
    faults: u32 => FAULTS,
    events: u32 => EVENTS,
});

struct PhaseTally {
    faults: u32,
    events: usize,
}

impl PhaseTally {
    fn read(device: &Device, outcomes: &CubeTensor, items: usize) -> Result<Self> {
        Ok(device
            .read_range(outcomes, 0, items * PhaseOutcome::WORDS)?
            .chunks_exact(PhaseOutcome::WORDS)
            .fold(
                Self {
                    faults: 0,
                    events: 0,
                },
                |tally, outcome| Self {
                    faults: tally.faults | outcome[PhaseOutcome::FAULTS],
                    events: tally.events + outcome[PhaseOutcome::EVENTS] as usize,
                },
            ))
    }

    fn faults(&self) -> Result<()> {
        FaultFlags::new(self.faults)?.into_result()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FinanceStage {
    Opening,
    Lending,
    Audit,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoanDecision {
    NoEvent = 0,
    Accepted = 1,
    Rejected = 2,
}
}

impl LoanDecision {
    fn event(self) -> Option<bad_econ_domain::ledger::Decision> {
        match self {
            Self::NoEvent => None,
            Self::Accepted => Some(bad_econ_domain::ledger::Decision::Accepted),
            Self::Rejected => Some(bad_econ_domain::ledger::Decision::Rejected),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FinanceObservation {
    pub bank_reserves: u64,
    pub support_treasury: u64,
    pub principal: u64,
    pub interest_due: u64,
    pub active_loans: u64,
    pub overdue_loans: u64,
}
impl FinanceObservation {
    pub fn cash(&self) -> Result<u64> {
        self.bank_reserves
            .checked_add(self.support_treasury)
            .context("financial cash total overflow")
    }
}

pub struct FinanceRuntime {
    banks: CubeTensor,
    loans: CubeTensor,
    support: Option<SupportProgram>,
    scanned: CubeTensor,
    bank_scan: scan::Scan,
    output: CubeTensor,
    outcomes: CubeTensor,
    decisions: CubeTensor,
    bank_count: usize,
    loan_count: usize,
    layout: FinanceLayout,
}

struct SupportProgram {
    recipients: CubeTensor,
    scan: scan::Scan,
    count: usize,
}

impl FinanceRuntime {
    pub fn new(
        device: &Device,
        config: &FinanceConfig,
        layout: FinanceLayout,
        actors: &[FinancialActor],
    ) -> Result<Self> {
        let ids = actors
            .iter()
            .map(|actor| actor.identity)
            .collect::<Vec<_>>();
        let households = actors
            .iter()
            .filter(|actor| actor.kind == FinancialActorKind::Household)
            .map(|actor| actor.identity)
            .collect::<Vec<_>>();
        let admitted = FinanceConfig::new(config.clone(), &ids, &households)?;
        let expected = admitted.layout(layout.banks as usize)?;
        let coordinates = actors
            .iter()
            .map(|actor| actor.cash.0)
            .collect::<std::collections::BTreeSet<_>>();
        (expected == layout
            && coordinates.len() == actors.len()
            && coordinates
                .iter()
                .all(|&coordinate| coordinate < layout.banks))
        .then_some(())
        .context("financial coordinate layout overlaps actor resources")?;
        let actor_map = actors
            .iter()
            .map(|actor| (actor.identity, actor.cash.0))
            .collect::<BTreeMap<_, _>>();
        let banks = admitted
            .banks
            .iter()
            .enumerate()
            .map(|(index, bank)| {
                let first = admitted
                    .loans
                    .partition_point(|loan| loan.bank < bank.identity);
                let end = admitted
                    .loans
                    .partition_point(|loan| loan.bank <= bank.identity);
                BankMeta {
                    state: layout.banks + index as u32,
                    first_loan: first as u32,
                    loan_count: (end - first) as u32,
                    minimum_capital: bank.minimum_capital,
                    risk_weight: bank.risk_weight,
                }
            })
            .collect::<Vec<_>>();
        let loans = admitted
            .loans
            .iter()
            .enumerate()
            .map(|(index, loan)| LoanMeta {
                state: layout.loans + index as u32,
                cash: actor_map[&loan.borrower],
                requested: loan.requested.into(),
                target_cash: loan.target_cash.into(),
                first_day: loan.first_day,
                term: loan.term,
                daily_rate: loan.daily_rate,
                surplus: loan.surplus.into(),
                debt_service: loan.debt_service.into(),
                service_fraction: loan.service_fraction,
                advance: loan.advance,
                collateral: loan.collateral.into(),
                secured: loan.secured.into(),
                consent: loan.consent.into(),
            })
            .collect::<Vec<_>>();
        let support = admitted.support.as_ref().map(|support| {
            let recipients = support
                .recipients
                .iter()
                .map(|recipient| SupportMeta {
                    cash: actor_map[&recipient.household],
                    target: recipient.target_cash.into(),
                    consent: recipient.consent.into(),
                })
                .collect::<Vec<_>>();
            SupportProgram {
                recipients: device.record_tensor(&recipients),
                scan: scan::Scan::new(device, recipients.len(), 1),
                count: recipients.len(),
            }
        });
        let recipients = support.as_ref().map_or(0, |program| program.count);
        let channels = BankTotal::ALL.len();
        let scratch = recipients.max(banks.len() * channels).max(1) * TICK_WORDS;
        let bank_scan = scan::Scan::new(device, banks.len(), channels);
        let support_words = support.as_ref().map_or(0, |program| program.scan.words());
        Ok(Self {
            banks: device.record_tensor(&banks),
            loans: device.record_tensor(&loans),
            scanned: device.empty(bank_scan.words().max(support_words)),
            bank_scan,
            output: device.empty(scratch + 4 * TICK_WORDS),
            outcomes: device.empty(
                banks
                    .len()
                    .max((recipients + 1).div_ceil(device.workgroup() as usize))
                    * PhaseOutcome::WORDS,
            ),
            decisions: device.empty(loans.len().max(1)),
            bank_count: banks.len(),
            loan_count: loans.len(),
            layout,
            support,
        })
    }

    fn check_state(&self, state: &CubeTensor) -> Result<()> {
        (state.meta.shape()[0] >= self.layout.end as usize * TICK_WORDS)
            .then_some(())
            .context("financial state buffer is incomplete")
    }

    pub fn phase(
        &self,
        device: &Device,
        state: &CubeTensor,
        day: u32,
        stage: FinanceStage,
    ) -> Result<usize> {
        self.check_state(state)?;
        let words = state.meta.shape()[0];
        let totals = self.scanned.meta.shape()[0];
        BankAccounting::launch_tiled(
            device,
            Tiling::over(ITEM, self.bank_count, device.workgroup())
                .axis(ITEM_WORD, BankMeta::WORDS)
                .axis(LOAN, self.loan_count)
                .axis(LOAN_WORD, LoanMeta::WORDS)
                .axis(WORD, words.max(totals))
                .axis(OUTCOME_WORD, PhaseOutcome::WORDS),
            |binder| BankTilesLaunch {
                state: binder.bind(state, &[WORD], &[words]),
                banks: binder.bind(
                    &self.banks,
                    &[ITEM, ITEM_WORD],
                    &[self.bank_count, BankMeta::WORDS],
                ),
                loans: binder.bind(
                    &self.loans,
                    &[LOAN, LOAN_WORD],
                    &[self.loan_count, LoanMeta::WORDS],
                ),
                totals: binder.bind(&self.scanned, &[WORD], &[totals]),
                decisions: binder.bind(&self.decisions, &[LOAN], &[self.loan_count]),
                outcomes: binder.bind(
                    &self.outcomes,
                    &[ITEM, OUTCOME_WORD],
                    &[self.bank_count, PhaseOutcome::WORDS],
                ),
                day,
                count: self.bank_count as u32,
                loan_count: self.loan_count as u32,
                stage,
            },
        );
        let tally = PhaseTally::read(device, &self.outcomes, self.bank_count)?;
        tally.faults()?;
        Ok(tally.events)
    }

    pub fn support(&self, device: &Device, state: &CubeTensor) -> Result<usize> {
        self.check_state(state)?;
        self.support
            .as_ref()
            .map_or(Ok(0), |program| self.distribute(device, state, program))
    }

    fn distribute(
        &self,
        device: &Device,
        state: &CubeTensor,
        program: &SupportProgram,
    ) -> Result<usize> {
        let count = program.count;
        let words = state.meta.shape()[0];
        let scanned = self.scanned.meta.shape()[0];
        let recipients = |binder: &Binder<'_>| {
            binder.bind(
                &program.recipients,
                &[ITEM, ITEM_WORD],
                &[count, SupportMeta::WORDS],
            )
        };
        SupportNeeds::launch_tiled(
            device,
            Tiling::over(ITEM, count, device.workgroup())
                .axis(ITEM_WORD, SupportMeta::WORDS)
                .axis(WORD, words)
                .axis(TICK_WORD, TICK_WORDS),
            |binder| SupportNeedTilesLaunch {
                state: binder.bind(state, &[WORD], &[words]),
                recipients: recipients(binder),
                needs: binder.bind(&self.scanned, &[ITEM, TICK_WORD], &[count, TICK_WORDS]),
                count: count as u32,
            },
        );
        self.scan(device, &program.scan)?;
        let groups = (count + 1).div_ceil(device.workgroup() as usize);
        SupportPlanning::launch_tiled(
            device,
            Tiling::over(
                ITEM,
                groups * device.workgroup() as usize,
                device.workgroup(),
            )
            .axis(ITEM_WORD, SupportMeta::WORDS)
            .axis(WORD, words.max(scanned))
            .axis(TICK_WORD, TICK_WORDS)
            .axis(OUTCOME_WORD, groups * PhaseOutcome::WORDS),
            |binder| SupportPlanTilesLaunch {
                state: binder.bind(state, &[WORD], &[words]),
                recipients: recipients(binder),
                scanned: binder.bind(&self.scanned, &[WORD], &[scanned]),
                output: binder.bind(&self.output, &[ITEM, TICK_WORD], &[count + 1, TICK_WORDS]),
                outcomes: binder.bind(
                    &self.outcomes,
                    &[OUTCOME_WORD],
                    &[groups * PhaseOutcome::WORDS],
                ),
                count: count as u32,
                treasury: self.layout.treasury,
            },
        );
        let tally = PhaseTally::read(device, &self.outcomes, groups)?;
        tally.faults()?;
        SupportPosting::launch_tiled(
            device,
            Tiling::over(ITEM, count + 1, device.workgroup())
                .axis(ITEM_WORD, SupportMeta::WORDS)
                .axis(WORD, words)
                .axis(TICK_WORD, TICK_WORDS),
            |binder| SupportPostTilesLaunch {
                state: binder.bind(state, &[WORD], &[words]),
                recipients: recipients(binder),
                output: binder.bind(&self.output, &[ITEM, TICK_WORD], &[count + 1, TICK_WORDS]),
                count: count as u32,
                treasury: self.layout.treasury,
            },
        );
        Ok(tally.events)
    }

    fn scan<'a>(&'a self, device: &Device, plan: &scan::Scan) -> Result<&'a CubeTensor> {
        plan.run(device, &self.scanned)?.into_result()?;
        Ok(&self.scanned)
    }

    pub fn observe(
        &self,
        device: &Device,
        state: &CubeTensor,
        day: u32,
    ) -> Result<FinanceObservation> {
        self.phase(device, state, day, FinanceStage::Audit)?;
        let totals = self.scan(device, &self.bank_scan)?;
        let total = |channel: BankTotal| match self.bank_count {
            0 => Ok(0),
            count => read_tick(device, totals, channel as usize * count + count - 1),
        };
        let bank_reserves = total(BankTotal::Reserve)?;
        let principal = total(BankTotal::Principal)?;
        let interest_due = total(BankTotal::Interest)?;
        let active_loans = total(BankTotal::Active)?;
        let overdue_loans = total(BankTotal::Overdue)?;
        let support_treasury = self
            .support
            .as_ref()
            .map(|_| read_tick(device, state, self.layout.treasury as usize))
            .transpose()?
            .unwrap_or(0);
        Ok(FinanceObservation {
            bank_reserves,
            support_treasury,
            principal,
            interest_due,
            active_loans,
            overdue_loans,
        })
    }

    pub fn decisions(&self, device: &Device) -> Result<Vec<bad_econ_domain::ledger::Decision>> {
        match self.loan_count {
            0 => Ok(Vec::new()),
            count => device
                .read_range(&self.decisions, 0, count)?
                .into_iter()
                .filter_map(|word| {
                    LoanDecision::try_from(word)
                        .map(LoanDecision::event)
                        .transpose()
                })
                .collect(),
        }
    }
}

fn read_tick(device: &Device, tensor: &CubeTensor, coordinate: usize) -> Result<u64> {
    decode(&device.read_range(tensor, coordinate * TICK_WORDS, TICK_WORDS)?)
        .into_iter()
        .next()
        .context("missing financial tick")
}

impl Subsystem for FinanceRuntime {
    fn step(&mut self, world: &mut World, step: Step, evidence: &mut PhaseEvidence) -> Result<()> {
        let lend = |stage, evidence: &mut PhaseEvidence| -> Result<()> {
            evidence.events += self.phase(
                &world.device,
                &world.economy.state,
                world.clock.kernel_day()?,
                stage,
            )?;
            if let Trace::Record = step.trace {
                evidence.decisions.extend(self.decisions(&world.device)?);
            }
            Ok(())
        };
        match (step.slot, step.phase) {
            (Slot::Open, Phase::Opening) => lend(FinanceStage::Opening, evidence),
            (Slot::Open, Phase::Proposal) => lend(FinanceStage::Lending, evidence),
            (Slot::Open, Phase::ProvisionPurchase) => {
                let grants = self.support(&world.device, &world.economy.state)?;
                evidence.events += grants;
                if let Trace::Record = step.trace {
                    evidence
                        .decisions
                        .extend(std::iter::repeat_n(Decision::Accepted, grants));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
