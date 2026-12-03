mod bank;
mod credit;
mod payments;
mod policies;
mod scan;
mod support;
mod systems;

use super::storage::rows::{RowIndex, row_layout};
use super::{
    Device,
    gpu::control::ControlBuffer,
    storage::{
        codes::{ConsentCode, code_word},
        layout::{TICK_WORDS, decode},
        words::*,
    },
    system::{AsBufferArg, System},
};
use crate::{
    domain::{codes::word_codes, finance::*},
    ledger::Coordinate,
};
use anyhow::{Context, Result, anyhow};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::BTreeMap;
use systems::*;

pub use payments::{
    BankAccount, BankPayment, BankPaymentResult, bank_payments, post_bank_payments,
};
pub use policies::{
    BudgetPolicy, BudgetResult, DiscountFlow, DiscountPlan, DiscountedValue, SignedAmount,
};
pub use policies::{
    CashFlow, DivisiblePool, FinancePolicies, FundingPlan, FundingResult, LendingInput,
    LendingResult, PoolResult,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinancialActorKind {
    Household,
    Firm,
}

#[derive(Clone, Copy, Debug)]
pub struct FinancialActor {
    pub identity: u64,
    pub cash: Coordinate,
    pub kind: FinancialActorKind,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum BankTotal {
    Reserve,
    Principal,
    Interest,
    Active,
    Overdue,
}

impl BankTotal {
    const CHANNELS: usize = 5;
}

row_layout!(BankMetaRows, BankMeta {
    state: u32 => STATE,
    first_loan: u32 => FIRST_LOAN,
    loan_count: u32 => LOAN_COUNT,
    minimum_capital: u32 => MINIMUM_CAPITAL,
    risk_weight: u32 => RISK_WEIGHT,
});

row_layout!(LoanMetaRows, LoanMeta {
    state: u32 => STATE,
    cash: u32 => CASH,
    requested: crate::ledger::TickLayout => REQUESTED,
    target_cash: crate::ledger::TickLayout => TARGET_CASH,
    first_day: u32 => FIRST_DAY,
    term: u32 => TERM,
    daily_rate: u32 => DAILY_RATE,
    surplus: crate::ledger::TickLayout => SURPLUS,
    debt_service: crate::ledger::TickLayout => DEBT_SERVICE,
    service_fraction: u32 => SERVICE_FRACTION,
    advance: u32 => ADVANCE,
    collateral: crate::ledger::TickLayout => COLLATERAL,
    secured: crate::ledger::TickLayout => SECURED,
    consent: u32 => CONSENT,
});

row_layout!(SupportMetaRows, SupportMeta {
    cash: u32 => CASH,
    target: crate::ledger::TickLayout => TARGET,
    consent: u32 => CONSENT,
});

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
    fn event(self) -> Option<crate::ledger::Decision> {
        match self {
            Self::NoEvent => None,
            Self::Accepted => Some(crate::ledger::Decision::Accepted),
            Self::Rejected => Some(crate::ledger::Decision::Rejected),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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
    support: CubeTensor,
    scanned: CubeTensor,
    bank_scan: scan::Scan,
    support_scan: scan::Scan,
    output: CubeTensor,
    control: ControlBuffer,
    decisions: CubeTensor,
    last_event_count: std::cell::Cell<usize>,
    last_support_count: std::cell::Cell<usize>,
    bank_count: usize,
    support_count: usize,
    loan_count: usize,
    layout: FinanceLayout,
    support_mode: SupportMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SupportMode {
    Absent,
    Present,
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
        match expected == layout
            && coordinates.len() == actors.len()
            && coordinates
                .iter()
                .all(|&coordinate| coordinate < layout.banks)
        {
            true => Ok(()),
            false => Err(anyhow!(
                "financial coordinate layout overlaps actor resources"
            )),
        }?;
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
            .collect::<BankMetaRows>();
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
                consent: ConsentCode::from(loan.consent).into(),
            })
            .collect::<LoanMetaRows>();
        let recipients = admitted
            .support
            .as_ref()
            .map(|support| {
                support
                    .recipients
                    .iter()
                    .map(|recipient| SupportMeta {
                        cash: actor_map[&recipient.household],
                        target: recipient.target_cash.into(),
                        consent: ConsentCode::from(recipient.consent).into(),
                    })
                    .collect::<SupportMetaRows>()
            })
            .unwrap_or_default();
        let scratch = recipients
            .len()
            .max(banks.len() * BankTotal::CHANNELS)
            .max(1)
            * TICK_WORDS;
        let bank_scan = scan::Scan::new(device, banks.len(), BankTotal::CHANNELS);
        let support_scan = scan::Scan::new(device, recipients.len(), 1);
        Ok(Self {
            banks: with_trailing_word(device, &banks.words()),
            loans: with_trailing_word(device, &loans.words()),
            support: with_trailing_word(device, &recipients.words()),
            scanned: device.empty(bank_scan.words().max(support_scan.words())),
            bank_scan,
            support_scan,
            output: device.empty(scratch + 4 * TICK_WORDS),
            control: ControlBuffer::new(device),
            decisions: device.empty(loans.len().max(1)),
            last_event_count: std::cell::Cell::new(0),
            last_support_count: std::cell::Cell::new(0),
            bank_count: banks.len(),
            support_count: recipients.len(),
            loan_count: loans.len(),
            layout,
            support_mode: match admitted.support {
                Some(_) => SupportMode::Present,
                None => SupportMode::Absent,
            },
        })
    }

    fn check_state(&self, state: &CubeTensor) -> Result<()> {
        match state.meta.shape()[0] >= self.layout.end as usize * TICK_WORDS {
            true => Ok(()),
            false => Err(anyhow!("financial state buffer is incomplete")),
        }
    }

    pub fn phase(
        &self,
        device: &Device,
        state: &CubeTensor,
        day: u32,
        stage: FinanceStage,
    ) -> Result<()> {
        self.check_state(state)?;
        self.control.clear(device);
        BankAccounting::launch_elements(
            device,
            self.bank_count,
            BankInputLaunch {
                state: state.buffer_arg(),
                banks: self.banks.buffer_arg(),
                loans: self.loans.buffer_arg(),
                output: self.scanned.buffer_arg(),
                decisions: self.decisions.buffer_arg(),
                control: self.control.tensor().buffer_arg(),
                day,
                count: self.bank_count as u32,
                stage,
            },
        );
        let control = self.control.read(device)?;
        self.last_event_count.set(control.phase_data()? as usize);
        control.faults()
    }

    pub fn support(&self, device: &Device, state: &CubeTensor) -> Result<()> {
        self.check_state(state)?;
        self.control.clear(device);
        self.last_event_count.set(0);
        self.last_support_count.set(0);
        match self.support_mode {
            SupportMode::Absent => (),
            SupportMode::Present => {
                SupportNeeds::launch_elements(
                    device,
                    self.support_count,
                    SupportNeedsInputLaunch {
                        state: state.buffer_arg(),
                        recipients: self.support.buffer_arg(),
                        output: self.scanned.buffer_arg(),
                        count: self.support_count as u32,
                    },
                );
                let scanned = self.scan(device, &self.support_scan)?;
                SupportPlanning::launch_elements(
                    device,
                    self.support_count + 1,
                    SupportPlanInputLaunch {
                        state: state.buffer_arg(),
                        recipients: self.support.buffer_arg(),
                        scanned: scanned.buffer_arg(),
                        output: self.output.buffer_arg(),
                        control: self.control.tensor().buffer_arg(),
                        count: self.support_count as u32,
                        treasury: self.layout.treasury,
                    },
                );
                let control = self.control.read(device)?.checked()?;
                self.last_event_count.set(control.phase_data()? as usize);
                self.last_support_count.set(self.last_event_count.get());
                SupportPosting::launch_elements(
                    device,
                    self.support_count + 1,
                    SupportPostInputLaunch {
                        state: state.buffer_arg(),
                        recipients: self.support.buffer_arg(),
                        output: self.output.buffer_arg(),
                        count: self.support_count as u32,
                        treasury: self.layout.treasury,
                    },
                );
            }
        }
        Ok(())
    }

    fn scan<'a>(&'a self, device: &Device, plan: &scan::Scan) -> Result<&'a CubeTensor> {
        plan.run(device, &self.scanned, self.control.tensor());
        self.control.check(device)?;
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
        let support_treasury = match self.support_mode {
            SupportMode::Absent => 0,
            SupportMode::Present => read_tick(device, state, self.layout.treasury as usize)?,
        };
        Ok(FinanceObservation {
            bank_reserves,
            support_treasury,
            principal,
            interest_due,
            active_loans,
            overdue_loans,
        })
    }

    pub fn loan_count(&self) -> usize {
        self.loan_count
    }

    pub fn last_event_count(&self) -> usize {
        self.last_event_count.get()
    }

    pub fn support_decisions(&self) -> Vec<crate::ledger::Decision> {
        vec![crate::ledger::Decision::Accepted; self.last_support_count.get()]
    }

    pub fn decisions(&self, device: &Device) -> Result<Vec<crate::ledger::Decision>> {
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

fn with_trailing_word(device: &Device, words: &[u32]) -> CubeTensor {
    device.tensor(
        &words
            .iter()
            .copied()
            .chain(std::iter::once(0))
            .collect::<Vec<_>>(),
    )
}
