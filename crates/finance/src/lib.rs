use bad_econ_core::schedule::{HostStage, Schedule};
use bad_econ_domain::enumerated;
use bad_econ_domain::{Phase, ledger::Decision};
use bad_econ_world::host::EconomyHost;
use bad_econ_world::subsystem::{Hosts, Placed, Slot, Subsystem, Trace, Turn, hosted_stage};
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
    system::{AsBufferArg, ITEM, Tiling},
};
use bad_econ_domain::{Identity, codes::word_codes, finance::*, ledger::Coordinate};
use bank::{
    BankAuditInput, BankAuditInputLaunch, CreditInput, CreditInputLaunch, PortfolioLaunch,
    audit_banks, collect_loans, issue_loans,
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::BTreeMap;
use support::{
    SupportNeedInput, SupportNeedInputLaunch, SupportPlanInput, SupportPlanInputLaunch,
    SupportPostInput, SupportPostInputLaunch, measure_support_needs, plan_support, post_support,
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

    fn portfolio(&self) -> PortfolioLaunch {
        PortfolioLaunch {
            banks: self.banks.buffer_arg(),
            loans: self.loans.buffer_arg(),
            outcomes: self.outcomes.buffer_arg(),
            count: self.bank_count as u32,
            loan_count: self.loan_count as u32,
        }
    }

    fn credit(&self) -> CreditInputLaunch {
        CreditInputLaunch {
            portfolio: self.portfolio(),
            decisions: self.decisions.buffer_arg(),
        }
    }

    pub fn phase(&self, host: &EconomyHost<'_>, stage: FinanceStage) -> Result<usize> {
        self.check_state(host.economy().state)?;
        let device = host.device();
        let tiling = Tiling::over(ITEM, self.bank_count, device.workgroup());
        match stage {
            FinanceStage::Opening => {
                host.dispatch::<_, CreditInput>(collect_loans, tiling, |_| self.credit())
            }
            FinanceStage::Lending => {
                host.dispatch::<_, CreditInput>(issue_loans, tiling, |_| self.credit())
            }
            FinanceStage::Audit => {
                host.dispatch::<_, BankAuditInput>(audit_banks, tiling, |_| BankAuditInputLaunch {
                    portfolio: self.portfolio(),
                    totals: self.scanned.buffer_arg(),
                })
            }
        }
        let tally = PhaseTally::read(device, &self.outcomes, self.bank_count)?;
        tally.faults()?;
        Ok(tally.events)
    }

    pub fn support(&self, host: &EconomyHost<'_>) -> Result<usize> {
        self.check_state(host.economy().state)?;
        self.support
            .as_ref()
            .map_or(Ok(0), |program| self.distribute(host, program))
    }

    fn distribute(&self, host: &EconomyHost<'_>, program: &SupportProgram) -> Result<usize> {
        let device = host.device();
        let workgroup = device.workgroup();
        let count = program.count;
        let groups = (count + 1).div_ceil(workgroup as usize);
        host.dispatch::<_, SupportNeedInput>(
            measure_support_needs,
            Tiling::over(ITEM, count, workgroup),
            |_| SupportNeedInputLaunch {
                recipients: program.recipients.buffer_arg(),
                needs: self.scanned.buffer_arg(),
                count: count as u32,
            },
        );
        self.scan(host, &program.scan)?;
        host.dispatch::<_, SupportPlanInput>(
            plan_support,
            Tiling::over(ITEM, groups * workgroup as usize, workgroup),
            |_| SupportPlanInputLaunch {
                recipients: program.recipients.buffer_arg(),
                scanned: self.scanned.buffer_arg(),
                output: self.output.buffer_arg(),
                outcomes: self.outcomes.buffer_arg(),
                count: count as u32,
                treasury: self.layout.treasury,
            },
        );
        let tally = PhaseTally::read(device, &self.outcomes, groups)?;
        tally.faults()?;
        host.dispatch::<_, SupportPostInput>(
            post_support,
            Tiling::over(ITEM, count + 1, workgroup),
            |_| SupportPostInputLaunch {
                recipients: program.recipients.buffer_arg(),
                output: self.output.buffer_arg(),
                count: count as u32,
                treasury: self.layout.treasury,
            },
        );
        Ok(tally.events)
    }

    fn scan(&self, host: &EconomyHost<'_>, plan: &scan::Scan) -> Result<&CubeTensor> {
        plan.run(host, &self.scanned)?.into_result()?;
        Ok(&self.scanned)
    }

    pub fn observe(&self, host: &EconomyHost<'_>) -> Result<FinanceObservation> {
        self.phase(host, FinanceStage::Audit)?;
        let device = host.device();
        let state = host.economy().state;
        let totals = self.scan(host, &self.bank_scan)?;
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

impl Subsystem for FinanceRuntime {}

type FinanceTurn<'a> = Turn<'a, Option<FinanceRuntime>>;

impl FinanceRuntime {
    pub fn schedule<C: Hosts<Option<Self>>>(schedule: &mut Schedule<C>) {
        schedule
            .stage("collect_loans", lending_stage(FinanceStage::Opening))
            .within(Phase::Opening, Slot::Open);
        schedule
            .stage("issue_loans", lending_stage(FinanceStage::Lending))
            .within(Phase::Proposal, Slot::Open);
        schedule
            .stage(
                "support_households",
                hosted_stage(|turn: FinanceTurn<'_>| {
                    turn.runtime.iter().try_for_each(|finance| {
                        let grants = finance.support(&turn.world.hosted()?)?;
                        turn.evidence.events += grants;
                        if let Trace::Record = turn.trace {
                            turn.evidence
                                .decisions
                                .extend(std::iter::repeat_n(Decision::Accepted, grants));
                        }
                        Ok(())
                    })
                }),
            )
            .within(Phase::ProvisionPurchase, Slot::Open);
    }
}

fn lending_stage<C: Hosts<Option<FinanceRuntime>>>(stage: FinanceStage) -> HostStage<C> {
    hosted_stage(move |turn: FinanceTurn<'_>| {
        turn.runtime.iter().try_for_each(|finance| {
            turn.evidence.events += finance.phase(&turn.world.hosted()?, stage)?;
            if let Trace::Record = turn.trace {
                turn.evidence
                    .decisions
                    .extend(finance.decisions(&turn.world.device)?);
            }
            Ok(())
        })
    })
}
