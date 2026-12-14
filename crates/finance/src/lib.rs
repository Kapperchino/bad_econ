mod bank;
mod credit;
mod support;
mod tables;

pub use bank::{audit_banks, collect_loans, issue_loans};
pub use support::{pay_support, request_support, support_households};
pub use tables::{
    Bank, BankReport, BankRule, Claimant, Loan, LoanDecision, LoanTerm, SupportGrant,
    SupportRequest, Treasury,
};

use anyhow::{Context, Result};
use bad_econ_compute::{Device, storage::layout::TICK_WORDS};
use bad_econ_core::{
    schedule::{HostStage, Schedule, StageAccess},
    table::{ColumnId, ColumnMarker, Extents, Storage, Table, TableName},
    world::{TableShape, TableStore},
};
use bad_econ_domain::{Identity, Phase, finance::*, ledger::Decision};
use bad_econ_world::{
    host::EconomyHost,
    subsystem::{Hosts, Placed, Slot, Subsystem, Trace, Turn, evidence},
    tables::Actor,
    world::World,
};
use burn_wgpu::CubeTensor;
use std::{collections::BTreeMap, sync::Arc};
use tables::{
    BankRuleMirror, ClaimantMirror, LoanTermMirror, bank_report, claimant, loan_term, treasury,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinancialActorKind {
    Household,
    Firm,
}

#[derive(Clone, Copy, Debug)]
pub struct FinancialActor {
    pub identity: Identity,
    pub row: u32,
    pub kind: FinancialActorKind,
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

struct Balances {
    bank: TableShape,
    loan: TableShape,
    treasury: TableShape,
}

pub struct FinanceRuntime {
    layout: FinanceLayout,
    balances: Balances,
    rules: TableStore,
    reports: TableStore,
    terms: TableStore,
    claimants: TableStore,
    supported: Support,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Support {
    Absent,
    Offered,
}

impl Support {
    fn rows(self) -> usize {
        match self {
            Self::Absent => 0,
            Self::Offered => 1,
        }
    }
}

impl FinanceRuntime {
    pub fn new(
        device: &Device,
        config: &FinanceConfig,
        layout: FinanceLayout,
        actors: &[FinancialActor],
    ) -> Result<Self> {
        let identities = actors
            .iter()
            .map(|actor| actor.identity)
            .collect::<Vec<_>>();
        let households = actors
            .iter()
            .filter(|actor| actor.kind == FinancialActorKind::Household)
            .map(|actor| actor.identity)
            .collect::<Vec<_>>();
        let admitted = FinanceConfig::new(config.clone(), &identities, &households)?;
        let rows = actors
            .iter()
            .map(|actor| (actor.identity, actor.row))
            .collect::<BTreeMap<_, _>>();
        (admitted.layout(layout.banks as usize)? == layout
            && rows.values().all(|&row| row < layout.banks))
        .then_some(())
        .context("financial coordinate layout overlaps actor resources")?;
        let recipients = admitted
            .support
            .as_ref()
            .map_or(&[][..], |support| &support.recipients);
        let extents = Extents::default();
        Ok(Self {
            layout,
            balances: Balances {
                bank: TableShape::of::<Bank>(&extents),
                loan: TableShape::of::<Loan>(&extents),
                treasury: TableShape::of::<Treasury>(&extents),
            },
            rules: TableStore::filled::<BankRule, BankRuleMirror, _>(
                device,
                &admitted.banks,
                |rules, row, bank| {
                    rules.set_minimum_capital(row, bank.minimum_capital);
                    rules.set_risk_weight(row, bank.risk_weight);
                },
            ),
            reports: TableStore::new(
                device,
                Arc::new(BankReport::schema()),
                &Extents::default(),
                admitted.banks.len(),
            ),
            terms: TableStore::filled::<LoanTerm, LoanTermMirror, _>(
                device,
                &admitted.loans,
                |terms, row, loan| {
                    let bank = admitted
                        .banks
                        .partition_point(|bank| bank.identity < loan.bank);
                    terms.set_bank(row, bank as u32);
                    terms.set_borrower(row, rows[&loan.borrower]);
                    terms.set_requested(row, loan.requested);
                    terms.set_target_cash(row, loan.target_cash);
                    terms.set_first_day(row, loan.first_day);
                    terms.set_term(row, loan.term);
                    terms.set_daily_rate(row, loan.daily_rate);
                    terms.set_surplus(row, loan.surplus);
                    terms.set_debt_service(row, loan.debt_service);
                    terms.set_service_fraction(row, loan.service_fraction);
                    terms.set_advance(row, loan.advance);
                    terms.set_collateral(row, loan.collateral);
                    terms.set_secured(row, loan.secured);
                    terms.set_consent(row, loan.consent.into());
                },
            ),
            claimants: TableStore::filled::<Claimant, ClaimantMirror, _>(
                device,
                recipients,
                |claimants, row, recipient| {
                    claimants.set_household(row, rows[&recipient.household]);
                    claimants.set_target(row, recipient.target_cash);
                    claimants.set_consent(row, recipient.consent.into());
                },
            ),
            supported: match admitted.support {
                Some(_) => Support::Offered,
                None => Support::Absent,
            },
        })
    }

    pub fn tables(&self, state: &CubeTensor) -> Vec<TableStore> {
        let held = |shape: &TableShape, first: u32, rows: usize| {
            TableStore::within(
                shape,
                state.clone(),
                Storage { owner: Actor::NAME },
                first as usize * TICK_WORDS,
                rows,
            )
        };
        vec![
            held(
                &self.balances.bank,
                self.layout.banks,
                self.layout.bank_count(),
            ),
            held(
                &self.balances.loan,
                self.layout.loans,
                self.layout.loan_count(),
            ),
            held(
                &self.balances.treasury,
                self.layout.treasury,
                self.supported.rows(),
            ),
            self.rules.clone(),
            self.reports.clone(),
            self.terms.clone(),
            self.claimants.clone(),
        ]
    }

    pub fn observe(&self, host: EconomyHost<'_>) -> Result<FinanceObservation> {
        let tables = self.tables(host.economy().state);
        let host = host.adopting(tables);
        host.run(audit_banks);
        let totals = host.core().sum_columns(&[
            bank_report::reserve::ID,
            bank_report::principal::ID,
            bank_report::interest::ID,
            bank_report::active::ID,
            bank_report::overdue::ID,
            treasury::balance::ID,
        ])?;
        host.core().check()?;
        Ok(FinanceObservation {
            bank_reserves: totals.total::<bank_report::reserve>()?,
            support_treasury: totals.total::<treasury::balance>()?,
            principal: totals.total::<bank_report::principal>()?,
            interest_due: totals.total::<bank_report::interest>()?,
            active_loans: totals.total::<bank_report::active>()?,
            overdue_loans: totals.total::<bank_report::overdue>()?,
        })
    }

    pub fn decisions(&self, device: &Device) -> Result<Vec<Decision>> {
        column::<loan_term::decision>(device, &self.terms)?
            .into_iter()
            .filter_map(|word| {
                LoanDecision::try_from(word)
                    .map(LoanDecision::event)
                    .transpose()
            })
            .collect()
    }

    pub fn grants(&self, device: &Device) -> Result<usize> {
        Ok(column::<claimant::granted>(device, &self.claimants)?
            .chunks_exact(TICK_WORDS)
            .filter(|amount| amount.iter().any(|&word| word > 0))
            .count())
    }
}

fn column<C: ColumnMarker>(device: &Device, table: &TableStore) -> Result<Vec<u32>> {
    let span = table.layout.span(C::ID);
    match table.rows {
        0 => Ok(Vec::new()),
        rows => device.read_range(
            &table.buffer,
            span.start as usize * table.stride,
            rows * span.words as usize,
        ),
    }
}

impl Subsystem for FinanceRuntime {
    fn tables(&self, world: &World) -> Vec<TableStore> {
        FinanceRuntime::tables(self, &world.economy.state)
    }
}

type FinanceTurn<'a> = Turn<'a, Option<FinanceRuntime>>;

fn reporting<C: Hosts<Option<FinanceRuntime>>>(
    column: ColumnId,
    decisions: fn(&FinanceRuntime, &Device) -> Result<Vec<Decision>>,
) -> HostStage<C> {
    HostStage::new(
        StageAccess::reading([column]).touching([evidence()]),
        move |context: &mut C| {
            let turn: FinanceTurn<'_> = context.turn();
            turn.runtime.iter().try_for_each(|finance| {
                let made = decisions(finance, &turn.world.device)?;
                turn.evidence.events += made.len();
                if let Trace::Record = turn.trace {
                    turn.evidence.decisions.extend(made);
                }
                Ok(())
            })
        },
    )
}

fn granted(finance: &FinanceRuntime, device: &Device) -> Result<Vec<Decision>> {
    Ok(vec![Decision::Accepted; finance.grants(device)?])
}

impl FinanceRuntime {
    pub fn schedule<C: Hosts<Option<Self>>>(schedule: &mut Schedule<C>, config: &FinanceConfig) {
        schedule
            .stage("collect_loans", collect_loans)
            .within(Phase::Opening, Slot::Open)
            .stage(
                "report_collections",
                reporting(loan_term::decision::ID, Self::decisions),
            )
            .within(Phase::Opening, Slot::Open)
            .stage("issue_loans", issue_loans)
            .within(Phase::Proposal, Slot::Open)
            .stage(
                "report_lending",
                reporting(loan_term::decision::ID, Self::decisions),
            )
            .within(Phase::Proposal, Slot::Open);
        config.support.iter().for_each(|_| {
            schedule
                .stage("support_households", support_households())
                .within(Phase::ProvisionPurchase, Slot::Open)
                .stage("report_support", reporting(claimant::granted::ID, granted))
                .within(Phase::ProvisionPurchase, Slot::Open);
        });
    }
}
