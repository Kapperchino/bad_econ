mod bank;
mod credit;
mod support;
mod tables;

pub use bank::{audit_banks, collect_loans, issue_loans};
pub use support::{debit_treasury, pay_support, request_support, support_households};
pub use tables::{Bank, BankReport, BankRule, Claimant, Loan, LoanDecision, LoanTerm, Treasury};

use anyhow::{Context, Result};
use bad_econ_compute::Device;
use bad_econ_core::{
    schedule::{HostStage, Schedule},
    table::{ColumnMarker, Extents, Table},
    world::{Plot, TableStore, Version, World as CoreWorld},
};
use bad_econ_domain::{Identity, Phase, finance::*, ledger::Decision};
use bad_econ_world::subsystem::{Hosted, Placed, Slot};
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

pub struct Contracts {
    rules: TableStore,
    reports: TableStore,
    terms: TableStore,
    claimants: TableStore,
}

pub fn balances(config: &FinanceConfig) -> Vec<Plot> {
    let extents = Extents::default();
    let treasuries = config.support.iter().count();
    vec![
        Plot::of::<Bank>(&extents, config.banks.len()).holding(config.banks.len()),
        Plot::of::<Loan>(&extents, config.loans.len()).holding(config.loans.len()),
        Plot::of::<Treasury>(&extents, treasuries).holding(treasuries),
    ]
}

impl Contracts {
    pub fn new(device: &Device, config: &FinanceConfig, actors: &[FinancialActor]) -> Result<Self> {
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
        let recipients = admitted
            .support
            .as_ref()
            .map_or(&[][..], |support| &support.recipients);
        Ok(Self {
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
        })
    }

    pub fn tables(self) -> [TableStore; 4] {
        [self.rules, self.reports, self.terms, self.claimants]
    }
}

pub fn observe(world: &CoreWorld) -> Result<FinanceObservation> {
    world.play().run(audit_banks);
    let totals = world.sum_columns(&[
        bank_report::reserve::ID,
        bank_report::principal::ID,
        bank_report::interest::ID,
        bank_report::active::ID,
        bank_report::overdue::ID,
        treasury::balance::ID,
    ])?;
    world.check()?;
    Ok(FinanceObservation {
        bank_reserves: totals.total::<bank_report::reserve>()?,
        support_treasury: totals.total::<treasury::balance>()?,
        principal: totals.total::<bank_report::principal>()?,
        interest_due: totals.total::<bank_report::interest>()?,
        active_loans: totals.total::<bank_report::active>()?,
        overdue_loans: totals.total::<bank_report::overdue>()?,
    })
}

pub fn decisions(world: &CoreWorld) -> Result<Vec<Decision>> {
    let terms = world
        .read_columns(Version::Live, &[loan_term::decision::ID])?
        .table::<LoanTerm>();
    (0..terms.cells.rows)
        .filter_map(|row| {
            LoanDecision::try_from(terms.decision(row))
                .map(LoanDecision::event)
                .transpose()
        })
        .collect()
}

pub fn grants(world: &CoreWorld) -> Result<Vec<Decision>> {
    let claimants = world
        .read_columns(Version::Live, &[claimant::granted::ID])?
        .table::<Claimant>();
    let granted = (0..claimants.cells.rows).filter(|&row| claimants.granted(row) > 0);
    Ok(granted.map(|_| Decision::Accepted).collect())
}

fn reporting<C: Hosted>(made: fn(&CoreWorld) -> Result<Vec<Decision>>) -> HostStage<C> {
    HostStage::open(move |context: &mut C| {
        let made = made(context.economy())?;
        context.note(made);
        Ok(())
    })
}

pub fn schedule<C: Hosted>(schedule: &mut Schedule<C>, config: &FinanceConfig) {
    schedule
        .stage("collect_loans", collect_loans)
        .within(Phase::Opening, Slot::Open)
        .stage("report_collections", reporting(decisions))
        .within(Phase::Opening, Slot::Open)
        .stage("issue_loans", issue_loans)
        .within(Phase::Proposal, Slot::Open)
        .stage("report_lending", reporting(decisions))
        .within(Phase::Proposal, Slot::Open);
    config.support.iter().for_each(|_| {
        schedule
            .stage("support_households", support_households())
            .within(Phase::ProvisionPurchase, Slot::Open)
            .stage("report_support", reporting(grants))
            .within(Phase::ProvisionPurchase, Slot::Open);
    });
}
