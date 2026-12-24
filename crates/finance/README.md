# bad_econ_finance

Banks, loans with interest, and a support fund that tops up poor households. It runs only when a scenario has a `finance` section, such as [`scenarios/institutions.json`](../../scenarios/institutions.json). Generated scenarios have none. Taxes and poor relief are not here, but in [agents](../agents/README.md).

Start with `schedule` in `src/lib.rs`. The section itself is `FinanceConfig` in `crates/domain/src/finance.rs`.

## Modules

| File | What it holds |
| --- | --- |
| `src/lib.rs` | Building the tables from a scenario, the schedule and the daily observation. |
| `src/bank.rs` | Lending, collecting and auditing. |
| `src/credit.rs` | How much a borrower can get. |
| `src/support.rs` | The support fund. |
| `src/tables.rs` | `Bank`, `Loan`, `Treasury` and their rules. |

## The day

| When | What happens |
| --- | --- |
| Opening | `collect_loans` adds interest and collects loans that are due. |
| Proposal | `issue_loans` decides on loans whose first day has come. |
| Provision | `support_households` pays out support, if the scenario has a fund. |

## Loans

Every loan is written in the scenario: bank, borrower, term, rate, collateral and so on. A borrower can have one. Rates and shares are in thousandths, and the rate is per day.

- A loan is considered every day from its first day until it is granted. It needs the borrower's consent and a borrower with less cash than `target_cash`.
- The amount is the least of what the borrower still lacks, what its surplus can repay with interest over the term, what the collateral covers, what the bank's capital allows and what the bank holds in reserve.
- Interest is simple. Fractions carry over to the next day, so none are lost to rounding.
- The borrower repays everything at once, on the due date or on the first later day it has the cash. Until then the loan is `Overdue` and keeps earning interest. Nothing is seized.
- A repaid loan is not lent again.

## Support fund

Each recipient who consents asks for what its cash lacks to `target_cash`. If the fund holds less than everyone asks for, each gets the same share of its claim. The fund starts with a fixed `treasury` and is never refilled.

## What must hold

`audit_banks` raises a fault when any of these fails:

- A bank's reserve plus the principal it has lent equals its equity.
- Its risk assets equal the sum of its loans' principal times its risk weight, rounded up for each loan.
- Each loan's amounts and dates fit its status: `Dormant`, `Active`, `Overdue` or `Repaid`.

Bank reserves and the support fund count as cash in the economy's audit. People do not change groups in scenarios with a `finance` section, because loans and support name single accounts.
