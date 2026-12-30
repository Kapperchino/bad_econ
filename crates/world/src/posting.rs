use crate::tables::{ActorRow, Employee, Employer, PublicFund, actor};
use bad_econ_compute::storage::{layout::LOW_WORD, words::Ticks};
use bad_econ_core::{balanced, table::Writes};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct Payment {
    amount: Ticks,
}

#[cube]
impl Payment {
    pub fn of(amount: Ticks) -> Payment {
        Payment { amount }
    }
}

#[derive(CubeType)]
pub struct RailPayment {
    pub amount: Ticks,
}

#[balanced]
impl RailPayment {
    pub fn pay(&self, customer: &mut ActorRow) {
        customer.sub_cash(self.amount);
    }

    pub fn collect(&self, carrier: &mut ActorRow) {
        carrier.add_cash(self.amount);
    }
}

#[balanced]
impl Payment {
    pub fn transfer(&self, payer: &mut ActorRow, recipient: &mut ActorRow) {
        payer.sub_cash(self.amount);
        recipient.add_cash(self.amount);
    }
}

#[balanced]
pub fn research_time(worker: &mut ActorRow<Employee>, minutes: Ticks) {
    worker.sub_time(minutes);
    worker.add_research_minutes(minutes);
}

#[balanced]
pub fn cartage_time(worker: &mut ActorRow<Employee>, minutes: Ticks) {
    worker.sub_time(minutes);
    worker.add_cartage_minutes(minutes);
}

#[balanced]
pub fn freight_time(crew: &mut ActorRow, minutes: Ticks) {
    crew.sub_crew_minutes(minutes);
    crew.add_cartage_minutes(minutes);
}

#[balanced]
pub fn reserve_wages(employer: &mut ActorRow<Employer>, amount: Ticks) {
    employer.sub_cash(amount);
    employer.add_escrow(amount);
}

#[balanced]
pub fn reserve_delivery(buyer: &mut ActorRow, amount: Ticks) {
    buyer.sub_cash(amount);
    buyer.add_delivery_escrow(amount);
}

#[balanced]
pub fn release_delivery(buyer: &mut ActorRow, amount: Ticks) {
    buyer.sub_delivery_escrow(amount);
    buyer.add_cash(amount);
}

#[derive(CubeType)]
pub struct Wages {
    pub gross: Ticks,
}

#[balanced]
impl Wages {
    pub fn pay(&self, employer: &mut ActorRow<Employer>) {
        employer.sub_escrow(self.gross);
    }

    pub fn receive(&self, worker: &mut ActorRow<Employee>) {
        worker.add_cash(self.gross);
    }
}

#[balanced]
pub fn withhold(
    worker: &mut ActorRow<Employee>,
    previous: Ticks,
    reserve: Ticks,
    tax: Ticks,
    charge: Ticks,
) {
    worker.sub_payroll_reserve(previous);
    worker.add_cash(previous);
    worker.sub_cash(reserve);
    worker.add_payroll_reserve(reserve);
    worker.sub_cash(tax);
    worker.add_tax_treasury(tax);
    worker.sub_cash(charge);
    worker.add_charge_treasury(charge);
}

#[derive(CubeType)]
pub struct UnionAccount {
    pub dues: Ticks,
    pub paid: Ticks,
}

#[balanced]
impl UnionAccount {
    pub fn fund(&self, firm: &mut ActorRow) {
        firm.add_strike_fund(self.dues);
        firm.sub_strike_fund(self.paid);
    }

    pub fn member(&self, worker: &mut ActorRow) {
        worker.add_cash(self.paid);
        worker.sub_cash(self.dues);
    }
}

#[balanced]
fn forfeit(firm: &mut ActorRow, remaining: Ticks) {
    firm.sub_strike_fund(remaining);
    firm.add_cash(remaining);
}

#[cube]
pub fn settle_strike_fund(firm: &mut ActorRow, dues: Ticks, paid: Ticks) {
    let account = UnionAccount { dues, paid };
    account.fund(firm);
    if firm.union_members().extract(LOW_WORD) == 0 {
        let remaining = firm.strike_fund();
        forfeit(firm, remaining);
    }
}

#[balanced]
pub fn tax<A>(row: &mut ActorRow<A>, amount: Ticks)
where
    A: Writes<actor::cash> + Writes<actor::public_funds> + Writes<actor::public_revenue> + 'static,
{
    row.sub_cash(amount);
    row.add_public_funds(amount);
    row.add_public_revenue(amount);
}

#[derive(CubeType)]
pub struct Spending {
    pub total: Ticks,
    pub wages: Ticks,
}

#[balanced]
impl Spending {
    pub fn draw(&self, row: &mut ActorRow<PublicFund>) {
        row.sub_public_funds(self.total);
    }

    pub fn disburse(&self, row: &mut ActorRow<Employee>) {
        row.add_cash(self.total);
        row.add_public_wages(self.wages);
        row.add_poor_relief(minus(self.total, self.wages));
    }
}

#[balanced]
pub fn rent(tenant: &mut ActorRow, amount: Ticks) {
    tenant.sub_cash(amount);
    tenant.add_rent_pending(amount);
    tenant.add_rent_treasury(amount);
}

#[balanced]
pub fn export_receipt(merchant: &mut ActorRow, amount: Ticks) {
    merchant.sub_foreign_credit(amount);
    merchant.add_cash(amount);
    merchant.add_business_revenue(amount);
}

#[derive(CubeType)]
pub struct Commission {
    pub fee: Ticks,
}

#[balanced]
impl Commission {
    pub fn charge(&self, client: &mut ActorRow) {
        client.sub_cash(self.fee);
    }

    pub fn earn(&self, broker: &mut ActorRow) {
        broker.add_cash(self.fee);
        broker.add_business_revenue(self.fee);
    }
}

#[derive(CubeType)]
pub struct Damages {
    pub award: Ticks,
}

#[balanced]
impl Damages {
    pub fn charge(&self, employer: &mut ActorRow) {
        employer.sub_cash(self.award);
    }

    pub fn receive(&self, household: &mut ActorRow) {
        household.add_cash(self.award);
    }
}
