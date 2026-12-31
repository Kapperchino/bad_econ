use crate::tables::{ActorRow, Employee, Employer, PublicFund, actor};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{layout::LOW_WORD, words::Ticks};
use bad_econ_core::{balanced, table::Writes};

#[value]
pub struct Payment {
    amount: Ticks,
}

#[calculation]
impl Payment {
    pub fn of(amount: Ticks) -> Payment {
        Payment { amount }
    }
}

#[value]
pub struct RailPayment {
    pub amount: Ticks,
}

#[balanced]
impl RailPayment {
    pub fn pay(&self, customer: &mut ActorRow) {
        customer.cash -= self.amount;
    }

    pub fn collect(&self, carrier: &mut ActorRow) {
        carrier.cash += self.amount;
    }
}

#[balanced]
impl Payment {
    pub fn transfer(&self, payer: &mut ActorRow, recipient: &mut ActorRow) {
        payer.cash -= self.amount;
        recipient.cash += self.amount;
    }
}

#[balanced]
pub fn research_time(worker: &mut ActorRow<Employee>, minutes: Ticks) {
    worker.time -= minutes;
    worker.research_minutes += minutes;
}

#[balanced]
pub fn cartage_time(worker: &mut ActorRow<Employee>, minutes: Ticks) {
    worker.time -= minutes;
    worker.cartage_minutes += minutes;
}

#[balanced]
pub fn freight_time(crew: &mut ActorRow, minutes: Ticks) {
    crew.crew_minutes -= minutes;
    crew.cartage_minutes += minutes;
}

#[balanced]
pub fn reserve_wages(employer: &mut ActorRow<Employer>, amount: Ticks) {
    employer.cash -= amount;
    employer.escrow += amount;
}

#[balanced]
pub fn reserve_delivery(buyer: &mut ActorRow, amount: Ticks) {
    buyer.cash -= amount;
    buyer.delivery_escrow += amount;
}

#[balanced]
pub fn release_delivery(buyer: &mut ActorRow, amount: Ticks) {
    buyer.delivery_escrow -= amount;
    buyer.cash += amount;
}

#[value]
pub struct Wages {
    pub gross: Ticks,
}

#[balanced]
impl Wages {
    pub fn pay(&self, employer: &mut ActorRow<Employer>) {
        employer.escrow -= self.gross;
    }

    pub fn receive(&self, worker: &mut ActorRow<Employee>) {
        worker.cash += self.gross;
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
    worker.payroll_reserve -= previous;
    worker.cash += previous;
    worker.cash -= reserve;
    worker.payroll_reserve += reserve;
    worker.cash -= tax;
    worker.tax_treasury += tax;
    worker.cash -= charge;
    worker.charge_treasury += charge;
}

#[value]
pub struct UnionAccount {
    pub dues: Ticks,
    pub paid: Ticks,
}

#[balanced]
impl UnionAccount {
    pub fn fund(&self, firm: &mut ActorRow) {
        firm.strike_fund += self.dues;
        firm.strike_fund -= self.paid;
    }

    pub fn member(&self, worker: &mut ActorRow) {
        worker.cash += self.paid;
        worker.cash -= self.dues;
    }
}

#[balanced]
fn forfeit(firm: &mut ActorRow, remaining: Ticks) {
    firm.strike_fund -= remaining;
    firm.cash += remaining;
}

#[calculation]
pub fn settle_strike_fund(firm: &mut ActorRow, dues: Ticks, paid: Ticks) {
    let account = UnionAccount { dues, paid };
    account.fund(firm);
    if firm.union_members.extract(LOW_WORD) == 0 {
        let remaining = firm.strike_fund;
        forfeit(firm, remaining);
    }
}

#[balanced]
pub fn tax<A>(row: &mut ActorRow<A>, amount: Ticks)
where
    A: Writes<actor::cash> + Writes<actor::public_funds> + Writes<actor::public_revenue> + 'static,
{
    row.cash -= amount;
    row.public_funds += amount;
    row.public_revenue += amount;
}

#[value]
pub struct Spending {
    pub total: Ticks,
    pub wages: Ticks,
}

#[balanced]
impl Spending {
    pub fn draw(&self, row: &mut ActorRow<PublicFund>) {
        row.public_funds -= self.total;
    }

    pub fn disburse(&self, row: &mut ActorRow<Employee>) {
        row.cash += self.total;
        row.public_wages += self.wages;
        row.poor_relief += minus(self.total, self.wages);
    }
}

#[balanced]
pub fn rent(tenant: &mut ActorRow, amount: Ticks) {
    tenant.cash -= amount;
    tenant.rent_pending += amount;
    tenant.rent_treasury += amount;
}

#[balanced]
pub fn export_receipt(merchant: &mut ActorRow, amount: Ticks) {
    merchant.foreign_credit -= amount;
    merchant.cash += amount;
    merchant.business_revenue += amount;
}

#[value]
pub struct Commission {
    pub fee: Ticks,
}

#[balanced]
impl Commission {
    pub fn charge(&self, client: &mut ActorRow) {
        client.cash -= self.fee;
    }

    pub fn earn(&self, broker: &mut ActorRow) {
        broker.cash += self.fee;
        broker.business_revenue += self.fee;
    }
}

#[value]
pub struct Damages {
    pub award: Ticks,
}

#[balanced]
impl Damages {
    pub fn charge(&self, employer: &mut ActorRow) {
        employer.cash -= self.award;
    }

    pub fn receive(&self, household: &mut ActorRow) {
        household.cash += self.award;
    }
}
