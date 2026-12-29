use crate::tables::{ActorRow, actor};
use bad_econ_compute::storage::{
    layout::LOW_WORD,
    words::{Ticks, minus},
};
use bad_econ_core::table::Writes;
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

    pub fn debit(&self, payer: &mut ActorRow) {
        payer.sub_cash(self.amount);
    }

    pub fn credit(&self, recipient: &mut ActorRow) {
        recipient.add_cash(self.amount);
    }

    pub fn transfer(&self, payer: &mut ActorRow, recipient: &mut ActorRow) {
        self.debit(payer);
        self.credit(recipient);
    }

    pub fn reserve_wages(&self, employer: &mut ActorRow) {
        self.debit(employer);
        employer.add_escrow(self.amount);
    }

    pub fn pay_wages(&self, employer: &mut ActorRow) {
        employer.sub_escrow(self.amount);
    }

    pub fn after_withholding(
        &self,
        worker: &mut ActorRow,
        reserve: Ticks,
        tax: Ticks,
        charge: Ticks,
    ) {
        self.credit(worker);
        worker.set_payroll_reserve(reserve);
        worker.add_tax_treasury(tax);
        worker.add_charge_treasury(charge);
    }

    pub fn reserve_delivery(&self, buyer: &mut ActorRow) {
        self.debit(buyer);
        buyer.add_delivery_escrow(self.amount);
    }

    pub fn release_delivery(&self, buyer: &mut ActorRow) {
        buyer.sub_delivery_escrow(self.amount);
    }

    pub fn collect_rent(&self, landlord: &mut ActorRow) {
        self.credit(landlord);
        landlord.add_rental_income(self.amount);
    }

    pub fn earn(&self, firm: &mut ActorRow) {
        self.credit(firm);
        firm.add_business_revenue(self.amount);
    }
}

#[cube]
pub fn settle_strike_fund(firm: &mut ActorRow, dues: Ticks, paid: Ticks) {
    firm.add_strike_fund(dues);
    firm.sub_strike_fund(paid);
    if firm.union_members().extract(LOW_WORD) == 0 {
        let seized = firm.take_strike_fund();
        firm.add_cash(seized);
    }
}

#[cube]
fn revenue<A>(row: &mut ActorRow<A>, amount: Ticks)
where
    A: Writes<actor::public_funds> + Writes<actor::public_revenue> + 'static,
{
    row.add_public_funds(amount);
    row.add_public_revenue(amount);
}

#[cube]
pub fn tax<A>(row: &mut ActorRow<A>, amount: Ticks)
where
    A: Writes<actor::cash> + Writes<actor::public_funds> + Writes<actor::public_revenue> + 'static,
{
    row.sub_cash(amount);
    revenue(row, amount);
}

#[cube]
pub fn withdraw_public_funds(row: &mut ActorRow, amount: Ticks) {
    row.sub_public_funds(amount);
}

#[cube]
pub fn benefit(row: &mut ActorRow, amount: Ticks) {
    row.add_cash(amount);
    row.add_poor_relief(amount);
}

#[cube]
pub fn public_wage(row: &mut ActorRow, salary: Ticks, withheld: Ticks) {
    row.set_public_pay(salary);
    row.add_public_wages(salary);
    row.add_cash(minus(salary, withheld));
    revenue(row, withheld);
}

#[cube]
pub fn rent(tenant: &mut ActorRow, amount: Ticks) {
    tenant.sub_cash(amount);
    tenant.add_rent_pending(amount);
    tenant.add_rent_treasury(amount);
}

#[cube]
pub fn assign_rent(tenant: &mut ActorRow, amount: Ticks) {
    tenant.sub_rent_pending(amount);
}

#[cube]
pub fn take_rent(tenant: &mut ActorRow) -> Ticks {
    tenant.take_rent_pending()
}

#[cube]
pub fn export_receipt(merchant: &mut ActorRow, amount: Ticks) {
    merchant.sub_foreign_credit(amount);
    Payment::of(amount).earn(merchant);
}
