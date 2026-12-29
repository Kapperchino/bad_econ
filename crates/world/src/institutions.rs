use crate::tables::{ActorRow, EachGood};
use bad_econ_core::{Ticks, balanced, table, table::At};
use cubecl::prelude::*;

#[table]
pub struct Bank {
    #[ledger]
    reserve: Ticks,
    equity: Ticks,
    risk_assets: Ticks,
}

#[balanced]
pub fn lend(bank: &mut BankRow, borrower: &mut ActorRow, amount: Ticks) {
    bank.sub_reserve(amount);
    borrower.add_cash(amount);
}

#[balanced]
pub fn repay(bank: &mut BankRow, borrower: &mut ActorRow, amount: Ticks) {
    borrower.sub_cash(amount);
    bank.add_reserve(amount);
}

#[table]
pub struct Treasury {
    #[ledger]
    balance: Ticks,
}

#[derive(CubeType)]
pub struct Support {
    pub amount: Ticks,
}

#[balanced]
impl Support {
    pub fn fund(&self, treasury: &mut TreasuryRow) {
        treasury.sub_balance(self.amount);
    }

    pub fn grant(&self, household: &mut ActorRow) {
        household.add_cash(self.amount);
    }
}

#[table]
pub struct Lab {
    discovered: u32,
    mastered: u32,
    permitted: u32,
    adopted: u32,
    #[ledger]
    consumed: Indexed<EachGood, Ticks>,
}

#[balanced]
pub fn experiment(owner: &mut ActorRow, lab: &mut LabRow, good: At<EachGood>, amount: Ticks) {
    owner.sub_inventory(good, amount);
    lab.add_consumed(good, amount);
}

#[table]
pub struct Machine {
    remaining: Ticks,
    condition: u32,
    produced_before: Ticks,
    #[ledger]
    consumed: Ticks,
    maintenance_restoration: u32,
}

#[balanced(material)]
pub fn maintain(
    owner: &mut ActorRow,
    machine: &mut MachineRow,
    material: At<EachGood>,
    amount: Ticks,
) {
    owner.sub_inventory(material, amount);
    machine.add_consumed(amount);
}
