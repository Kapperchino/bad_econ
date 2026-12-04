use super::{
    state::{Ledger, LedgerExpand, ReadLedger, ReadLedgerExpand, good_column},
    words::*,
};
use crate::domain::{Field, Good, GoodAccount};
use cubecl::prelude::*;

#[cube]
pub(in crate::simulation) fn indexed_good_column(
    #[comptime] account: GoodAccount,
    index: u32,
) -> u32 {
    comptime!(account.first_column() as u32) + index
}

#[cube]
pub(in crate::simulation) fn fixed_good_column(
    #[comptime] account: GoodAccount,
    #[comptime] good: Good,
) -> u32 {
    comptime!(account.column(good).index() as u32)
}

#[cube]
impl<'a> Ledger<'a> {
    pub fn use_input(
        &mut self,
        control: &[Atomic<u32>],
        good: u32,
        actor: u32,
        stock: Ticks,
        amount: Ticks,
    ) {
        self.set_good(GoodAccount::Inventory, good, actor, minus(stock, amount));
        self.increase_good(control, GoodAccount::Used, good, actor, amount);
        self.increase(control, Field::Used, actor, amount);
    }

    pub fn return_input(&mut self, control: &[Atomic<u32>], good: u32, actor: u32, amount: Ticks) {
        self.increase_good(control, GoodAccount::Inventory, good, actor, amount);
        let used = good_column(GoodAccount::Used, good);
        self.set_at(used, actor, minus(self.value_at(used, actor), amount));
        self.set(
            Field::Used,
            actor,
            minus(self.value(Field::Used, actor), amount),
        );
    }

    pub fn consume_final(
        &mut self,
        control: &[Atomic<u32>],
        good: u32,
        actor: u32,
        stock: Ticks,
        amount: Ticks,
    ) {
        self.set_good(GoodAccount::Inventory, good, actor, minus(stock, amount));
        self.increase_good(control, GoodAccount::Consumption, good, actor, amount);
    }

    pub fn produce_at_home(
        &mut self,
        control: &[Atomic<u32>],
        good: u32,
        actor: u32,
        amount: Ticks,
    ) {
        self.increase_good(control, GoodAccount::Inventory, good, actor, amount);
        self.increase_good(control, GoodAccount::HouseholdOutput, good, actor, amount);
    }
}
