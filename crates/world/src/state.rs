use crate::configuration::EconomyConfig;
use crate::field::LedgerField;
use crate::host::Books;
use crate::tables::Profiles;
use bad_econ_compute::storage::{codes::Code, layout::LOW_WORD, tiles::Words, words::*};
use bad_econ_core::table::Reading;
use bad_econ_domain::{Field, GoodAccount, codes::StateCode};
use cubecl::prelude::*;

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct EconomyView<'a> {
    pub ledger: Ledger<'a>,
    pub profiles: &'a Profiles<Reading>,
}

#[cube]
impl<'a> EconomyView<'a> {
    pub fn of(books: &'a Books) -> Self {
        EconomyView::<'a> {
            ledger: Ledger::new(&books.words, &books.config),
            profiles: &books.profiles,
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Ledger<'a> {
    pub words: Words,
    pub config: &'a EconomyConfig,
}

#[cube]
impl<'a> Ledger<'a> {
    pub fn new(words: &Words, config: &'a EconomyConfig) -> Self {
        Ledger::<'a> {
            words: words.clone(),
            config,
        }
    }

    pub fn value(&self, #[comptime] field: Field, actor: u32) -> Ticks {
        self.value_at(LedgerField::of(self.config, field), actor)
    }

    pub fn number(&self, #[comptime] field: Field, actor: u32) -> u32 {
        self.value(field, actor).extract(LOW_WORD)
    }

    pub fn good_value(&self, #[comptime] account: GoodAccount, good: u32, actor: u32) -> Ticks {
        self.value_at(LedgerField::good(self.config, account, good), actor)
    }

    pub fn code<E: StateCode>(&self, actor: u32) -> Code<E> {
        Code::<E>::load(self.number(comptime!(E::FIELD), actor))
    }

    pub fn stock_with_transit(&self, good: u32, actor: u32) -> CheckedTicks {
        plus(
            self.good_value(GoodAccount::Inventory, good, actor),
            self.good_value(GoodAccount::Transit, good, actor),
        )
    }

    pub fn set_good(
        &mut self,
        #[comptime] account: GoodAccount,
        good: u32,
        actor: u32,
        amount: Ticks,
    ) {
        self.set_at(LedgerField::good(self.config, account, good), actor, amount);
    }

    pub fn increase_good(
        &mut self,
        control: &mut [u32],
        #[comptime] account: GoodAccount,
        good: u32,
        actor: u32,
        amount: Ticks,
    ) {
        self.increase_at(
            control,
            LedgerField::good(self.config, account, good),
            actor,
            amount,
        );
    }

    pub fn value_at(&self, field: LedgerField, actor: u32) -> Ticks {
        field.load(&self.words, actor)
    }

    pub fn number_at(&self, field: LedgerField, actor: u32) -> u32 {
        self.value_at(field, actor).extract(LOW_WORD)
    }

    pub fn set_code<E: StateCode>(&mut self, actor: u32, code: Code<E>) {
        self.set_number(comptime!(E::FIELD), actor, code.bits());
    }

    pub fn set_at(&mut self, field: LedgerField, actor: u32, amount: Ticks) {
        field.store(&mut self.words, actor, amount);
    }

    pub fn set(&mut self, #[comptime] field: Field, actor: u32, amount: Ticks) {
        self.set_at(LedgerField::of(self.config, field), actor, amount);
    }

    pub fn set_number_at(&mut self, field: LedgerField, actor: u32, amount: u32) {
        self.set_at(field, actor, ticks(amount, 0));
    }

    pub fn set_number(&mut self, #[comptime] field: Field, actor: u32, amount: u32) {
        self.set(field, actor, ticks(amount, 0));
    }

    pub fn increase_at(
        &mut self,
        control: &mut [u32],
        field: LedgerField,
        actor: u32,
        amount: Ticks,
    ) {
        let total = plus(self.value_at(field, actor), amount).record(control);
        self.set_at(field, actor, total);
    }

    pub fn increase(
        &mut self,
        control: &mut [u32],
        #[comptime] field: Field,
        actor: u32,
        amount: Ticks,
    ) {
        self.increase_at(control, LedgerField::of(self.config, field), actor, amount);
    }

    pub fn use_input(
        &mut self,
        control: &mut [u32],
        good: u32,
        actor: u32,
        stock: Ticks,
        amount: Ticks,
    ) {
        self.set_good(GoodAccount::Inventory, good, actor, minus(stock, amount));
        self.increase_good(control, GoodAccount::Used, good, actor, amount);
        self.increase(control, Field::Used, actor, amount);
    }

    pub fn return_input(&mut self, control: &mut [u32], good: u32, actor: u32, amount: Ticks) {
        self.increase_good(control, GoodAccount::Inventory, good, actor, amount);
        let used = LedgerField::good(self.config, GoodAccount::Used, good);
        self.set_at(used, actor, minus(self.value_at(used, actor), amount));
        self.set(
            Field::Used,
            actor,
            minus(self.value(Field::Used, actor), amount),
        );
    }

    pub fn consume_final(
        &mut self,
        control: &mut [u32],
        good: u32,
        actor: u32,
        stock: Ticks,
        amount: Ticks,
    ) {
        self.set_good(GoodAccount::Inventory, good, actor, minus(stock, amount));
        self.increase_good(control, GoodAccount::Consumption, good, actor, amount);
    }

    pub fn produce_at_home(&mut self, control: &mut [u32], good: u32, actor: u32, amount: Ticks) {
        self.increase_good(control, GoodAccount::Inventory, good, actor, amount);
        self.increase_good(control, GoodAccount::HouseholdOutput, good, actor, amount);
    }
}
