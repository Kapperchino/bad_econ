use super::{
    codes::{Code, KernelActorKind},
    layout::{ActorLayout, LOW_WORD},
    words::*,
};
use crate::domain::{Field, GoodAccount, codes::StateCode};
use crate::simulation::economy::configuration::EconomyConfig;
use cubecl::prelude::*;

#[derive(CubeType)]
pub(in crate::simulation) struct BalanceBuffer<'a> {
    words: &'a mut [u32],
}

#[cube]
impl<'a> BalanceBuffer<'a> {
    pub fn new(words: &'a mut [u32]) -> Self {
        BalanceBuffer::<'a> { words }
    }

    pub fn value(&self, coordinate: u32) -> Ticks {
        read_ticks(&*self.words, coordinate)
    }

    pub fn set(&mut self, coordinate: u32, value: Ticks) {
        store(&mut self.words, coordinate, value);
    }
}

#[derive(CubeType)]
pub(in crate::simulation) struct ActorBalances<'a> {
    balances: BalanceBuffer<'a>,
    stride: u32,
}

#[cube]
impl<'a> ActorBalances<'a> {
    pub fn new(words: &'a mut [u32], stride: u32) -> Self {
        ActorBalances::<'a> {
            balances: BalanceBuffer::new(words),
            stride,
        }
    }

    pub fn set_at(&mut self, field: u32, actor: u32, value: Ticks) {
        self.balances.set(field * self.stride + actor, value);
    }

    pub fn set_good(
        &mut self,
        #[comptime] account: GoodAccount,
        good: u32,
        actor: u32,
        value: Ticks,
    ) {
        self.set_at(good_column(account, good), actor, value);
    }

    pub fn set(&mut self, #[comptime] field: Field, actor: u32, value: Ticks) {
        self.set_at(comptime!(field as u32), actor, value);
    }

    pub fn set_number(&mut self, #[comptime] field: Field, actor: u32, value: u32) {
        self.set(field, actor, ticks(value, 0));
    }

    pub fn increase(
        &mut self,
        control: &[Atomic<u32>],
        #[comptime] field: Field,
        actor: u32,
        amount: Ticks,
    ) {
        let total = plus(self.value(field, actor), amount).record(control);
        self.set(field, actor, total);
    }
}

#[derive(CubeType)]
pub(in crate::simulation) struct EconomyView<'a> {
    pub ledger: Ledger<'a>,
    pub actors: ActorTable<'a>,
}

#[cube]
impl<'a> EconomyView<'a> {
    pub fn new(words: &'a mut [u32], actors: &'a [u32], config: &'a EconomyConfig) -> Self {
        EconomyView::<'a> {
            ledger: Ledger::new(words, config),
            actors: ActorTable::new(actors),
        }
    }
}

#[derive(CubeType)]
pub(in crate::simulation) struct Ledger<'a> {
    pub words: &'a mut [u32],
    pub config: &'a EconomyConfig,
}

#[cfg(test)]
#[cube]
impl<'a> Ledger<'a> {
    pub fn delivery_slot(&self, good_index: u32, slot: u32) -> u32 {
        self.config.delivery_column(good_index, slot)
    }
}

#[cube]
impl<'a> Ledger<'a> {
    pub fn new(words: &'a mut [u32], config: &'a EconomyConfig) -> Self {
        Ledger::<'a> { words, config }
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
        self.set_at(good_column(account, good), actor, amount);
    }

    pub fn increase_good(
        &mut self,
        control: &[Atomic<u32>],
        #[comptime] account: GoodAccount,
        good: u32,
        actor: u32,
        amount: Ticks,
    ) {
        self.increase_at(control, good_column(account, good), actor, amount);
    }

    pub fn set_code<E: StateCode>(&mut self, actor: u32, code: Code<E>) {
        self.set_number(comptime!(E::FIELD), actor, code.bits());
    }

    pub fn set_at(&mut self, field: u32, actor: u32, amount: Ticks) {
        store(&mut self.words, self.config.coordinate(field, actor), amount);
    }

    pub fn set(&mut self, #[comptime] field: Field, actor: u32, amount: Ticks) {
        self.set_at(comptime!(field as u32), actor, amount);
    }

    pub fn set_number_at(&mut self, field: u32, actor: u32, amount: u32) {
        self.set_at(field, actor, ticks(amount, 0));
    }

    pub fn set_number(&mut self, #[comptime] field: Field, actor: u32, amount: u32) {
        self.set_number_at(comptime!(field as u32), actor, amount);
    }

    pub fn increase_at(&mut self, control: &[Atomic<u32>], field: u32, actor: u32, amount: Ticks) {
        let total = plus(self.value_at(field, actor), amount).record(control);
        self.set_at(field, actor, total);
    }

    pub fn increase(
        &mut self,
        control: &[Atomic<u32>],
        #[comptime] field: Field,
        actor: u32,
        amount: Ticks,
    ) {
        self.increase_at(control, comptime!(field as u32), actor, amount);
    }
}

#[derive(CubeType)]
pub(in crate::simulation) struct LedgerColumn<'a> {
    words: &'a [u32],
    start: u32,
}

#[cube]
impl<'a> LedgerColumn<'a> {
    pub fn new(words: &'a [u32], config: &EconomyConfig, #[comptime] field: Field) -> Self {
        LedgerColumn::<'a> {
            words,
            start: config.coordinate(comptime!(field as u32), 0),
        }
    }

    pub fn number(&self, actor: u32) -> u32 {
        read_ticks(self.words, self.start + actor).extract(LOW_WORD)
    }
}

#[cube]
pub(in crate::simulation) fn good_column(#[comptime] account: GoodAccount, good: u32) -> u32 {
    match comptime!(account) {
        GoodAccount::Inventory => good,
        _ => comptime!(account.first_column() as u32) + good - 1,
    }
}

#[cube]
pub(in crate::simulation) trait ReadLedger: CubeType {
    fn value_at(&self, field: u32, actor: u32) -> Ticks;
    fn number_at(&self, field: u32, actor: u32) -> u32;
    fn value(&self, #[comptime] field: Field, actor: u32) -> Ticks;
    fn number(&self, #[comptime] field: Field, actor: u32) -> u32;
    fn good_value(&self, #[comptime] account: GoodAccount, good: u32, actor: u32) -> Ticks;
    fn code<E: StateCode>(&self, actor: u32) -> Code<E>;
}

macro_rules! read_ledger {
    ($ledger:ident, $read:item) => {
        #[cube]
        impl<'a> ReadLedger for $ledger<'a> {
            $read
            fn number_at(&self, field: u32, actor: u32) -> u32 {
                self.value_at(field, actor).extract(LOW_WORD)
            }

            fn value(&self, #[comptime] field: Field, actor: u32) -> Ticks {
                self.value_at(comptime!(field as u32), actor)
            }

            fn number(&self, #[comptime] field: Field, actor: u32) -> u32 {
                self.number_at(comptime!(field as u32), actor)
            }

            fn good_value(&self, #[comptime] account: GoodAccount, good: u32, actor: u32) -> Ticks {
                self.value_at(good_column(account, good), actor)
            }

            fn code<E: StateCode>(&self, actor: u32) -> Code<E> {
                Code::<E>::load(self.number(comptime!(E::FIELD), actor))
            }
        }
    };
}

read_ledger!(
    ActorBalances,
    fn value_at(&self, field: u32, actor: u32) -> Ticks {
        self.balances.value(field * self.stride + actor)
    }
);

read_ledger!(
    Ledger,
    fn value_at(&self, field: u32, actor: u32) -> Ticks {
        read_ticks(&*self.words, self.config.coordinate(field, actor))
    }
);

#[derive(CubeType)]
pub(in crate::simulation) struct TickLedger<'a> {
    balances: &'a [Ticks],
    pub config: &'a EconomyConfig,
}

#[cube]
impl<'a> TickLedger<'a> {
    pub fn new(balances: &'a [Ticks], config: &'a EconomyConfig) -> Self {
        TickLedger::<'a> { balances, config }
    }
}

read_ledger!(
    TickLedger,
    fn value_at(&self, field: u32, actor: u32) -> Ticks {
        self.balances[self.config.coordinate(field, actor) as usize]
    }
);

#[derive(CubeType)]
pub(in crate::simulation) struct ActorTable<'a> {
    words: &'a [u32],
    stride: usize,
}

#[cube]
impl<'a> ActorTable<'a> {
    pub fn new(words: &'a [u32]) -> Self {
        Self::with_stride(words, words.len() / ActorLayout::WORDS)
    }

    pub fn with_stride(words: &'a [u32], stride: usize) -> Self {
        ActorTable::<'a> { words, stride }
    }

    fn column(&self, #[comptime] field: usize, actor: u32) -> u32 {
        self.words[field * self.stride + actor as usize]
    }

    pub fn kind(&self, actor: u32) -> KernelActorKind {
        KernelActorKind::load(self.column(comptime!(ActorLayout::KIND), actor))
    }

    pub fn x(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::X), actor)
    }

    pub fn y(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::Y), actor)
    }

    pub fn owner(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::OWNER), actor)
    }

    pub fn capacity(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::CAPACITY), actor)
    }

    pub fn geographic_capacity(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::GEOGRAPHIC_CAPACITY), actor)
    }

    pub fn expansion_draw(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::EXPANSION_DRAW), actor)
    }

    pub fn entrepreneurial_interest(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::ENTREPRENEURIAL_INTEREST), actor)
    }

    pub fn distance(&self, a: u32, b: u32) -> u32 {
        let ax = self.x(a);
        let ay = self.y(a);
        let bx = self.x(b);
        let by = self.y(b);
        max(ax, bx) - min(ax, bx) + max(ay, by) - min(ay, by)
    }
}
