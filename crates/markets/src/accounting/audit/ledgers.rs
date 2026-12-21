use super::*;

#[derive(CubeType)]
pub(super) struct TransitTotal {
    amount: u64,
    overflow: bool,
}

#[cube]
impl TransitTotal {
    pub fn new() -> Self {
        TransitTotal {
            amount: 0,
            overflow: false,
        }
    }

    pub fn add(&mut self, amount: Ticks) {
        let sum = self.amount + native(amount);
        self.overflow |= sum < self.amount;
        self.amount = sum;
    }

    pub fn check(&self, held: Ticks, control: &mut [u32]) {
        let mut faults = KernelFaults::none();
        if self.overflow {
            faults.insert(KernelFaults::new(comptime!(
                FaultFlags::ARITHMETIC_OVERFLOW
            )));
        }
        if self.amount != native(held) {
            faults.insert(KernelFaults::new(comptime!(FaultFlags::TRANSIT_MISMATCH)));
        }
        faults.record(control);
    }
}

#[system(over = Actor)]
pub(super) fn audit_ledgers(actor: RowId, books: Books, mut control: Control) {
    let economy = EconomyView::of(&books);
    if comptime!(books.config.payroll == PayrollTax::Withheld) {
        check_payroll(&economy, actor.row, &mut control.words);
    }
    check_commitments(&economy.ledger, actor.row, &mut control.words);
    check_transit(&economy.ledger, actor.row, &mut control.words);
}

#[cube]
fn check_payroll(economy: &EconomyView<'_>, actor: u32, control: &mut [u32]) {
    let ledger = &economy.ledger;
    let config = ledger.config;
    let accrued = PayrollAccrual::new(
        ledger.value(Field::GrossIncome, actor),
        employment::payroll_members(economy.profiles, config, actor),
        config,
        control,
    );
    if !equal(ledger.value(Field::PayrollReserve, actor), accrued.reserve)
        || !equal(ledger.value(Field::TaxTreasury, actor), accrued.tax)
        || !equal(ledger.value(Field::ChargeTreasury, actor), accrued.charge)
    {
        KernelFaults::new(comptime!(FaultFlags::PAYROLL_MISMATCH)).record(control);
    }
}

#[cube]
fn check_commitments(ledger: &Ledger<'_>, actor: u32, control: &mut [u32]) {
    if !equal(ledger.value(Field::Escrow, actor), zero())
        || !equal(ledger.value(Field::Pipeline, actor), zero())
        || !equal(ledger.value(Field::Due, actor), zero())
    {
        KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
    }
}

#[cube]
fn check_transit(ledger: &Ledger<'_>, actor: u32, control: &mut [u32]) {
    let mut transit = TransitTotal::new();
    for good in 0u32..Good::COUNT as u32 {
        transit.add(goods_in_transit(ledger, good, actor));
    }
    transit.check(ledger.value(Field::Transit, actor), control);
}

#[cube]
pub(super) fn goods_in_transit(ledger: &Ledger<'_>, good: u32, actor: u32) -> Ticks {
    ledger.value_at(
        LedgerField::indexed_good(ledger.config, GoodAccount::Transit, good),
        actor,
    )
}
