use super::*;
use bad_econ_core::table::{At, Reading};
use bad_econ_world::tables::{ActorRow, ActorView, EachGood};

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

pub(super) struct Audited<'a> {
    world: &'a World,
}

impl<'a> Audited<'a> {
    pub(super) fn collect(world: &'a World, rings: &RingValidation<'_>) -> Self {
        rings.check(world);
        world.play().run(audit_ledgers);
        Self { world }
    }

    pub(super) fn into_world(self) -> &'a World {
        self.world
    }
}

#[system(over = Actor)]
fn audit_ledgers(
    actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
) {
    let actor = actor.view();
    if comptime!(config.payroll == PayrollTax::Withheld) {
        check_payroll(&config, &profiles, &actor, &mut control.words);
    }
    check_commitments(&actor, &mut control.words);
    check_transit(&actor, &mut control.words);
}

#[cube]
fn check_payroll(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actor: &ActorView,
    control: &mut [u32],
) {
    let accrued = PayrollAccrual::new(
        actor.gross_income(),
        employment::payroll_members(profiles, config, actor.id()),
        config,
        control,
    );
    if !equal(actor.payroll_reserve(), accrued.reserve)
        || !equal(actor.tax_treasury(), accrued.tax)
        || !equal(actor.charge_treasury(), accrued.charge)
    {
        KernelFaults::new(comptime!(FaultFlags::PAYROLL_MISMATCH)).record(control);
    }
}

#[cube]
fn check_commitments(actor: &ActorView, control: &mut [u32]) {
    if actor.unsettled() {
        KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
    }
}

#[cube]
fn check_transit(actor: &ActorView, control: &mut [u32]) {
    let mut transit = TransitTotal::new();
    for good in 0u32..Good::COUNT as u32 {
        transit.add(goods_in_transit(actor, good));
    }
    transit.check(actor.transit(), control);
}

#[cube]
pub(super) fn goods_in_transit(actor: &ActorView, good: u32) -> Ticks {
    actor.goods_transit(At::<EachGood>::new(good))
}
