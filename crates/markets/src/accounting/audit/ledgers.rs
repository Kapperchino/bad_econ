use super::*;
use bad_econ_core::fault::{ArithmeticOverflow, reject};
use bad_econ_core::table::{At, Reading};
use bad_econ_world::host::{PayrollMismatch, TransitMismatch, UnsettledCommitments};
use bad_econ_world::tables::{ActorRow, ActorView, EachGood};

#[value]
pub(super) struct TransitTotal {
    amount: u64,
    overflow: bool,
}

#[calculation]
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

    pub fn check(&self, held: Ticks) {
        if self.overflow {
            reject::<ArithmeticOverflow>();
        }
        if self.amount != native(held) {
            reject::<TransitMismatch>();
        }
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

#[bad_econ_core::model]
fn audit_ledgers(actor: &Actor, config: EconomyConfig, profiles: Profiles<Reading>) {
    let actor = actor.view();
    if const { config.payroll == PayrollTax::Withheld } {
        check_payroll(&config, &profiles, &actor);
    }
    if actor.unsettled() {
        reject::<UnsettledCommitments>();
    }
    check_transit(&actor);
}

#[calculation]
fn check_payroll(config: &EconomyConfig, profiles: &Profiles<Reading>, actor: &ActorView) {
    let accrued = PayrollAccrual::new(
        actor.gross_income,
        employment::payroll_members(profiles, config, actor.id()),
        config,
    );
    if !equal(actor.payroll_reserve, accrued.reserve)
        || !equal(actor.tax_treasury, accrued.tax)
        || !equal(actor.charge_treasury, accrued.charge)
    {
        reject::<PayrollMismatch>();
    }
}

#[calculation]
fn check_transit(actor: &ActorView) {
    let mut transit = TransitTotal::new();
    for good in 0u32..Good::COUNT as u32 {
        transit.add(goods_in_transit(actor, good));
    }
    transit.check(actor.transit);
}

#[calculation]
pub(super) fn goods_in_transit(actor: &ActorView, good: u32) -> Ticks {
    actor.goods_transit[At::<EachGood>::new(good)]
}
