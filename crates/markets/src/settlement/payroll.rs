use super::{
    evidence::{
        Decisions, Rotation, Turnout, Turnouts, Verdict, Verdicts, count_orders, decisions,
    },
    withholding::PayrollAccrual,
};
use crate::*;
use anyhow::Result;
use bad_econ_core::{
    list::{List, Listed, Listing, Packed},
    record, system,
    system::RowId,
    table::{Reading, Ref, Unique},
};
use bad_econ_world::{
    host::Control,
    subsystem::Trace,
    tables::{Actor, ActorRow, ActorView, Actors, LaterActor},
    world::World,
};

#[record]
pub struct Paycheck {
    employer: Ref<LaterActor>,
    worker: Ref<Actor>,
    sound: u32,
    due: Ticks,
    cash: Ticks,
    gross_income: Ticks,
    reserve: Ticks,
    tax: Ticks,
    charge: Ticks,
}

struct Paychecks;

impl List for Paychecks {
    type Row = Paycheck;
}

pub fn pay_wages(world: &World, start: u32, trace: Trace) -> Result<Decisions> {
    let day = world.play().tune(Rotation { start });
    day.run(draw_paychecks)
        .line_up::<Paychecks, paycheck::employer>()
        .run(pay_in_turn)
        .run(cash_paychecks)
        .run(count_orders);
    decisions(world, &day, trace, confirm_pay)
}

#[system(over = Actor)]
fn draw_paychecks(
    worker: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
    mut paychecks: Listing<Paychecks>,
) {
    let employer = worker.employer().extract(LOW_WORD);
    if employer > 0 && !equal(worker.due(), zero()) {
        paychecks.list(Paycheck::drawn(
            &config,
            &profiles,
            &worker.view(),
            Ref::<LaterActor>::new(employer - 1 - config.first_firm),
            &mut control.words,
        ));
    }
}

#[cube]
impl Paycheck {
    fn drawn(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        payee: &ActorView,
        employer: Ref<LaterActor>,
        control: &mut [u32],
    ) -> Paycheck {
        let worker = payee.id();
        let due = payee.due();
        let earned = payee.gross_income();
        let cash = payee.cash();
        let gross_income = plus(earned, due).record(control);
        match comptime!(config.payroll) {
            PayrollTax::Untaxed => Paycheck {
                employer,
                worker,
                sound: 1u32,
                due,
                cash: plus(cash, due).record(control),
                gross_income,
                reserve: zero(),
                tax: zero(),
                charge: zero(),
            },
            PayrollTax::Withheld => {
                let members = employment::payroll_members(profiles, config, payee.id());
                let before = PayrollAccrual::new(earned, members, config, control);
                let after = PayrollAccrual::new(gross_income, members, config, control);
                let reserve = payee.payroll_reserve();
                Paycheck {
                    employer,
                    worker,
                    sound: u32::cast_from(equal(reserve, before.reserve)),
                    due,
                    cash: plus(cash, minus(after.net, before.net)).record(control),
                    gross_income,
                    reserve: after.reserve,
                    tax: plus(payee.tax_treasury(), minus(after.tax, before.tax)).record(control),
                    charge: plus(payee.charge_treasury(), minus(after.charge, before.charge))
                        .record(control),
                }
            }
        }
    }

    fn payee(&self) -> Unique<Actor> {
        Unique::<Actor>::assume(self.worker)
    }

    fn cash_in(&self, config: &EconomyConfig, worker: &mut ActorRow) {
        worker.set_cash(self.cash);
        worker.set_gross_income(self.gross_income);
        if comptime!(config.payroll == PayrollTax::Withheld) {
            worker.set_payroll_reserve(self.reserve);
            worker.set_tax_treasury(self.tax);
            worker.set_charge_treasury(self.charge);
        }
    }
}

#[system(over = LaterActor)]
fn pay_in_turn(
    id: RowId,
    mut employer: ActorRow,
    actors: Actors,
    rotation: Rotation,
    paychecks: Packed<Paychecks>,
    mut turnouts: Listing<Turnouts>,
) {
    let staff = paychecks.queue::<paycheck::employer, paycheck::worker>(id.row, rotation.start);
    if staff.length() > 0 {
        let mut escrow = employer.escrow();
        for turn in 0..staff.length() {
            let paycheck = paychecks.at(staff.place(turn));
            if paycheck.sound != 0 && !lt(escrow, paycheck.due) {
                escrow = minus(escrow, paycheck.due);
                actors.claim(paycheck.payee()).set_due(zero());
            }
        }
        employer.set_escrow(escrow);
        turnouts.list(Turnout {
            orders: staff.length(),
        });
    }
}

#[system(over = Listed<Paychecks>)]
fn cash_paychecks(id: RowId, config: EconomyConfig, actors: Actors, paychecks: Listed<Paychecks>) {
    if paychecks.holds(id.row) {
        let paycheck = paychecks.at(id.row);
        let mut worker = actors.claim(paycheck.payee());
        if equal(worker.due(), zero()) {
            paycheck.cash_in(&config, &mut worker);
        }
    }
}

#[system(over = Listed<Paychecks>)]
fn confirm_pay(
    id: RowId,
    actors: Actors,
    paychecks: Listed<Paychecks>,
    mut verdicts: Listing<Verdicts>,
) {
    if paychecks.holds(id.row) {
        let worker = paychecks.at(id.row).worker;
        verdicts.list(Verdict {
            worker,
            accepted: u32::cast_from(equal(actors.at(worker).due(), zero())),
        });
    }
}
