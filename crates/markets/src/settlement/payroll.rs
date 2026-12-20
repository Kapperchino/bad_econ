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
    table::Ref,
};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    subsystem::Trace,
    tables::{Actor, LaterActor},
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

pub fn pay_wages(host: &EconomyHost<'_>, start: u32, trace: Trace) -> Result<Decisions> {
    let day = host.play().tune(Rotation { start });
    day.run(draw_paychecks)
        .line_up::<Paychecks, paycheck::employer>()
        .run(pay_in_turn)
        .run(cash_paychecks)
        .run(count_orders);
    decisions(host, &day, trace, confirm_pay)
}

#[system(over = Actor)]
fn draw_paychecks(
    id: RowId,
    books: Books,
    mut control: Control,
    mut paychecks: Listing<Paychecks>,
) {
    let economy = EconomyView::of(&books);
    let employer = economy.ledger.number(Field::Employer, id.row);
    if employer > 0 && !equal(economy.ledger.value(Field::Due, id.row), zero()) {
        paychecks.list(Paycheck::drawn(
            &economy,
            &mut control.words,
            Ref::<Actor>::new(id.row),
            Ref::<LaterActor>::new(employer - 1 - books.config.first_firm),
        ));
    }
}

#[cube]
impl Paycheck {
    fn drawn(
        economy: &EconomyView<'_>,
        control: &mut [u32],
        worker: Ref<Actor>,
        employer: Ref<LaterActor>,
    ) -> Paycheck {
        let ledger = &economy.ledger;
        let config = ledger.config;
        let payee = worker.row();
        let due = ledger.value(Field::Due, payee);
        let earned = ledger.value(Field::GrossIncome, payee);
        let cash = ledger.value(Field::Cash, payee);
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
                let members = employment::payroll_members(&economy.actors, config, payee);
                let before = PayrollAccrual::new(earned, members, config, control);
                let after = PayrollAccrual::new(gross_income, members, config, control);
                let reserve = ledger.value(Field::PayrollReserve, payee);
                Paycheck {
                    employer,
                    worker,
                    sound: u32::cast_from(equal(reserve, before.reserve)),
                    due,
                    cash: plus(cash, minus(after.net, before.net)).record(control),
                    gross_income,
                    reserve: after.reserve,
                    tax: plus(
                        ledger.value(Field::TaxTreasury, payee),
                        minus(after.tax, before.tax),
                    )
                    .record(control),
                    charge: plus(
                        ledger.value(Field::ChargeTreasury, payee),
                        minus(after.charge, before.charge),
                    )
                    .record(control),
                }
            }
        }
    }

    fn cash_in(&self, ledger: &mut Ledger<'_>) {
        let worker = self.worker.row();
        ledger.set(Field::Cash, worker, self.cash);
        ledger.set(Field::GrossIncome, worker, self.gross_income);
        if comptime!(ledger.config.payroll == PayrollTax::Withheld) {
            ledger.set(Field::PayrollReserve, worker, self.reserve);
            ledger.set(Field::TaxTreasury, worker, self.tax);
            ledger.set(Field::ChargeTreasury, worker, self.charge);
        }
    }
}

#[system(over = LaterActor)]
fn pay_in_turn(
    id: RowId,
    mut books: Books,
    rotation: Rotation,
    paychecks: Packed<Paychecks>,
    mut turnouts: Listing<Turnouts>,
) {
    let employer = books.later(id.row);
    let staff = paychecks.queue::<paycheck::employer, paycheck::worker>(id.row, rotation.start);
    if staff.length() > 0 {
        let mut ledger = Ledger::new(&books.words, &books.config);
        let mut escrow = ledger.value(Field::Escrow, employer);
        for turn in 0..staff.length() {
            let paycheck = paychecks.at(staff.place(turn));
            if paycheck.sound != 0 && !lt(escrow, paycheck.due) {
                escrow = minus(escrow, paycheck.due);
                ledger.set(Field::Due, paycheck.worker.row(), zero());
            }
        }
        ledger.set(Field::Escrow, employer, escrow);
        turnouts.list(Turnout {
            orders: staff.length(),
        });
    }
}

#[system(over = Listed<Paychecks>)]
fn cash_paychecks(id: RowId, mut books: Books, paychecks: Listed<Paychecks>) {
    if paychecks.holds(id.row) {
        let paycheck = paychecks.at(id.row);
        let mut ledger = Ledger::new(&books.words, &books.config);
        if equal(ledger.value(Field::Due, paycheck.worker.row()), zero()) {
            paycheck.cash_in(&mut ledger);
        }
    }
}

#[system(over = Listed<Paychecks>)]
fn confirm_pay(
    id: RowId,
    books: Books,
    paychecks: Listed<Paychecks>,
    mut verdicts: Listing<Verdicts>,
) {
    if paychecks.holds(id.row) {
        let worker = paychecks.at(id.row).worker;
        let due = Ledger::new(&books.words, &books.config).value(Field::Due, worker.row());
        verdicts.list(Verdict {
            worker,
            accepted: u32::cast_from(equal(due, zero())),
        });
    }
}
