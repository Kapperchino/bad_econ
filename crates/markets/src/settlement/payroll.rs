use super::{
    evidence::{
        Decisions, Rotation, Turnout, Turnouts, Verdict, Verdicts, count_orders, decisions,
    },
    withholding::PayrollAccrual,
};
use crate::*;
use anyhow::Result;
use bad_econ_core::{
    bundle,
    list::{List, Listed, Listing, Packed},
    record, system,
    system::RowId,
    table::{Reading, Ref, Unique},
    tally::{Post, Sums, Tally},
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

#[record]
pub struct Arrear {
    employer: Ref<LaterActor>,
    worker: Ref<Actor>,
    due: Ticks,
}

struct Arrears;

impl List for Arrears {
    type Row = Arrear;
}

const MOST_CLAIMANTS: u32 = 1 << (u32::BITS / 2);

struct Claimants;
struct Claimed;
struct InTurn;

impl Tally for Claimants {
    type By = LaterActor;
}

impl Tally for Claimed {
    type By = LaterActor;
}

impl Tally for InTurn {
    type By = LaterActor;
}

#[bundle]
struct ClaimDesk {
    claimants: Post<Claimants>,
    claimed: Post<Claimed>,
}

#[cube]
impl ClaimDesk {
    fn claim(&mut self, firm: u32, amount: Ticks) {
        let vast = u32::cast_from(amount.extract(HIGH_WORD) > 0);
        self.claimants.post(firm, 1u32, vast);
        self.claimed.post_amount(firm, amount);
    }
}

#[bundle]
struct ClaimTotals {
    claimants: Sums<Claimants>,
    claimed: Sums<Claimed>,
}

#[cube]
impl ClaimTotals {
    fn claimants(&self, firm: u32) -> u32 {
        self.claimants.first(firm)
    }

    fn amount(&self, firm: u32) -> Ticks {
        self.claimed.amount(firm)
    }

    fn met_by(&self, firm: u32, funds: Ticks) -> bool {
        self.claimants(firm) <= MOST_CLAIMANTS
            && self.claimants.second(firm) == 0
            && !lt(funds, self.amount(firm))
    }
}

pub fn pay_wages(world: &World, start: u32, trace: Trace) -> Result<Decisions> {
    let day = world.play().tune(Rotation { start });
    day.run(draw_paychecks)
        .run(pay_everyone)
        .run(cash_paychecks)
        .line_up::<Arrears, arrear::employer>()
        .run(pay_in_turn)
        .run(cash_arrears)
        .run(count_orders);
    decisions(world, &day, trace, confirm_pay)
}

#[system(over = Actor)]
fn draw_paychecks(
    worker: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
    mut claims: ClaimDesk,
    mut paychecks: Listing<Paychecks>,
) {
    let employer = worker.employer().extract(LOW_WORD);
    if employer > 0 && !equal(worker.due(), zero()) {
        let paycheck = Paycheck::drawn(
            &config,
            &profiles,
            &worker.view(),
            Ref::<LaterActor>::new(employer - 1 - config.first_firm),
            &mut control.words,
        );
        claims.claim(
            paycheck.employer.row(),
            select(paycheck.sound != 0, paycheck.due, zero()),
        );
        paychecks.list(paycheck);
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
        worker.set_due(zero());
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
fn pay_everyone(
    id: RowId,
    mut employer: ActorRow,
    claims: ClaimTotals,
    mut in_turn: Post<InTurn>,
    mut turnouts: Listing<Turnouts>,
) {
    let orders = claims.claimants(id.row);
    let escrow = employer.escrow();
    let met = claims.met_by(id.row, escrow);
    in_turn.post(id.row, u32::cast_from(!met), 0u32);
    if orders > 0 {
        turnouts.list(Turnout { orders });
    }
    if met {
        employer.set_escrow(minus(escrow, claims.amount(id.row)));
    }
}

#[system(over = Listed<Paychecks>)]
fn cash_paychecks(
    id: RowId,
    config: EconomyConfig,
    actors: Actors,
    paychecks: Listed<Paychecks>,
    in_turn: Sums<InTurn>,
    mut arrears: Listing<Arrears>,
) {
    if paychecks.holds(id.row) {
        let paycheck = paychecks.at(id.row);
        let sound = paycheck.sound != 0;
        let waits = in_turn.first(paycheck.employer.row()) > 0;
        if sound && waits {
            arrears.list(Arrear {
                employer: paycheck.employer,
                worker: paycheck.worker,
                due: paycheck.due,
            });
        }
        if sound && !waits {
            paycheck.cash_in(&config, &mut actors.claim(paycheck.payee()));
        }
    }
}

#[system(over = LaterActor)]
fn pay_in_turn(
    id: RowId,
    mut employer: ActorRow,
    actors: Actors,
    rotation: Rotation,
    arrears: Packed<Arrears>,
) {
    let staff = arrears.queue::<arrear::employer, arrear::worker>(id.row, rotation.start);
    if staff.length() > 0 {
        let mut escrow = employer.escrow();
        for turn in 0..staff.length() {
            let arrear = arrears.at(staff.place(turn));
            if !lt(escrow, arrear.due) {
                escrow = minus(escrow, arrear.due);
                actors
                    .claim(Unique::<Actor>::assume(arrear.worker))
                    .set_due(zero());
            }
        }
        employer.set_escrow(escrow);
    }
}

#[system(over = Listed<Arrears>)]
fn cash_arrears(
    id: RowId,
    config: EconomyConfig,
    actors: Actors,
    arrears: Listed<Arrears>,
    paychecks: Listed<Paychecks>,
) {
    if arrears.holds(id.row) {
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
