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
    table::{At, Reading, Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_world::{
    crews::{SEATS, Staffing},
    host::Control,
    purses::Wallets,
    subsystem::Trace,
    tables::{Actor, ActorRow, ActorView, Actors, Crew, CrewRow, Crews, LaterActor, Seat},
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
    seat: u32,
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
    match Staffing::of(world) {
        Staffing::Households => {
            day.run(draw_paychecks)
                .run(pay_everyone)
                .run(cash_paychecks)
                .line_up::<Arrears, arrear::employer>()
                .run(pay_in_turn)
                .run(cash_arrears)
                .run(count_orders);
            decisions(world, &day, trace, confirm_pay)
        }
        Staffing::Crews => {
            day.run(claim_crew_pay)
                .run(pay_everyone)
                .run(pay_crews)
                .line_up::<Arrears, arrear::employer>()
                .run(pay_crews_in_turn)
                .run(bank_crew_pay)
                .run(count_orders);
            decisions(world, &day, trace, confirm_crew_pay)
        }
    }
}

#[cube]
fn paymaster(config: &EconomyConfig, crew: &CrewRow, seat: At<Seat>) -> Ref<LaterActor> {
    Ref::<LaterActor>::new(assigned_row(crew.employer(seat)) - config.first_firm)
}

#[system(over = Crew, per = Seat)]
fn claim_crew_pay(crew: CrewRow, seat: At<Seat>, config: EconomyConfig, mut claims: ClaimDesk) {
    let due = crew.pay(seat);
    if !equal(due, zero()) {
        claims.claim(paymaster(&config, &crew, seat).row(), due);
    }
}

#[system(over = Crew, per = Seat)]
fn pay_crews(
    mut crew: CrewRow,
    seat: At<Seat>,
    config: EconomyConfig,
    in_turn: Sums<InTurn>,
    mut arrears: Listing<Arrears>,
) {
    let due = crew.pay(seat);
    if !equal(due, zero()) {
        let employer = paymaster(&config, &crew, seat);
        if in_turn.first(employer.row()) > 0 {
            arrears.list(Arrear {
                employer,
                worker: Ref::<Actor>::new(crew.id().row()),
                seat: seat.index(),
                due,
            });
        } else {
            crew.set_owed(seat, due);
        }
    }
}

#[system(over = LaterActor)]
fn pay_crews_in_turn(
    id: RowId,
    mut employer: ActorRow,
    crews: Crews,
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
                let row = Ref::<Crew>::new(arrear.worker.row());
                crews
                    .claim(Unique::<Crew>::assume(row))
                    .set_owed(At::<Seat>::new(arrear.seat), arrear.due);
            }
        }
        employer.set_escrow(escrow);
    }
}

#[system(over = Crew)]
fn bank_crew_pay(mut crew: CrewRow, actors: Actors, wallets: Wallets, mut control: Control) {
    let mut received = zero();
    let mut short = zero();
    for seat in 0..comptime!(SEATS) {
        let at = At::<Seat>::new(seat);
        let paid = crew.owed(at);
        let unpaid = minus(crew.pay(at), paid);
        received = plus(received, paid).record(&mut control.words);
        crew.set_pay(at, paid);
        crew.set_owed(at, zero());
        short = plus(short, unpaid).record(&mut control.words);
    }
    if !equal(received, zero()) {
        let row = Ref::<Actor>::new(crew.id().row());
        let mut worker = actors.claim(Unique::<Actor>::assume(row));
        wallets.wages(&worker.view(), &crew.view(), received);
        worker.set_due(short);
        worker.add_cash(received);
        worker.add_gross_income(received);
    }
}

#[system(over = Crew)]
fn confirm_crew_pay(crew: CrewRow, actors: Actors, mut verdicts: Listing<Verdicts>) {
    let worker = Ref::<Actor>::new(crew.id().row());
    let account = actors.at(worker);
    if account.employed().extract(LOW_WORD) > 0 {
        verdicts.list(Verdict {
            worker,
            accepted: u32::cast_from(equal(account.due(), zero())),
        });
    }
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
                seat: 0u32,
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
