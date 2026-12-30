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
    proof::cover,
    record,
    settlement::{Closed, ListedRows, Open, Ordered, PackedRows, Pending},
    system,
    system::RowId,
    table::{At, Reading, Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_world::posting::{Wages, withhold};
use bad_econ_world::{
    crews::Staffing,
    host::Control,
    purses::Wallets,
    subsystem::Trace,
    tables::{Actor, ActorRow, Actors, Crew, CrewRow, CrewView, Crews, LaterActor, Seat},
    world::World,
};

#[record]
pub struct Paycheck {
    employer: Ref<LaterActor>,
    worker: Unique<Actor>,
    sound: u32,
    due: Ticks,
    gross_income: Ticks,
    reserve: Ticks,
    tax: Ticks,
    charge: Ticks,
}

#[record]
pub struct CrewPayment {
    worker: Unique<Actor>,
    received: Ticks,
    short: Ticks,
}

struct CrewPayments;

impl List for CrewPayments {
    type Row = CrewPayment;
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

#[record]
pub struct DeferredWage {
    employer: Ref<LaterActor>,
    worker: Unique<Actor>,
    due: Ticks,
}

struct DeferredWages;

impl List for DeferredWages {
    type Row = DeferredWage;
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

struct Claims<M>(std::marker::PhantomData<M>);
struct Approved<M>(std::marker::PhantomData<M>);
struct Disbursed<M>(std::marker::PhantomData<M>);

pub fn pay_wages(world: &World, start: u32, trace: Trace) -> Result<Decisions> {
    let day = world.play().tune(Rotation { start });
    match Staffing::of(world) {
        Staffing::Households => {
            draw_paychecks()
                .then(pay_everyone())
                .then(cash_paychecks())
                .line_up()
                .then(pay_in_turn())
                .then(cash_arrears())
                .run(&day);
            day.run(count_orders);
            decisions(world, &day, trace, confirm_pay)
        }
        Staffing::Crews => {
            claim_crew_pay()
                .then(pay_everyone())
                .then(pay_crews())
                .line_up()
                .then(pay_crews_in_turn())
                .then(list_crew_pay())
                .pack()
                .then(bank_crew_pay())
                .run(&day);
            day.run(count_orders);
            decisions(world, &day, trace, confirm_crew_pay)
        }
    }
}

#[cube]
fn paymaster(config: &EconomyConfig, crew: &CrewView, seat: At<Seat>) -> Ref<LaterActor> {
    Ref::<LaterActor>::new(assigned_row(crew.employer(seat)) - config.first_firm)
}

#[system(over = Crew, per = Seat)]
#[transition(Open -> Claims<Crew>)]
fn claim_crew_pay(crew: CrewRow, seat: At<Seat>, config: EconomyConfig, mut claims: ClaimDesk) {
    let due = crew.pay(seat);
    if !equal(due, zero()) {
        claims.claim(paymaster(&config, &crew.view(), seat).row(), due);
    }
}

#[system(over = Crew, per = Seat)]
#[transition(Approved<Crew> -> Pending<Crew, Arrears, arrear::employer>)]
#[partitioned(crew, seat)]
fn pay_crews(
    mut crew: CrewRow,
    seat: At<Seat>,
    config: EconomyConfig,
    in_turn: Sums<InTurn>,
    mut arrears: Listing<Arrears>,
) {
    let due = crew.view().pay(seat);
    if !equal(due, zero()) {
        let employer = paymaster(&config, &crew.view(), seat);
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
#[transition(Ordered<Crew, Arrears, arrear::employer> -> Disbursed<Crew>)]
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
            let payment = cover(escrow, arrear.due);
            escrow = payment.remaining;
            if equal(payment.paid, arrear.due) {
                let row = Ref::<Crew>::new(arrear.worker.row());
                crews
                    .claim_at(row)
                    .set_owed(At::<Seat>::new(arrear.seat), payment.paid);
            }
        }
        Wages {
            gross: minus(employer.escrow(), escrow),
        }
        .pay(&mut employer.employer_account());
    }
}

#[system(over = Crew)]
#[transition(Disbursed<Crew> -> ListedRows<CrewPayments>)]
fn list_crew_pay(mut crew: CrewRow, mut payments: Listing<CrewPayments>, mut control: Control) {
    let mut received = zero();
    let mut short = zero();
    for seat in 0..crew.view().seats() {
        let at = At::<Seat>::new(seat);
        let paid = crew.owed(at);
        let unpaid = minus(crew.pay(at), paid);
        received = plus(received, paid).record(&mut control.words);
        crew.set_pay(at, paid);
        crew.set_owed(at, zero());
        short = plus(short, unpaid).record(&mut control.words);
    }
    if !equal(received, zero()) {
        payments.list(CrewPayment {
            worker: Unique::<Actor>::beside::<Crew>(crew.own()),
            received,
            short,
        });
    }
}

#[system(over = Listed<Packed<CrewPayments>>)]
#[transition(PackedRows<CrewPayments> -> Closed)]
fn bank_crew_pay(
    id: RowId,
    payments: Packed<CrewPayments>,
    actors: Actors,
    crews: Crews,
    wallets: Wallets,
) {
    if id.row < payments.count() {
        let payment = payments.at(id.row);
        let mut worker = actors.claim(payment.worker);
        let crew = crews.at(Ref::<Crew>::new(worker.id().row()));
        wallets.wages(&worker.view(), &crew, payment.received);
        worker.set_due(payment.short);
        Wages {
            gross: payment.received,
        }
        .receive(&mut worker.employee());
        worker.add_gross_income(payment.received);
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
#[transition(Open -> Claims<Paychecks>)]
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
            &worker,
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
        payee: &ActorRow,
        employer: Ref<LaterActor>,
        control: &mut [u32],
    ) -> Paycheck {
        let worker = payee.own();
        let due = payee.due();
        let earned = payee.gross_income();
        let gross_income = plus(earned, due).record(control);
        match comptime!(config.payroll) {
            PayrollTax::Untaxed => Paycheck {
                employer,
                worker,
                sound: 1u32,
                due,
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
                    gross_income,
                    reserve: after.reserve,
                    tax: minus(after.tax, before.tax),
                    charge: minus(after.charge, before.charge),
                }
            }
        }
    }

    fn payee(&self) -> Unique<Actor> {
        self.worker
    }

    fn cash_in(&self, config: &EconomyConfig, worker: &mut ActorRow) {
        worker.set_due(zero());
        worker.set_gross_income(self.gross_income);
        Wages { gross: self.due }.receive(&mut worker.employee());
        if comptime!(config.payroll == PayrollTax::Withheld) {
            let previous = worker.payroll_reserve();
            withhold(
                &mut worker.employee(),
                previous,
                self.reserve,
                self.tax,
                self.charge,
            );
        }
    }
}

#[system(over = LaterActor)]
#[transition(for<M> Claims<M> -> Approved<M>)]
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
        Wages {
            gross: claims.amount(id.row),
        }
        .pay(&mut employer.employer_account());
    }
}

#[system(over = Listed<Paychecks>)]
#[transition(Approved<Paychecks> -> Pending<Paychecks, DeferredWages, deferred_wage::employer>)]
fn cash_paychecks(
    id: RowId,
    config: EconomyConfig,
    actors: Actors,
    paychecks: Listed<Paychecks>,
    in_turn: Sums<InTurn>,
    mut arrears: Listing<DeferredWages>,
) {
    if paychecks.holds(id.row) {
        let paycheck = paychecks.at(id.row);
        let sound = paycheck.sound != 0;
        let waits = in_turn.first(paycheck.employer.row()) > 0;
        if sound && waits {
            arrears.list(DeferredWage {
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
#[transition(Ordered<Paychecks, DeferredWages, deferred_wage::employer> -> Disbursed<Paychecks>)]
fn pay_in_turn(
    id: RowId,
    mut employer: ActorRow,
    actors: Actors,
    rotation: Rotation,
    arrears: Packed<DeferredWages>,
) {
    let staff =
        arrears.queue::<deferred_wage::employer, deferred_wage::worker>(id.row, rotation.start);
    if staff.length() > 0 {
        let mut escrow = employer.escrow();
        for turn in 0..staff.length() {
            let arrear = arrears.at(staff.place(turn));
            let payment = cover(escrow, arrear.due);
            escrow = payment.remaining;
            if equal(payment.paid, arrear.due) {
                actors.claim(arrear.worker).set_due(zero());
            }
        }
        Wages {
            gross: minus(employer.escrow(), escrow),
        }
        .pay(&mut employer.employer_account());
    }
}

#[system(over = Listed<DeferredWages>)]
#[transition(Disbursed<Paychecks> -> Closed)]
fn cash_arrears(
    id: RowId,
    config: EconomyConfig,
    actors: Actors,
    arrears: Listed<DeferredWages>,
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
        let worker = paychecks.at(id.row).worker.target();
        verdicts.list(Verdict {
            worker,
            accepted: u32::cast_from(equal(actors.at(worker).due(), zero())),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_compute::testing::device;
    use bad_econ_core::world::Version;
    use bad_econ_domain::{Economy, Experiment, GroupTarget, Scenario};
    use bad_econ_world::{configuration::Configured, world::Opening};

    #[system(over = Crew)]
    fn assign_claims(mut crew: CrewRow, config: EconomyConfig) {
        let row = crew.id().row();
        let first = At::<Seat>::new(0);
        let second = At::<Seat>::new(1);
        crew.set_employer(first, config.first_firm + 1);
        crew.set_employer(second, config.first_firm + 2);
        crew.set_hired(first, 1);
        crew.set_hired(second, 1);
        crew.set_pay(first, ticks(select(row % 64 == 1, row + 1, 0), 0));
        crew.set_pay(second, ticks(7, 0));
    }

    #[test]
    fn packed_pay_keeps_each_workers_credit_and_shortfall_on_gpu() -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            20_000,
            GroupTarget::at_least_one(150),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        let first = state.actors.first_firm();
        let groups = scenario.population_rows();
        assert!(groups > 129);
        let escrow = (1..groups).step_by(64).map(|row| row as u64 + 1).sum();
        state.set(Field::Escrow, first, escrow);
        state.set(Field::Escrow, first + 1, 0);
        let world = World::new(
            &device,
            Opening {
                config: Configured::new(&device, &scenario, &state),
                capacity: state.actors.len(),
                balances: Vec::new(),
                scenario,
                state: state.clone(),
            },
        )?;
        world.play().run(assign_claims);
        pay_wages(&world, 0, Trace::Discard)?;
        world.check()?;
        let crews = world.read::<Crew>()?;
        let mut paid = state.clone();
        paid.values = world.ledger(Version::Live)?;
        assert_eq!(paid.get(Field::Escrow, first), 0);
        for row in 0..groups {
            let amount = match row % 64 {
                1 => row as u64 + 1,
                _ => 0,
            };
            let due = match amount {
                0 => state.get(Field::Due, row),
                _ => 7,
            };
            assert_eq!(crews.pay(row, 0), amount);
            assert_eq!(crews.pay(row, 1), 0);
            assert_eq!(crews.owed(row, 0), 0);
            assert_eq!(crews.owed(row, 1), 0);
            assert_eq!(paid.get(Field::Due, row), due);
            for field in [Field::Cash, Field::GrossIncome] {
                assert_eq!(paid.get(field, row), state.get(field, row) + amount);
            }
        }
        Ok(())
    }
}
