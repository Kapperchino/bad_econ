use super::{Budget, HOUSEHOLD_CASH, store, stored};
use crate::{
    crews::SEATS,
    hardship::{COLD, HUNGER, Ordeal, Strain},
    kinds::good_word,
    policy::{POLICY_SCALE, REVIEW_DAYS},
    stock::each_good,
    tables::{ActorView, Band, CrewView, PurseRow, PurseView, Seat, purse},
};
use bad_econ_compute::storage::words::{Ticks, narrowed, native, quotient, ratio};
use bad_econ_core::{
    groups::{Layer, Split, Spread},
    table::{At, Reading, Reads},
};
use bad_econ_domain::{Good, HOUSEHOLD_BANDS, TRIALS};
use cubecl::prelude::*;

pub(super) const BANDS: u32 = HOUSEHOLD_BANDS as u32;

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(super) struct Cohort {
    pub people: u32,
    pub working: u32,
    pub eaten: u32,
    pub bread: u64,
    pub income: u64,
    pub arrears: u64,
    pub hunger: Ordeal,
    pub cold: Ordeal,
}

#[cube]
pub(super) fn portion(amount: u64, part: u32, whole: u32) -> u64 {
    native(ratio(narrowed(amount), min(part, whole), max(whole, 1)).value)
}

#[cube]
fn trial(rank: u32, kind: u32) -> u32 {
    rank * comptime!(TRIALS as u32) + kind
}

#[cube]
fn distance(a: f32, b: f32) -> f32 {
    let gap = a - b;
    gap * gap
}

#[cube]
fn level(amount: u64, members: f32) -> f32 {
    (1.0f32 + f32::cast_from(amount) / members).ln()
}

#[cube]
impl Cohort {
    pub fn empty() -> Cohort {
        Cohort {
            people: 0u32,
            working: 0u32,
            eaten: 0u32,
            bread: 0u64,
            income: 0u64,
            arrears: 0u64,
            hunger: Ordeal::none(),
            cold: Ordeal::none(),
        }
    }

    pub fn at<A>(purse: &PurseView<A>, rank: u32) -> Cohort
    where
        A: Reads<purse::people>
            + Reads<purse::working>
            + Reads<purse::eaten>
            + Reads<purse::bread>
            + Reads<purse::income>
            + Reads<purse::arrears>
            + Reads<purse::sufferers>
            + Reads<purse::suffered>
            + Reads<purse::squared>
            + 'static,
    {
        let at = At::<Band>::new(rank);
        Cohort {
            people: purse.people(at),
            working: purse.working(at),
            eaten: purse.eaten(at),
            bread: native(purse.bread(at)),
            income: native(purse.income(at)),
            arrears: native(purse.arrears(at)),
            hunger: Ordeal::at(purse, trial(rank, comptime!(HUNGER))),
            cold: Ordeal::at(purse, trial(rank, comptime!(COLD))),
        }
    }

    pub fn store(&self, purse: &mut PurseRow, rank: u32) {
        let at = At::<Band>::new(rank);
        purse.set_people(at, self.people);
        purse.set_working(at, self.working);
        purse.set_eaten(at, self.eaten);
        purse.set_bread(at, narrowed(self.bread));
        purse.set_income(at, narrowed(self.income));
        purse.set_arrears(at, narrowed(self.arrears));
        self.hunger.settle(purse, trial(rank, comptime!(HUNGER)));
        self.cold.settle(purse, trial(rank, comptime!(COLD)));
    }

    fn loss(&self, money: &Layer, other: &Cohort, savings: &Layer) -> f32 {
        let a = f32::cast_from(self.people);
        let b = f32::cast_from(other.people);
        let apart = distance(level(money.amount, a), level(savings.amount, b))
            + distance(
                f32::cast_from(self.working) / a,
                f32::cast_from(other.working) / b,
            )
            + distance(level(self.bread, a), level(other.bread, b))
            + distance(level(self.income, a), level(other.income, b))
            + distance(level(self.arrears, a), level(other.arrears, b))
            + distance(
                f32::cast_from(self.hunger.people) / a,
                f32::cast_from(other.hunger.people) / b,
            )
            + distance(
                f32::cast_from(self.cold.people) / a,
                f32::cast_from(other.cold.people) / b,
            );
        apart * a * b / (a + b)
    }

    pub fn joined(&self, other: &Cohort) -> Cohort {
        Cohort {
            people: self.people + other.people,
            working: self.working + other.working,
            eaten: self.eaten + other.eaten,
            bread: self.bread + other.bread,
            income: self.income + other.income,
            arrears: self.arrears + other.arrears,
            hunger: self.hunger.joined(&other.hunger),
            cold: self.cold.joined(&other.cold),
        }
    }

    pub fn without(&self, other: &Cohort) -> Cohort {
        Cohort {
            people: self.people - other.people,
            working: self.working - other.working,
            eaten: self.eaten - other.eaten,
            bread: self.bread - other.bread,
            income: self.income - other.income,
            arrears: self.arrears - other.arrears,
            hunger: self.hunger.without(&other.hunger),
            cold: self.cold.without(&other.cold),
        }
    }

    pub fn part(&self, people: u32) -> Cohort {
        Cohort {
            people,
            working: u32::cast_from(portion(u64::cast_from(self.working), people, self.people)),
            eaten: u32::cast_from(portion(u64::cast_from(self.eaten), people, self.people)),
            bread: portion(self.bread, people, self.people),
            income: portion(self.income, people, self.people),
            arrears: portion(self.arrears, people, self.people),
            hunger: self.hunger.part(people, self.people),
            cold: self.cold.part(people, self.people),
        }
    }
}

#[derive(CubeType)]
pub(super) struct Cohorts {
    people: Array<u32>,
    working: Array<u32>,
    eaten: Array<u32>,
    bread: Array<u64>,
    income: Array<u64>,
    arrears: Array<u64>,
    affected: Array<u32>,
    days: Array<u64>,
    squares: Array<u64>,
}

#[cube]
impl Cohorts {
    pub fn empty() -> Cohorts {
        let mut bands = Cohorts {
            people: Array::<u32>::new(comptime!(HOUSEHOLD_BANDS + 1)),
            working: Array::<u32>::new(comptime!(HOUSEHOLD_BANDS + 1)),
            eaten: Array::<u32>::new(comptime!(HOUSEHOLD_BANDS + 1)),
            bread: Array::<u64>::new(comptime!(HOUSEHOLD_BANDS + 1)),
            income: Array::<u64>::new(comptime!(HOUSEHOLD_BANDS + 1)),
            arrears: Array::<u64>::new(comptime!(HOUSEHOLD_BANDS + 1)),
            affected: Array::<u32>::new(comptime!((HOUSEHOLD_BANDS + 1) * TRIALS)),
            days: Array::<u64>::new(comptime!((HOUSEHOLD_BANDS + 1) * TRIALS)),
            squares: Array::<u64>::new(comptime!((HOUSEHOLD_BANDS + 1) * TRIALS)),
        };
        for rank in 0..comptime!(BANDS + 1) {
            bands.set(rank, &Cohort::empty());
        }
        bands
    }

    fn ordeal(&self, at: u32) -> Ordeal {
        Ordeal {
            people: self.affected[at as usize],
            days: self.days[at as usize],
            squares: self.squares[at as usize],
        }
    }

    fn record(&mut self, at: u32, ordeal: &Ordeal) {
        self.affected[at as usize] = ordeal.people;
        self.days[at as usize] = ordeal.days;
        self.squares[at as usize] = ordeal.squares;
    }

    pub fn get(&self, rank: u32) -> Cohort {
        Cohort {
            people: self.people[rank as usize],
            working: self.working[rank as usize],
            eaten: self.eaten[rank as usize],
            bread: self.bread[rank as usize],
            income: self.income[rank as usize],
            arrears: self.arrears[rank as usize],
            hunger: self.ordeal(trial(rank, comptime!(HUNGER))),
            cold: self.ordeal(trial(rank, comptime!(COLD))),
        }
    }

    pub fn set(&mut self, rank: u32, cohort: &Cohort) {
        self.people[rank as usize] = cohort.people;
        self.working[rank as usize] = cohort.working;
        self.eaten[rank as usize] = cohort.eaten;
        self.bread[rank as usize] = cohort.bread;
        self.income[rank as usize] = cohort.income;
        self.arrears[rank as usize] = cohort.arrears;
        self.record(trial(rank, comptime!(HUNGER)), &cohort.hunger);
        self.record(trial(rank, comptime!(COLD)), &cohort.cold);
    }

    pub fn admit(&mut self, cash: &mut Spread, layer: &Layer, cohort: &Cohort) {
        let at = cash.insert(layer);
        if at == 0 {
            let both = self.get(0u32).joined(cohort);
            self.set(0u32, &both);
        } else {
            let mut dest = comptime!(BANDS).runtime();
            while dest > at {
                let previous = self.get(dest - 1);
                self.set(dest, &previous);
                dest -= 1;
            }
            self.set(at, cohort);
        }
        if cash.overfull() {
            let mut joined = 1u32;
            let mut least = comptime!(f32::MAX).runtime();
            for rank in 1..comptime!(BANDS) {
                let cost = self.get(rank).loss(
                    &cash.band(rank),
                    &self.get(rank + 1),
                    &cash.band(rank + 1),
                );
                joined = select(cost < least, rank, joined);
                least = min(least, cost);
            }
            cash.combine(joined - 1);
            let both = self.get(joined).joined(&self.get(joined + 1));
            self.set(joined, &both);
            for dest in joined + 1..comptime!(BANDS) {
                let next = self.get(dest + 1);
                self.set(dest, &next);
            }
        }
    }

    pub fn total(&self) -> Cohort {
        let mut total = Cohort::empty();
        for rank in 0..comptime!(BANDS) {
            total = total.joined(&self.get(rank));
        }
        total
    }

    pub fn store(&self, purse: &mut PurseRow) {
        for rank in 0..comptime!(BANDS) {
            self.get(rank).store(purse, rank);
        }
    }

    pub fn aligned(purse: &PurseView, cash: &Spread) -> Cohorts {
        let mut bands = Cohorts::empty();
        let mut source = 0u32;
        let mut remaining = Cohort::at(purse, source);
        for rank in 0..comptime!(BANDS) {
            let mut wanted = cash.band(rank).members;
            let mut held = Cohort::empty();
            while wanted > 0 && source < comptime!(BANDS) {
                let take = min(remaining.people, wanted);
                let part = remaining.part(take);
                held = held.joined(&part);
                remaining = remaining.without(&part);
                wanted -= take;
                if remaining.people == 0 {
                    source += 1;
                    remaining = Cohort::at(purse, min(source, comptime!(BANDS - 1)));
                }
            }
            held.people += wanted;
            bands.set(rank, &held);
        }
        bands
    }

    pub fn balance(&mut self, household: &ActorView, jobs: u32) {
        let total = self.total();
        let bread = native(household.inventory(each_good(good_word(Good::Bread))));
        let income = native(household.income_forecast());
        let arrears = native(household.rent_arrears());
        let jobs = min(jobs, total.people);
        let mut workers = Adjustment::new(
            u64::cast_from(total.working),
            u64::cast_from(jobs),
            total.people - total.working,
        );
        let mut meals = Adjustment::new(total.bread, bread, total.people);
        let mut wages = Adjustment::new(total.income, income, select(jobs > 0, jobs, total.people));
        let mut rent = Adjustment::new(
            total.arrears,
            arrears,
            select(jobs < total.people, total.people - jobs, total.people),
        );
        for rank in 0..comptime!(BANDS) {
            let mut band = self.get(rank);
            band.working = u32::cast_from(
                workers.next(u64::cast_from(band.working), band.people - band.working),
            );
            band.income = wages.next(band.income, select(jobs > 0, band.working, band.people));
            band.bread = meals.next(band.bread, band.people);
            band.arrears = rent.next(
                band.arrears,
                select(jobs < total.people, band.people - band.working, band.people),
            );
            self.set(rank, &band);
        }
    }
}

#[derive(CubeType)]
struct Adjustment {
    added: Split,
    removed: Split,
}

#[cube]
impl Adjustment {
    fn new(before: u64, after: u64, weights: u32) -> Adjustment {
        let kept = min(before, after);
        Adjustment {
            added: Split::new(narrowed(after - kept), narrowed(u64::cast_from(weights))),
            removed: Split::new(narrowed(before - kept), narrowed(before)),
        }
    }

    fn next(&mut self, amount: u64, weight: u32) -> u64 {
        amount - native(self.removed.next(narrowed(amount)))
            + native(self.added.next(narrowed(u64::cast_from(weight))))
    }
}

#[cube]
pub(super) fn realign(purse: &mut PurseRow, cash: &Spread) {
    let mut changed = false;
    for rank in 0..comptime!(BANDS) {
        changed = changed || purse.people(At::<Band>::new(rank)) != cash.band(rank).members;
    }
    if changed {
        let bands = Cohorts::aligned(&purse.view(), cash);
        bands.store(purse);
    }
}

#[cube]
pub(super) fn hunger(purse: &mut PurseRow, need: u32, eaten: u32, recovery: u32) -> Ordeal {
    let mut living = 0u32;
    let mut recorded = 0u32;
    for rank in 0..comptime!(BANDS) {
        let slot = At::<Band>::new(rank);
        living += purse.people(slot);
        recorded += purse.eaten(slot);
    }
    let mut meals = Adjustment::new(u64::cast_from(recorded), u64::cast_from(eaten), living);
    let mut total = Ordeal::none();
    let mut seen = 0u32;
    let mut due = 0u32;
    for rank in 0..comptime!(BANDS) {
        let slot = At::<Band>::new(rank);
        let people = purse.people(slot);
        seen += people;
        let required = u32::cast_from(portion(u64::cast_from(need), seen, living));
        let served = u32::cast_from(meals.next(u64::cast_from(purse.eaten(slot)), people));
        let strain = Strain::shortage(people, required - due, served, recovery).hunger();
        let at = trial(rank, comptime!(HUNGER));
        let ordeal = Ordeal::at(&purse.view(), at).endured(&strain, people);
        ordeal.settle(purse, at);
        total = total.joined(&ordeal);
        due = required;
    }
    total
}

#[cube]
pub(super) fn cold(purse: &mut PurseRow, strain: &Strain, living: u32) -> Ordeal {
    let mut total = Ordeal::none();
    let mut seen = 0u32;
    let mut affected = 0u32;
    for rank in 0..comptime!(BANDS) {
        let people = purse.people(At::<Band>::new(rank));
        seen += people;
        let due = u32::cast_from(portion(u64::cast_from(strain.affected), seen, living));
        let stress = Strain {
            affected: due - affected,
            rise: strain.rise,
            relief: strain.relief,
        };
        let at = trial(rank, comptime!(COLD));
        let ordeal = Ordeal::at(&purse.view(), at).endured(&stress, people);
        ordeal.settle(purse, at);
        total = total.joined(&ordeal);
        affected = due;
    }
    total
}

#[cube]
pub(super) fn mourn(purse: &mut PurseRow, kind: u32, dead: u32, others: u32, living: u32) {
    let mut lost = dead;
    for rank in 0..comptime!(BANDS) {
        let at = trial(rank, kind);
        let ordeal = Ordeal::at(&purse.view(), at);
        let remaining = ordeal.without(&ordeal.part(others, living));
        let gone = min(remaining.people, lost);
        remaining.bury(gone).settle(purse, at);
        lost -= gone;
    }
}

#[derive(CubeType)]
pub struct Restock {
    pub target: Ticks,
    pub cycle: Ticks,
}

#[cube]
impl Restock {
    fn wanted(&self, held: u64, first: u32, past: u32, people: u32) -> u64 {
        let target = native(self.target);
        let cycle = native(self.cycle);
        let wants = portion(target, past, people) - portion(target, first, people);
        let threshold = portion(cycle, past, people) - portion(cycle, first, people);
        let missing = wants - min(wants, held);
        select(held == 0 || missing > threshold, missing, 0u64)
    }

    pub(super) fn order(&self, purse: &PurseView<Reading>, held: u64, price: u32) -> Budget {
        let cash = stored(purse);
        let mut people = 0u32;
        let mut stock = 0u64;
        for rank in 0..comptime!(BANDS) {
            let at = At::<Band>::new(rank);
            people += purse.people(at);
            stock += native(purse.bread(at));
        }
        let mut meals = Adjustment::new(stock, held, people);
        let mut seen = 0u32;
        let mut missing = 0u64;
        let mut power = 0u64;
        for rank in 0..comptime!(BANDS) {
            let at = At::<Band>::new(rank);
            let members = purse.people(at);
            let bread = meals.next(native(purse.bread(at)), members);
            let short = self.wanted(bread, seen, seen + members, people);
            seen += members;
            missing += short;
            let savings = cash.band(rank).amount;
            let bill = short * u64::cast_from(price);
            let margin = min(bill >> comptime!(super::PRICE_DRIFT), u64::MAX - bill);
            let limit = select(price > 0, min(savings, bill + margin), savings);
            power += select(short > 0, limit, 0u64);
        }
        Budget {
            units: narrowed(select(people > 1, missing, self.wanted(held, 0, 1, 1))),
            power: narrowed(select(people > 1, power, u64::MAX)),
        }
    }

    pub(super) fn deliver(&self, purse: &mut PurseRow, cash: &Spread, units: u32, price: u64) {
        let people = cash.members();
        let mut claims = Array::<u64>::new(comptime!(HOUSEHOLD_BANDS));
        let mut payable = 0u64;
        let mut seen = 0u32;
        for rank in 0..comptime!(BANDS) {
            let money = cash.band(rank);
            let bread = native(purse.bread(At::<Band>::new(rank)));
            let wanted = self.wanted(bread, seen, seen + money.members, people);
            seen += money.members;
            let willing = min(wanted, quotient(money.amount, max(price, 1u64)));
            claims[rank as usize] = willing;
            payable += willing;
        }
        let whole = select(payable > 0, payable, u64::cast_from(people));
        let mut shares = Split::new(narrowed(u64::cast_from(units)), narrowed(whole));
        let mut settled = Spread::empty(comptime!(HOUSEHOLD_CASH));
        let mut buyers = Cohorts::empty();
        for rank in 0..comptime!(BANDS) {
            let money = cash.band(rank);
            if money.members > 0 {
                let band = Cohort::at(&purse.view(), rank);
                let weight = select(
                    payable > 0,
                    claims[rank as usize],
                    u64::cast_from(money.members),
                );
                let bought = native(shares.next(narrowed(weight)));
                buyers.restock(&mut settled, &money, &band, bought, price);
            }
        }
        store(purse, &settled);
        buyers.store(purse);
    }
}

#[cube]
impl Cohorts {
    fn restock(
        &mut self,
        cash: &mut Spread,
        money: &Layer,
        band: &Cohort,
        bought: u64,
        price: u64,
    ) {
        let each = quotient(bought, u64::cast_from(money.members));
        let extra = u32::cast_from(bought - each * u64::cast_from(money.members));
        let regular = money.members - extra;
        let split = money.sample(regular);
        let mut ordinary = band.part(regular);
        let mut more = band.without(&ordinary);
        let left = money.amount - min(money.amount, bought * price);
        let units = each * u64::cast_from(regular);
        let due = min(split.poorer.amount, units * price);
        let kept = min(split.poorer.amount - due, left);
        ordinary.bread += units;
        more.bread += bought - units;
        let savings = split.poorer.holding(kept, comptime!(HOUSEHOLD_CASH.shape));
        self.admit(cash, &savings, &ordinary);
        if extra > 0 {
            let rest = split
                .richer
                .holding(left - kept, comptime!(HOUSEHOLD_CASH.shape));
            self.admit(cash, &rest, &more);
        }
    }
}

#[cube]
pub(super) fn eat(purse: &mut PurseRow, living: u32, stock: u64, wanted: u64) -> u64 {
    let mut held = 0u64;
    let mut members = 0u32;
    for rank in 0..comptime!(BANDS) {
        let at = At::<Band>::new(rank);
        held += native(purse.bread(at));
        members += purse.people(at);
    }
    let mut meals = Adjustment::new(held, stock, members);
    let mut served = 0u64;
    let mut seen = 0u32;
    let mut due = 0u64;
    for rank in 0..comptime!(BANDS) {
        let at = At::<Band>::new(rank);
        let people = purse.people(at);
        let bread = meals.next(native(purse.bread(at)), people);
        seen += people;
        let total = portion(wanted, seen, members);
        let eaten = min(bread, total - due);
        served += eaten;
        purse.set_eaten(at, u32::cast_from(eaten));
        purse.set_bread(at, narrowed(bread - eaten));
        due = total;
    }
    select(living > 0 && members > 0, served, min(stock, wanted))
}

#[derive(CubeType)]
struct Paychecks {
    seat: u32,
    workers: u32,
    remaining: u64,
}

#[cube]
impl Paychecks {
    fn load(&mut self, crew: &CrewView) {
        while self.workers == 0 && self.seat < comptime!(SEATS) {
            let at = At::<Seat>::new(self.seat);
            self.remaining = native(crew.pay(at));
            self.workers = select(self.remaining > 0, crew.hired(at), 0);
            self.seat += 1;
        }
    }

    fn pay(&mut self, workers: u32) -> u64 {
        let paid = min(workers, self.workers);
        let amount = portion(self.remaining, paid, self.workers);
        self.remaining -= amount;
        self.workers -= paid;
        amount
    }
}

#[cube]
pub(super) fn pay(
    purse: &mut PurseRow,
    household: &ActorView,
    cash: &Spread,
    crew: &CrewView,
    received: Ticks,
) {
    let mut paid = 0u32;
    for seat in 0..comptime!(SEATS) {
        let at = At::<Seat>::new(seat);
        paid += select(native(crew.pay(at)) > 0, crew.hired(at), 0);
    }
    let jobs = min(max(paid, 1), cash.members());
    let mut before = Cohorts::aligned(&purse.view(), cash);
    before.balance(household, jobs);
    let mut after = Cohorts::empty();
    let mut settled = Spread::empty(comptime!(HOUSEHOLD_CASH));
    let mut checks = Paychecks {
        seat: 0u32,
        workers: 0u32,
        remaining: 0u64,
    };
    let mut outstanding = native(received);
    let mut left = jobs;
    let weight = comptime!(POLICY_SCALE / REVIEW_DAYS);
    for rank in 0..comptime!(BANDS) {
        let mut band = before.get(rank);
        band.income = portion(
            band.income,
            comptime!(POLICY_SCALE) - weight,
            comptime!(POLICY_SCALE),
        );
        let money = cash.band(rank).sample(band.working);
        let mut workers = band.part(band.working);
        workers.working = band.working;
        if band.working < band.people {
            after.admit(&mut settled, &money.richer, &band.without(&workers));
        }
        let mut earnings = money.poorer;
        while workers.people > 0 {
            checks.load(crew);
            let count = min(workers.people, max(checks.workers, 1));
            let mut paid = workers.part(count);
            let wages = checks.pay(count);
            left -= count;
            let amount = select(left == 0, outstanding, min(wages, outstanding));
            outstanding -= amount;
            let savings = earnings.sample(count);
            let earned = savings.poorer.holding(
                savings.poorer.amount + amount,
                comptime!(HOUSEHOLD_CASH.shape),
            );
            workers = workers.without(&paid);
            paid.income += amount * u64::cast_from(weight);
            after.admit(&mut settled, &earned, &paid);
            earnings = savings.richer;
        }
    }
    store(purse, &settled);
    after.store(purse);
}
