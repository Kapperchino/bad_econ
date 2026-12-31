use super::{Budget, HOUSEHOLD_CASH, mix, store, stored};
use crate::{
    hardship::{COLD, HUNGER, Ordeal, Strain},
    kinds::good_word,
    policy::{POLICY_SCALE, REVIEW_DAYS},
    stock::each_good,
    tables::{ActorView, Band, CrewView, PurseRow, PurseView, Seat, purse},
};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::words::{
    Ticks, divide, narrowed, native, quotient, quotient_up, ratio, times32,
};
use bad_econ_core::{
    groups::{Layer, Split, Spread},
    table::{At, Reading, Reads},
};
use bad_econ_domain::{Good, HOUSEHOLD_BANDS, TRIALS};

pub(super) const BANDS: u32 = HOUSEHOLD_BANDS as u32;

#[value(mutable)]
#[derive(Clone, Copy)]
pub(super) struct Cohort {
    pub people: u32,
    pub working: u32,
    pub eaten: u32,
    pub warmed: u32,
    pub bread: u64,
    pub coal: u64,
    pub wood: u64,
    pub income: u64,
    pub arrears: u64,
    pub hunger: Ordeal,
    pub cold: Ordeal,
}

#[calculation]
pub(super) fn portion(amount: u64, part: u32, whole: u32) -> u64 {
    native(ratio(narrowed(amount), min(part, whole), max(whole, 1)).value)
}

#[calculation]
fn people_share(amount: u32, part: u32, whole: u32) -> u32 {
    native(divide(times32(amount, min(part, whole)), max(whole, 1))) as u32
}

#[calculation]
fn trial(rank: u32, kind: u32) -> u32 {
    rank * const { TRIALS as u32 } + kind
}

#[calculation]
fn distance(a: f32, b: f32) -> f32 {
    let gap = a - b;
    gap * gap
}

#[calculation]
fn level<T: Numeric>(amount: u64, members: f32) -> f32 {
    (1.0f32 + amount as T as f32 / members).ln()
}

#[value(mutable)]
struct LivingStandards {
    members: f32,
    cash: f32,
    working: f32,
    bread: f32,
    coal: f32,
    wood: f32,
    income: f32,
    arrears: f32,
    hunger: f32,
    cold: f32,
}

#[calculation]
impl LivingStandards {
    fn of(band: &Cohort, money: &Layer) -> LivingStandards {
        let amounts =
            money.amount | band.bread | band.coal | band.wood | band.income | band.arrears;
        if amounts <= (const { u32::MAX } as u64) {
            Self::measure::<u32>(band, money)
        } else {
            Self::measure::<u64>(band, money)
        }
    }

    fn measure<T: Numeric>(band: &Cohort, money: &Layer) -> LivingStandards {
        let members = band.people as f32;
        LivingStandards {
            members,
            cash: level::<T>(money.amount, members),
            working: (band.working as f32) / members,
            bread: level::<T>(band.bread, members),
            coal: level::<T>(band.coal, members),
            wood: level::<T>(band.wood, members),
            income: level::<T>(band.income, members),
            arrears: level::<T>(band.arrears, members),
            hunger: (band.hunger.people as f32) / members,
            cold: (band.cold.people as f32) / members,
        }
    }

    fn loss(&self, other: &LivingStandards) -> f32 {
        let apart = distance(self.cash, other.cash)
            + distance(self.working, other.working)
            + distance(self.bread, other.bread)
            + distance(self.coal, other.coal)
            + distance(self.wood, other.wood)
            + distance(self.income, other.income)
            + distance(self.arrears, other.arrears)
            + distance(self.hunger, other.hunger)
            + distance(self.cold, other.cold);
        apart * self.members * other.members / (self.members + other.members)
    }
}

#[calculation]
impl Cohort {
    pub fn empty() -> Cohort {
        Cohort {
            people: 0u32,
            working: 0u32,
            eaten: 0u32,
            warmed: 0u32,
            bread: 0u64,
            coal: 0u64,
            wood: 0u64,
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
            + Reads<purse::warmed>
            + Reads<purse::bread>
            + Reads<purse::coal>
            + Reads<purse::wood>
            + Reads<purse::income>
            + Reads<purse::arrears>
            + Reads<purse::sufferers>
            + Reads<purse::suffered>
            + Reads<purse::squared>
            + 'static,
    {
        let at = At::<Band>::new(rank);
        Cohort {
            people: purse.people[at],
            working: purse.working[at],
            eaten: purse.eaten[at],
            warmed: purse.warmed[at],
            bread: native(purse.bread[at]),
            coal: native(purse.coal[at]),
            wood: native(purse.wood[at]),
            income: native(purse.income[at]),
            arrears: native(purse.arrears[at]),
            hunger: Ordeal::at(purse, trial(rank, const { HUNGER })),
            cold: Ordeal::at(purse, trial(rank, const { COLD })),
        }
    }

    pub fn store(&self, purse: &mut PurseRow, rank: u32) {
        let at = At::<Band>::new(rank);
        purse.people[at] = self.people;
        purse.working[at] = self.working;
        purse.eaten[at] = self.eaten;
        purse.warmed[at] = self.warmed;
        purse.bread[at] = narrowed(self.bread);
        purse.coal[at] = narrowed(self.coal);
        purse.wood[at] = narrowed(self.wood);
        purse.income[at] = narrowed(self.income);
        purse.arrears[at] = narrowed(self.arrears);
        self.hunger.settle(purse, trial(rank, const { HUNGER }));
        self.cold.settle(purse, trial(rank, const { COLD }));
    }

    fn receive(&mut self, good: u32, units: u64) {
        self.bread += select(good == good_word(Good::Bread), units, 0u64);
        self.coal += select(good == good_word(Good::Coal), units, 0u64);
        self.wood += select(good == good_word(Good::Wood), units, 0u64);
    }

    pub fn joined(&self, other: &Cohort) -> Cohort {
        Cohort {
            people: self.people + other.people,
            working: self.working + other.working,
            eaten: self.eaten + other.eaten,
            warmed: self.warmed + other.warmed,
            bread: self.bread + other.bread,
            coal: self.coal + other.coal,
            wood: self.wood + other.wood,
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
            warmed: self.warmed - other.warmed,
            bread: self.bread - other.bread,
            coal: self.coal - other.coal,
            wood: self.wood - other.wood,
            income: self.income - other.income,
            arrears: self.arrears - other.arrears,
            hunger: self.hunger.without(&other.hunger),
            cold: self.cold.without(&other.cold),
        }
    }

    pub fn part(&self, people: u32) -> Cohort {
        match people {
            0 => Cohort::empty(),
            _ => {
                if people == self.people {
                    self.clone()
                } else {
                    self.proportional(people)
                }
            }
        }
    }

    fn proportional(&self, people: u32) -> Cohort {
        Cohort {
            people,
            working: people_share(self.working, people, self.people),
            eaten: people_share(self.eaten, people, self.people),
            warmed: people_share(self.warmed, people, self.people),
            bread: portion(self.bread, people, self.people),
            coal: portion(self.coal, people, self.people),
            wood: portion(self.wood, people, self.people),
            income: portion(self.income, people, self.people),
            arrears: portion(self.arrears, people, self.people),
            hunger: self.hunger.part(people, self.people),
            cold: self.cold.part(people, self.people),
        }
    }
}

#[value]
pub(super) struct Cohorts {
    people: Scratch<u32>,
    working: Scratch<u32>,
    eaten: Scratch<u32>,
    warmed: Scratch<u32>,
    bread: Scratch<u64>,
    coal: Scratch<u64>,
    wood: Scratch<u64>,
    income: Scratch<u64>,
    arrears: Scratch<u64>,
    affected: Scratch<u32>,
    days: Scratch<u64>,
    squares: Scratch<u64>,
}

#[calculation]
impl Cohorts {
    pub fn empty() -> Cohorts {
        Cohorts {
            people: Scratch::<u32>::new(const { HOUSEHOLD_BANDS + 1 }),
            working: Scratch::<u32>::new(const { HOUSEHOLD_BANDS + 1 }),
            eaten: Scratch::<u32>::new(const { HOUSEHOLD_BANDS + 1 }),
            warmed: Scratch::<u32>::new(const { HOUSEHOLD_BANDS + 1 }),
            bread: Scratch::<u64>::new(const { HOUSEHOLD_BANDS + 1 }),
            coal: Scratch::<u64>::new(const { HOUSEHOLD_BANDS + 1 }),
            wood: Scratch::<u64>::new(const { HOUSEHOLD_BANDS + 1 }),
            income: Scratch::<u64>::new(const { HOUSEHOLD_BANDS + 1 }),
            arrears: Scratch::<u64>::new(const { HOUSEHOLD_BANDS + 1 }),
            affected: Scratch::<u32>::new(const { (HOUSEHOLD_BANDS + 1) * TRIALS }),
            days: Scratch::<u64>::new(const { (HOUSEHOLD_BANDS + 1) * TRIALS }),
            squares: Scratch::<u64>::new(const { (HOUSEHOLD_BANDS + 1) * TRIALS }),
        }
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
            warmed: self.warmed[rank as usize],
            bread: self.bread[rank as usize],
            coal: self.coal[rank as usize],
            wood: self.wood[rank as usize],
            income: self.income[rank as usize],
            arrears: self.arrears[rank as usize],
            hunger: self.ordeal(trial(rank, const { HUNGER })),
            cold: self.ordeal(trial(rank, const { COLD })),
        }
    }

    pub fn set(&mut self, rank: u32, cohort: &Cohort) {
        self.people[rank as usize] = cohort.people;
        self.working[rank as usize] = cohort.working;
        self.eaten[rank as usize] = cohort.eaten;
        self.warmed[rank as usize] = cohort.warmed;
        self.bread[rank as usize] = cohort.bread;
        self.coal[rank as usize] = cohort.coal;
        self.wood[rank as usize] = cohort.wood;
        self.income[rank as usize] = cohort.income;
        self.arrears[rank as usize] = cohort.arrears;
        self.record(trial(rank, const { HUNGER }), &cohort.hunger);
        self.record(trial(rank, const { COLD }), &cohort.cold);
    }

    pub fn admit(&mut self, cash: &mut Spread, layer: &Layer, cohort: &Cohort) {
        let at = cash.insert(layer);
        if at == 0 {
            let both = self.get(0u32).joined(cohort);
            self.set(0u32, &both);
        } else {
            let mut dest = cash.bands() - 1;
            while dest > at {
                let previous = self.get(dest - 1);
                self.set(dest, &previous);
                dest -= 1;
            }
            self.set(at, cohort);
        }
        if cash.overfull() {
            let mut joined = 1u32;
            let mut least = const { f32::MAX };
            let mut previous = LivingStandards::of(&self.get(1), &cash.layer(0));
            for rank in 1..const { BANDS } {
                let next = LivingStandards::of(&self.get(rank + 1), &cash.layer(rank));
                let cost = previous.loss(&next);
                previous = next;
                joined = select(cost < least, rank, joined);
                least = min(least, cost);
            }
            cash.combine(joined - 1);
            let both = self.get(joined).joined(&self.get(joined + 1));
            self.set(joined, &both);
            for dest in joined + 1..const { BANDS } {
                let next = self.get(dest + 1);
                self.set(dest, &next);
            }
        }
    }

    pub fn total(&self) -> Cohort {
        let mut total = Cohort::empty();
        for rank in 0..const { BANDS } {
            total = total.joined(&self.get(rank));
        }
        total
    }

    pub fn store(&self, purse: &mut PurseRow) {
        for rank in 0..const { BANDS } {
            self.get(rank).store(purse, rank);
        }
    }

    pub(super) fn settle(&self, purse: &mut PurseRow, cash: &Spread) {
        store(purse, cash);
        for rank in const { 0..const { BANDS } } {
            self.get(rank).store(purse, rank);
        }
    }

    pub fn aligned(purse: &PurseView, cash: &Spread) -> Cohorts {
        let mut bands = Cohorts::empty();
        let mut rank = 0u32;
        let mut held = Cohort::empty();
        for source in 0..const { BANDS } {
            let mut remaining = Cohort::at(purse, source);
            while remaining.people > 0 && rank < const { BANDS } {
                let wanted = cash.band(rank).members - held.people;
                let take = min(remaining.people, wanted);
                let part = remaining.part(take);
                held = held.joined(&part);
                remaining = remaining.without(&part);
                if take == wanted {
                    bands.set(rank, &held);
                    rank += 1;
                    held = Cohort::empty();
                }
            }
        }
        for next in rank..const { BANDS } {
            held.people = cash.band(next).members;
            bands.set(next, &held);
            held = Cohort::empty();
        }
        bands
    }

    pub fn balance(&mut self, household: &ActorView, jobs: u32) {
        let total = self.total();
        let bread = native(household.inventory[each_good(good_word(Good::Bread))]);
        let coal = native(household.inventory[each_good(good_word(Good::Coal))]);
        let wood = native(household.inventory[each_good(good_word(Good::Wood))]);
        let income = native(household.income_forecast);
        let arrears = native(household.rent_arrears);
        let jobs = min(jobs, total.people);
        let mut workers = Adjustment::new(
            total.working as u64,
            jobs as u64,
            total.people - total.working,
        );
        let mut meals = Adjustment::new(total.bread, bread, total.people);
        let mut coal = Adjustment::new(total.coal, coal, total.people);
        let mut wood = Adjustment::new(total.wood, wood, total.people);
        let mut wages = Adjustment::new(total.income, income, select(jobs > 0, jobs, total.people));
        let mut rent = Adjustment::new(
            total.arrears,
            arrears,
            select(jobs < total.people, total.people - jobs, total.people),
        );
        for rank in 0..const { BANDS } {
            let mut band = self.get(rank);
            band.working = workers.next(band.working as u64, band.people - band.working) as u32;
            band.income = wages.next(band.income, select(jobs > 0, band.working, band.people));
            band.bread = meals.next(band.bread, band.people);
            band.coal = coal.next(band.coal, band.people);
            band.wood = wood.next(band.wood, band.people);
            band.arrears = rent.next(
                band.arrears,
                select(jobs < total.people, band.people - band.working, band.people),
            );
            self.set(rank, &band);
        }
    }
}

#[value]
pub(super) struct Adjustment {
    change: Split,
    adding: bool,
}

#[calculation]
impl Adjustment {
    pub(super) fn new(before: u64, after: u64, weights: u32) -> Adjustment {
        let adding = after >= before;
        let change = max(before, after) - min(before, after);
        let whole = select(adding, weights as u64, before);
        Adjustment {
            change: Split::new(narrowed(change), narrowed(whole)),
            adding,
        }
    }

    pub(super) fn next(&mut self, amount: u64, weight: u32) -> u64 {
        let share = select(self.adding, weight as u64, amount);
        let part = native(self.change.next(narrowed(share)));
        select(self.adding, amount + part, amount - part)
    }
}

#[calculation]
pub(super) fn store_aligned(purse: &mut PurseRow, cash: &Spread) {
    let mut changed = false;
    for rank in 0..const { BANDS } {
        changed = changed || purse.people[At::<Band>::new(rank)] != cash.band(rank).members;
    }
    if changed {
        let bands = Cohorts::aligned(&purse.view(), cash);
        bands.store(purse);
    }
    store(purse, cash);
}

#[calculation]
pub(super) fn exposure(
    purse: &mut PurseRow,
    need: u32,
    received: u32,
    recovery: u32,
    seed: u32,
    #[fixed] kind: u32,
) -> Ordeal {
    let mut living = 0u32;
    let mut recorded = 0u32;
    for rank in 0..const { BANDS } {
        let slot = At::<Band>::new(rank);
        living += purse.people[slot];
        recorded += select(
            const { kind == HUNGER },
            purse.eaten[slot],
            purse.warmed[slot],
        );
    }
    let mut supply = Adjustment::new(recorded as u64, received as u64, living);
    let mut total = Ordeal::none();
    let mut seen = 0u32;
    let mut due = 0u32;
    for rank in 0..const { BANDS } {
        let slot = At::<Band>::new(rank);
        let people = purse.people[slot];
        seen += people;
        let required = portion(need as u64, seen, living) as u32;
        let served = supply.next(
            select(
                const { kind == HUNGER },
                purse.eaten[slot],
                purse.warmed[slot],
            ) as u64,
            people,
        ) as u32;
        let strain = Strain::shortage(people, required - due, served, recovery);
        let strain = if const { kind == HUNGER } {
            strain.hunger()
        } else {
            strain
        };
        let at = trial(rank, const { kind });
        let ordeal = Ordeal::at(&purse.view(), at).endured(&strain, people, mix(seed ^ at));
        ordeal.settle(purse, at);
        total = total.joined(&ordeal);
        due = required;
    }
    total
}

#[calculation]
pub(super) fn mourn(purse: &mut PurseRow, kind: u32, dead: u32, others: u32, living: u32) {
    let mut lost = dead;
    for rank in 0..const { BANDS } {
        let at = trial(rank, kind);
        let ordeal = Ordeal::at(&purse.view(), at);
        let remaining = ordeal.without(&ordeal.part(others, living));
        let gone = min(remaining.people, lost);
        remaining.bury(gone).settle(purse, at);
        lost -= gone;
    }
}

#[value]
pub struct Restock {
    pub target: Ticks,
    pub cycle: Ticks,
}

#[calculation]
impl Restock {
    fn held<A>(purse: &PurseView<A>, at: At<Band>, good: u32) -> u64
    where
        A: Reads<purse::bread> + Reads<purse::coal> + Reads<purse::wood> + 'static,
    {
        let fuel = 2 * native(purse.coal[at]) + native(purse.wood[at]);
        select(
            good == good_word(Good::Bread),
            native(purse.bread[at]),
            fuel,
        )
    }

    pub(super) fn units(good: u32, missing: u64, members: u32) -> u64 {
        let mut units = missing;
        if good == good_word(Good::Coal) {
            let homes = max(members, 1) as u64;
            let pairs = quotient(missing, 2 * homes) * homes;
            units = pairs + min(missing - 2 * pairs, homes);
        }
        units
    }

    fn wanted(&self, held: u64, first: u32, past: u32, people: u32) -> u64 {
        let target = native(self.target);
        let cycle = native(self.cycle);
        let wants = portion(target, past, people) - portion(target, first, people);
        let threshold = portion(cycle, past, people) - portion(cycle, first, people);
        let missing = wants - min(wants, held);
        select(held == 0 || missing > threshold, missing, 0u64)
    }

    pub(super) fn order(
        &self,
        purse: &PurseView<Reading>,
        good: u32,
        held: u64,
        price: u32,
        lot: u32,
    ) -> Budget {
        let cash = stored(purse);
        let mut people = 0u32;
        let mut stock = 0u64;
        for rank in 0..const { BANDS } {
            let at = At::<Band>::new(rank);
            people += purse.people[at];
            stock += Self::held(purse, at, good);
        }
        let mut stock = Adjustment::new(stock, held, people);
        let mut seen = 0u32;
        let mut missing = 0u64;
        let mut eligible = 0u64;
        let mut power = 0u64;
        for rank in 0..const { BANDS } {
            let at = At::<Band>::new(rank);
            let members = purse.people[at];
            let owned = stock.next(Self::held(purse, at, good), members);
            let short = Self::units(
                good,
                self.wanted(owned, seen, seen + members, people),
                members,
            );
            seen += members;
            missing += short;
            let money = cash.band(rank);
            if short > 0 && money.amount > 0 {
                let unit = price as u64;
                let bill = short * unit;
                let margin = min(bill >> const { super::PRICE_DRIFT }, u64::MAX - bill);
                let cap = bill + margin;
                let each = quotient_up(cap, max(money.members, 1) as u64);
                let able = money.affordable(
                    max(each, unit),
                    unit,
                    lot + rank,
                    const { HOUSEHOLD_CASH.shape },
                );
                let available = select(price > 0, min(cap, able), money.amount);
                eligible += select(available >= unit, short, 0u64);
                power += available;
            }
        }
        let requested = select(price > 0 && power > 0, eligible, missing);
        Budget {
            units: narrowed(select(
                people > 1,
                requested,
                Self::units(good, self.wanted(held, 0, 1, 1), 1),
            )),
            power: narrowed(select(people > 1, power, u64::MAX)),
        }
    }

    pub(super) fn deliver(
        &self,
        purse: &mut PurseRow,
        cash: &Spread,
        good: u32,
        units: u32,
        price: u64,
        lot: u32,
    ) {
        let people = cash.members();
        let mut claims = Scratch::<u64>::new(const { HOUSEHOLD_BANDS });
        let mut payable = 0u64;
        let mut seen = 0u32;
        for rank in 0..cash.bands() {
            let money = cash.band(rank);
            let at = At::<Band>::new(rank);
            let held = Self::held(&purse.view(), at, good);
            let wanted = Self::units(
                good,
                self.wanted(held, seen, seen + money.members, people),
                money.members,
            );
            seen += money.members;
            let mut willing = 0u64;
            if wanted > 0 && money.amount >= price {
                let spendable =
                    money.spendable(price, mix(lot + rank), const { HOUSEHOLD_CASH.shape });
                willing = min(wanted, quotient(spendable, max(price, 1u64)));
            }
            claims[rank as usize] = willing;
            payable += willing;
        }
        let whole = select(payable > 0, payable, people as u64);
        let mut shares = Split::new(narrowed(units as u64), narrowed(whole));
        let mut settled = Spread::empty(const { HOUSEHOLD_CASH });
        let mut buyers = Cohorts::empty();
        for rank in 0..cash.bands() {
            let money = cash.band(rank);
            if money.members > 0 {
                let band = Cohort::at(&purse.view(), rank);
                let weight = select(payable > 0, claims[rank as usize], money.members as u64);
                let bought = native(shares.next(narrowed(weight))) as u32;
                let mut paying = money;
                let mut receiving = band;
                if payable > 0 && bought > 0 {
                    let split = money.part(price, mix(lot + rank), const { HOUSEHOLD_CASH.shape });
                    let waiting = band.part(split.poorer.members);
                    buyers.admit(&mut settled, &split.poorer, &waiting);
                    paying = split.richer;
                    receiving = band.without(&waiting);
                }
                buyers.restock(&mut settled, &paying, &receiving, good, bought, price);
            }
        }
        buyers.settle(purse, &settled);
    }
}

#[calculation]
impl Cohorts {
    pub(super) fn restock(
        &mut self,
        cash: &mut Spread,
        money: &Layer,
        band: &Cohort,
        good: u32,
        bought: u32,
        price: u64,
    ) {
        let each = bought / max(money.members, 1);
        let extra = bought - each * money.members;
        let bought = bought as u64;
        let regular = money.members - extra;
        let split = money.sample(regular);
        let mut ordinary = band.part(regular);
        if good == good_word(Good::Bread) && extra > 0 {
            let per_person = quotient(band.bread, money.members as u64);
            let remainder = band.bread - per_person * (money.members as u64);
            let fewer = regular as u64;
            ordinary.bread = per_person * fewer + min(remainder, fewer);
        }
        let mut more = band.without(&ordinary);
        let left = money.amount - min(money.amount, bought * price);
        let units = (each * regular) as u64;
        let due = min(split.poorer.amount, units * price);
        let kept = min(split.poorer.amount - due, left);
        ordinary.receive(good, units);
        more.receive(good, bought - units);
        let groups = 1u32 + ((extra > 0) as u32);
        let mut saving = split.poorer;
        let mut amount = kept;
        for _ in 0..groups {
            let savings = saving.holding(amount, const { HOUSEHOLD_CASH.shape });
            self.admit(cash, &savings, &ordinary);
            ordinary = more;
            saving = split.richer;
            amount = left - kept;
        }
    }
}

#[value]
pub struct Meals {
    pub desired: u64,
    pub nutrition: u64,
    pub days: u32,
}

#[calculation]
impl Meals {
    pub fn served(&self, bread: u64) -> u64 {
        let buffer = self.nutrition * ((max(self.days, 1) - 1) as u64);
        let available = max(self.nutrition, bread - min(bread, buffer));
        min(min(self.desired, available), bread)
    }

    fn between(&self, first: u32, past: u32, members: u32) -> Meals {
        let extra = self.desired - min(self.desired, self.nutrition);
        let basic = min(self.desired, self.nutrition);
        let need = portion(basic, past, members) - portion(basic, first, members);
        let reserve =
            portion(self.nutrition, past, members) - portion(self.nutrition, first, members);
        Meals {
            desired: need + portion(extra, past, members) - portion(extra, first, members),
            nutrition: reserve,
            days: self.days,
        }
    }

    pub(super) fn eat(&self, purse: &mut PurseRow, stock: u64) -> u64 {
        let mut held = 0u64;
        let mut members = 0u32;
        for rank in 0..const { BANDS } {
            let at = At::<Band>::new(rank);
            held += native(purse.bread[at]);
            members += purse.people[at];
        }
        let mut meals = Adjustment::new(held, stock, members);
        let mut served = 0u64;
        let mut seen = 0u32;
        for rank in 0..const { BANDS } {
            let at = At::<Band>::new(rank);
            let people = purse.people[at];
            let bread = meals.next(native(purse.bread[at]), people);
            let ration = self.between(seen, seen + people, members);
            let eaten = ration.served(bread);
            served += eaten;
            purse.eaten[at] = eaten as u32;
            purse.bread[at] = narrowed(bread - eaten);
            seen += people;
        }
        select(members > 0, served, self.served(stock))
    }
}

#[value]
struct Paychecks {
    limit: u32,
    seat: u32,
    workers: u32,
    remaining: u64,
}

#[calculation]
impl Paychecks {
    fn load(&mut self, crew: &CrewView) {
        while self.workers == 0 && self.seat < self.limit {
            let at = At::<Seat>::new(self.seat);
            self.remaining = native(crew.pay[at]);
            self.workers = select(self.remaining > 0, crew.hired[at], 0);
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

#[calculation]
pub(super) fn pay(
    purse: &mut PurseRow,
    household: &ActorView,
    cash: &Spread,
    crew: &CrewView,
    received: Ticks,
) {
    let limit = crew.seats();
    let mut paid = 0u32;
    for seat in 0..limit {
        let at = At::<Seat>::new(seat);
        paid += select(native(crew.pay[at]) > 0, crew.hired[at], 0);
    }
    let jobs = min(max(paid, 1), cash.members());
    let mut before = Cohorts::aligned(&purse.view(), cash);
    before.balance(household, jobs);
    let mut after = Cohorts::empty();
    let mut settled = Spread::empty(const { HOUSEHOLD_CASH });
    let mut checks = Paychecks {
        limit,
        seat: 0u32,
        workers: 0u32,
        remaining: 0u64,
    };
    let mut outstanding = native(received);
    let mut left = jobs;
    let weight = const { POLICY_SCALE / REVIEW_DAYS };
    for rank in 0..const { BANDS } {
        let mut band = before.get(rank);
        band.income = portion(
            band.income,
            const { POLICY_SCALE } - weight,
            const { POLICY_SCALE },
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
                const { HOUSEHOLD_CASH.shape },
            );
            workers = workers.without(&paid);
            paid.income += amount * (weight as u64);
            after.admit(&mut settled, &earned, &paid);
            earnings = savings.richer;
        }
    }
    after.settle(purse, &settled);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        purses::{Means, SavingsPlan, Wallets, history, restore},
        tables::{Actor, ActorRow, Purse},
    };
    use anyhow::Result;
    use bad_econ_core::{
        model,
        table::TableName,
        world::{Rewound, Version, World, WorldBuilder},
    };
    use bad_econ_core::{storage::words::ticks, testing::device};
    use bad_econ_domain::PURSE_WORDS;

    #[model]
    fn crowd(purse: &mut Purse) {
        let mut cash = Spread::empty(const { HOUSEHOLD_CASH });
        let mut bands = Cohorts::empty();
        for rank in 0..const { BANDS } {
            let mut band = Cohort::empty();
            band.people = 1;
            let days = min(rank, const { BANDS - 2 }) + 1;
            band.hunger.people = 1;
            band.hunger.days = (days * POLICY_SCALE) as u64;
            band.income = (1u64 << 33u64) + (purse.id().row() as u64);
            band.bread = days as u64;
            let layer = Layer::alike(1, 100u64);
            bands.admit(&mut cash, &layer, &band);
        }
        store(&mut purse, &cash);
        bands.store(&mut purse);
    }

    #[model]
    fn empty_wallet(purse: &mut Purse) {
        store(&mut purse, &Spread::empty(const { HOUSEHOLD_CASH }));
        Cohorts::empty().store(&mut purse);
    }

    fn households(rows: usize) -> Result<World> {
        let mut builder = WorldBuilder::default();
        builder
            .extent("ring", 1)
            .extent("rail blocks", 0)
            .extent("brokerages", 0)
            .table::<Actor>()
            .rows::<Actor>(rows + 1);
        builder.table::<Purse>().rows::<Purse>(rows);
        builder.build(device(64)?, 42)
    }

    const QUOTES: usize = 512;

    #[model]
    fn compare_merge_scores(row: &mut Actor) {
        let id = row.id().row();
        let value = mix(id) as u64;
        let high = 1u64 << 32u64;
        let field = id % 8;
        let mut band = Cohort::empty();
        band.people = 1 + id % 73;
        band.bread = value + select(field == 1, high, 0u64);
        band.coal = value + select(field == 2, high, 0u64);
        band.wood = value + select(field == 3, high, 0u64);
        band.income = value + select(field == 4, high, 0u64);
        band.arrears = value + select(field == 5, high, 0u64);
        let cash = select(field == 6, high, high - 1);
        let money = Layer::alike(band.people, cash);
        let measured = LivingStandards::of(&band, &money);
        let reference = LivingStandards::measure::<u64>(&band, &money);
        row.shortage = ticks((measured.loss(&reference) != 0.0f32) as u32, 0);
    }

    #[test]
    fn merge_scores_match_wide_amounts_across_the_word_boundary_on_gpu() -> Result<()> {
        let world = households(511)?;
        world.play().run(compare_merge_scores);
        world.check()?;
        let rows = world.read::<Actor>()?;
        for row in 0..rows.cells.rows {
            assert_eq!(rows.shortage(row), 0, "merge score mismatch at row {row}");
        }
        Ok(())
    }

    #[calculation]
    fn savings_plan(id: u32) -> SavingsPlan {
        SavingsPlan {
            stock: ticks(id % 64, 0),
            target: ticks(28, 0),
            goal: ticks(id % 73, 0),
        }
    }

    #[model]
    fn compare_savings_quotes(row: &mut Actor, means: Means) {
        let id = row.id().row();
        if id < const { QUOTES as u32 } {
            let plan = savings_plan(id);
            let initial = means.stocked_savers(&means.look(&row.view()), &plan, 1);
            let draw = mix(id + 2);
            let fortune = means.glance(&row.view(), draw);
            let price = 1 + mix(id + 1) % 180;
            row.time = ticks(draw, 0);
            row.food_price = ticks(price, 0);
            let direct = means.stocked_savers(&fortune, &plan, price as u64);
            let cached = fortune.price_savings(initial.stocked_bands, plan.goal, price);
            let matches = direct.members == cached.members
                && native(direct.spare) == native(cached.spare)
                && native(direct.units) == native(cached.units);
            row.shortage = ticks((!matches) as u32, 0);
            row.due = direct.spare;
            row.price_quote = direct.units;
        }
    }

    #[model]
    fn recheck_savings(row: &mut Actor, wallets: Wallets) {
        let id = row.id().row();
        if id < const { QUOTES as u32 } {
            let draw = native(row.time) as u32;
            let units = wallets.savings_drawn(id, &savings_plan(id), native(row.food_price), draw);
            row.time = units;
        }
    }

    #[test]
    fn savings_quotes_reuse_food_reserves_with_new_prices_and_draws_on_gpu() -> Result<()> {
        let mut world = households(QUOTES)?;
        world.fill::<Purse>(|purse, row| {
            purse.set_broke(row, 1);
            purse.set_people(row, 0, 1);
            for slot in 0..HOUSEHOLD_BANDS - 1 {
                let members = 1 + slot as u32;
                let bread = 2 * u64::from(members) * ((row >> slot) & 1) as u64;
                purse.set_people(row, slot + 1, members);
                purse.set_bread(row, slot + 1, bread);
                purse.set_members(row, slot, members);
                purse.set_amount(row, slot, 40 * u64::from(members).pow(2));
                purse.set_height(row, slot, (4 + slot as u32) << 16);
            }
        });
        world
            .play()
            .run(compare_savings_quotes)
            .run(recheck_savings);
        world.check()?;
        let quotes = world.read::<Actor>()?;
        for row in 0..QUOTES {
            assert_eq!(quotes.shortage(row), 0, "savings mismatch at row {row}");
            assert_eq!(
                quotes.time(row),
                quotes.price_quote(row),
                "saved draw mismatch at row {row}"
            );
        }
        assert!((0..QUOTES).any(|row| quotes.due(row) > 0));
        assert!((0..QUOTES).any(|row| quotes.due(row) == 0));
        Ok(())
    }

    #[model]
    fn inherit(purse: &mut Purse) {
        purse.bread[At::<Band>::new(const { BANDS - 1 })] = narrowed(1u64 << 35u64);
        purse.working[At::<Band>::new(0)] = 4u32;
    }

    #[test]
    fn dense_households_replay_a_delivery_that_outgrows_one_word_on_gpu() -> Result<()> {
        use crate::purses::purse_plot;
        use bad_econ_core::world::Store;
        use bad_econ_domain::{Economy, Experiment, GroupTarget, Scenario};

        let scenario = Scenario::for_people(
            128_000,
            GroupTarget::at_least_one(1_000),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let rows = scenario.population_rows();
        let device = device(64)?;
        let mut world = World::holding(&device, []);
        world.keep(Store::laid(
            &device,
            Purse::NAME,
            [purse_plot(&scenario, rows)],
        ));
        world.save()?;
        world.play().run(inherit);
        assert!(
            world
                .check()
                .unwrap_err()
                .to_string()
                .contains("ColumnOutgrown")
        );
        assert_eq!(world.rewind()?, Rewound::Roomier);
        let restored = world.read::<Purse>()?;
        assert_eq!(restored.working(0, 0), 0);
        world.play().run(inherit);
        world.check()?;
        let received = world.read::<Purse>()?;
        assert_eq!(received.working(0, 0), 4);
        assert_eq!(received.bread(rows - 1, HOUSEHOLD_BANDS - 1), 1u64 << 35);
        Ok(())
    }

    #[test]
    fn sparse_cohorts_keep_holdings_and_hunger_after_replay_and_restore_on_gpu() -> Result<()> {
        let rows = 512;
        let mut world = households(rows)?;
        assert!(world.table_words(Purse::NAME) < rows * PURSE_WORDS);
        world.save()?;
        world.play().run(crowd);
        assert!(
            world
                .check()
                .unwrap_err()
                .to_string()
                .contains("SeatsExhausted")
        );
        assert_eq!(world.rewind()?, Rewound::Roomier);
        world.play().run(crowd);
        world.check()?;
        let table = world.read::<Purse>()?;
        let last = HOUSEHOLD_BANDS - 1;
        for row in 0..rows {
            assert_eq!(table.people(row, 1), 1);
            assert_eq!(table.people(row, last), 2);
            assert_eq!(table.amount(row, last - 1), 200);
            assert_eq!(table.bread(row, last), 2 * last as u64);
            assert_eq!(table.income(row, last), 2 * ((1u64 << 33) + row as u64));
            assert_eq!(table.sufferers(row, last * TRIALS), 2);
            assert_eq!(
                table.suffered(row, last * TRIALS),
                2 * last as u64 * u64::from(POLICY_SCALE)
            );
        }
        world.save()?;
        let saved = history(&world, Version::Audited)?;
        assert_eq!(saved.len(), (rows + 1) * PURSE_WORDS);
        assert!(saved[rows * PURSE_WORDS..].iter().all(|&word| word == 0));
        let mut restored = households(rows)?;
        restored.fill::<Purse>(|table, row| {
            restore(table, row, &saved[row * PURSE_WORDS..][..PURSE_WORDS])
        });
        assert!(restored.table("Purse::ExtraCohorts").rows <= rows + 64);
        assert_eq!(history(&restored, Version::Live)?, saved);
        restored.check()?;
        restored.play().run(empty_wallet);
        restored.check()?;
        assert_eq!(history(&restored, Version::Live)?, vec![0; saved.len()]);
        Ok(())
    }
}
