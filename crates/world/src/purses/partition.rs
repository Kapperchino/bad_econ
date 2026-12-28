use super::{
    HOUSEHOLD_CASH, Leavers,
    cohorts::{BANDS, Cohort, Cohorts},
    store, stored,
};
use crate::tables::{ActorRow, Band, PurseRow, PurseView};
use bad_econ_compute::storage::{
    codes::Code,
    words::{narrowed, quotient},
};
use bad_econ_core::{
    groups::{Layer, Parted, Spread},
    table::{At, Reading},
};
use cubecl::prelude::*;

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Departure {
    pub cash: u64,
    pub bread: u64,
    pub coal: u64,
    pub wood: u64,
    pub income: u64,
    pub arrears: u64,
    pub working: u32,
    pub hungry: u32,
    pub cold: u32,
}

#[cube]
impl Departure {
    pub fn empty() -> Departure {
        Departure {
            cash: 0u64,
            bread: 0u64,
            coal: 0u64,
            wood: 0u64,
            income: 0u64,
            arrears: 0u64,
            working: 0u32,
            hungry: 0u32,
            cold: 0u32,
        }
    }

    fn add(&mut self, money: &Layer, band: &Cohort) {
        self.cash += money.amount;
        self.bread += band.bread;
        self.coal += band.coal;
        self.wood += band.wood;
        self.income += band.income;
        self.arrears += band.arrears;
        self.working += band.working;
        self.hungry += band.hunger.people;
        self.cold += band.cold.people;
    }
}

#[derive(CubeType)]
struct Selection {
    leavers: Code<Leavers>,
    wanted: u32,
    people: u32,
    idle: u32,
    seen: u32,
    jobless: u32,
    taken: u32,
    lot: u32,
}

#[cube]
fn sample(count: u32, seen: u32, people: u32, lot: u32) -> u32 {
    let start = u32::mul_hi(lot, max(people, 1));
    u32::cast_from(quotient(
        u64::cast_from(count) * u64::cast_from(seen) + u64::cast_from(start),
        u64::cast_from(max(people, 1)),
    ))
}

#[cube]
impl Selection {
    fn new(leavers: Code<Leavers>, wanted: u32, people: u32, jobs: u32, lot: u32) -> Selection {
        Selection {
            leavers,
            wanted,
            people,
            idle: people - min(people, jobs),
            seen: 0u32,
            jobless: 0u32,
            taken: 0u32,
            lot,
        }
    }

    fn next(&mut self, band: &Cohort) -> u32 {
        self.seen += band.people;
        self.jobless += band.people - band.working;
        let mut due = sample(self.wanted, self.seen, self.people, self.lot);
        if self.leavers.is(Leavers::Poorest) {
            due = min(self.wanted, self.seen);
        }
        if self.leavers.is(Leavers::Wealthiest) {
            let staying = self.people - min(self.wanted, self.people);
            due = self.seen - min(self.seen, staying);
        }
        if self.leavers.is(Leavers::Jobless) {
            let idle = min(self.idle, self.wanted);
            due = sample(idle, self.jobless, self.idle, self.lot)
                + sample(
                    self.wanted - idle,
                    self.seen - self.jobless,
                    self.people - self.idle,
                    self.lot,
                );
        }
        let members = due - self.taken;
        self.taken = due;
        members
    }

    fn money(&self, cash: &Layer, count: u32) -> Parted {
        let mut split = cash.sample(count);
        if self.leavers.is(Leavers::Poorest) && count > 0 && count < cash.members {
            let poor = cash.poorest(count, comptime!(HOUSEHOLD_CASH.shape));
            split.poorer = poor.poorer;
            split.richer = poor.richer;
        }
        if self.leavers.is(Leavers::Wealthiest) && count > 0 && count < cash.members {
            let part = cash.poorest(cash.members - count, comptime!(HOUSEHOLD_CASH.shape));
            split.poorer = part.richer;
            split.richer = part.poorer;
        }
        split
    }

    fn holdings(&self, band: &Cohort, count: u32) -> Cohort {
        let mut moving = band.part(count);
        if self.leavers.is(Leavers::Jobless) {
            moving.working = count - min(count, band.people - band.working);
            moving.income = select(band.working > 0 && moving.working == 0, 0u64, moving.income);
        }
        moving
    }
}

#[cube]
pub(super) fn preview(
    purse: &PurseView<Reading>,
    count: u32,
    leavers: Code<Leavers>,
    lot: u32,
) -> Departure {
    let cash = stored(purse);
    let mut jobs = 0u32;
    for rank in 0..comptime!(BANDS) {
        jobs += purse.working(At::<Band>::new(rank));
    }
    let mut selection = Selection::new(leavers, count, cash.members(), jobs, lot);
    let mut moving = Departure::empty();
    for rank in 0..comptime!(BANDS) {
        let band = Cohort::at(purse, rank);
        let taking = selection.next(&band);
        let money = selection.money(&cash.band(rank), taking);
        moving.add(&money.poorer, &selection.holdings(&band, taking));
    }
    moving
}

#[cube]
fn exposures(row: &mut ActorRow, bands: &Cohorts) {
    let total = bands.total();
    row.set_cohort_famine_exposure(narrowed(u64::cast_from(total.hunger.mean(total.people))));
    row.set_cohort_cold_exposure(narrowed(u64::cast_from(total.cold.mean(total.people))));
}

#[cube]
pub(super) fn transfer(
    giver: &mut ActorRow,
    host: &mut ActorRow,
    source: &mut PurseRow,
    destination: &mut PurseRow,
    count: u32,
    leavers: Code<Leavers>,
    lot: u32,
) -> Departure {
    let cash = stored(&source.view());
    let mut joined = stored(&destination.view());
    let mut arrivals = Cohorts::aligned(&destination.view(), &joined);
    let mut left = Spread::empty(comptime!(HOUSEHOLD_CASH));
    let mut staying = Cohorts::empty();
    let mut moving = Departure::empty();
    let mut jobs = 0u32;
    for rank in 0..comptime!(BANDS) {
        jobs += source.working(At::<Band>::new(rank));
    }
    let mut selection = Selection::new(leavers, count, cash.members(), jobs, lot);
    for rank in 0..comptime!(BANDS) {
        let band = Cohort::at(&source.view(), rank);
        let taking = selection.next(&band);
        let money = selection.money(&cash.band(rank), taking);
        let part = selection.holdings(&band, taking);
        moving.add(&money.poorer, &part);
        if taking > 0 {
            arrivals.admit(&mut joined, &money.poorer, &part);
        }
        if taking < band.people {
            staying.admit(&mut left, &money.richer, &band.without(&part));
        }
    }
    exposures(giver, &staying);
    exposures(host, &arrivals);
    store(source, &left);
    store(destination, &joined);
    staying.store(source);
    arrivals.store(destination);
    moving
}
