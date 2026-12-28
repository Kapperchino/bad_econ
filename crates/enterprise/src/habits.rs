use bad_econ_compute::storage::{layout::LOW_WORD, words::*};
use bad_econ_domain::{Good, codes::WordCode, occupations::Occupation};
use bad_econ_world::{
    POLICY_SCALE,
    kinds::{KernelActorKind, good_word},
    stock::each_good,
    tables::ActorView,
};
use cubecl::prelude::*;

const OUTLOOKS: u32 = 5;
const TURNS: u32 = 3;
const FORTUNE_DAYS: f32 = 100.0;
const WORK: f32 = 16.0;
const UNION: f32 = 16.0;
const FOOD_WORK: u32 = Occupation::ALL.len() as u32;
const DEALING: u32 = FOOD_WORK + 1;
const KINDS_OF_WORK: u32 = DEALING + 1;

const fn work_for(good: Good) -> u32 {
    match Occupation::supplied_by(good) {
        Some(occupation) => occupation as u32,
        None => FOOD_WORK,
    }
}

#[cube]
fn kind_of_work(employer: &KernelActorKind, dealer: bool) -> u32 {
    let mut kind = comptime!(FOOD_WORK).runtime();
    #[unroll]
    for index in 0..comptime!(Good::ALL.len()) {
        kind = select(
            employer.bits() == comptime!(Good::ALL[index].word()),
            comptime!(work_for(Good::ALL[index])),
            kind,
        );
    }
    select(dealer, comptime!(DEALING), kind)
}

#[derive(CubeType)]
pub(crate) struct Work {
    workers: Array<f32>,
}

#[cube]
impl Work {
    pub fn none() -> Work {
        let mut workers = Array::<f32>::new(comptime!(KINDS_OF_WORK as usize));
        for kind in 0..comptime!(KINDS_OF_WORK) {
            workers[kind as usize] = 0.0f32;
        }
        Work { workers }
    }

    pub fn employ(&mut self, employer: &KernelActorKind, dealer: bool, workers: u32) {
        let kind = kind_of_work(employer, dealer) as usize;
        self.workers[kind] += f32::cast_from(workers);
    }

    pub fn loss(&self, own: &Living, others: &Work, other: &Living) -> f32 {
        let mut total = 0.0f32;
        for kind in 0..comptime!(KINDS_OF_WORK) {
            let here = self.workers[kind as usize];
            let there = others.workers[kind as usize];
            let shared = (here + there) / max(own.people + other.people, 1.0f32);
            total += own.weight() * (here / max(own.people, 1.0f32) - shared).abs()
                + other.weight() * (there / max(other.people, 1.0f32) - shared).abs();
        }
        total * comptime!(WORK).runtime()
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Habit {
    Penniless,
    Poor,
    Careful,
    Comfortable,
    Rich,
    Hungry,
    Cold,
    Jobless,
    Homeless,
    Migration,
    Survival,
}

impl Habit {
    const ALL: [Self; 11] = [
        Self::Penniless,
        Self::Poor,
        Self::Careful,
        Self::Comfortable,
        Self::Rich,
        Self::Hungry,
        Self::Cold,
        Self::Jobless,
        Self::Homeless,
        Self::Migration,
        Self::Survival,
    ];

    const fn weight(self) -> f32 {
        match self {
            Self::Penniless | Self::Hungry | Self::Cold | Self::Survival => 4.0,
            Self::Poor => 3.0,
            Self::Jobless | Self::Homeless | Self::Migration => 2.0,
            Self::Careful | Self::Comfortable | Self::Rich => 1.0,
        }
    }

    const fn days_of_food(self) -> f32 {
        match self {
            Self::Penniless => 1.0,
            Self::Poor => 6.0,
            Self::Careful => 30.0,
            Self::Comfortable => 100.0,
            _ => 400.0,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Living {
    pub people: f32,
    pub cash: f32,
    pub income: f32,
    pub bread: f32,
    pub hungry: f32,
    pub cold: f32,
    pub fuel: f32,
    pub heating: f32,
    pub food: f32,
    pub jobless: f32,
    pub homeless: f32,
}

#[cube]
fn number(amount: Ticks) -> f32 {
    f32::cast_from(native(amount))
}

#[cube]
fn reaching(amount: f32, level: f32) -> f32 {
    let share = max(amount, 0.0f32) / level;
    share / (1.0f32 + share)
}

#[cube]
impl Living {
    pub fn of(group: &ActorView, jobless: u32, hungry: u32, cold: u32) -> Living {
        let people = group.living_members().extract(LOW_WORD);
        let housed = min(group.housing_available().extract(LOW_WORD), people);
        let price = max(group.food_price().extract(LOW_WORD), 1);
        Living {
            people: f32::cast_from(people),
            cash: number(group.cash()),
            income: number(group.income_forecast()) / comptime!(POLICY_SCALE as f32).runtime(),
            bread: number(group.inventory(each_good(good_word(Good::Bread)))),
            hungry: f32::cast_from(hungry),
            cold: f32::cast_from(cold),
            fuel: 2.0f32 * number(group.inventory(each_good(good_word(Good::Coal))))
                + number(group.inventory(each_good(good_word(Good::Wood)))),
            heating: number(group.heating_need()),
            food: f32::cast_from(people) * f32::cast_from(price),
            jobless: f32::cast_from(jobless),
            homeless: f32::cast_from(people - housed),
        }
    }

    pub fn part(&self, share: f32) -> Living {
        Living {
            people: self.people * share,
            cash: self.cash * share,
            income: self.income * share,
            bread: self.bread * share,
            hungry: self.hungry * share,
            cold: self.cold * share,
            fuel: self.fuel * share,
            heating: self.heating * share,
            food: self.food * share,
            jobless: self.jobless * share,
            homeless: self.homeless * share,
        }
    }

    pub fn joined(&self, other: &Living) -> Living {
        Living {
            people: self.people + other.people,
            cash: self.cash + other.cash,
            income: self.income + other.income,
            bread: self.bread + other.bread,
            hungry: self.hungry + other.hungry,
            cold: self.cold + other.cold,
            fuel: self.fuel + other.fuel,
            heating: self.heating + other.heating,
            food: self.food + other.food,
            jobless: self.jobless + other.jobless,
            homeless: self.homeless + other.homeless,
        }
    }

    fn food_days(&self, days: f32) -> f32 {
        let later = self.cash + (self.income - self.food) * days;
        max(later, 0.0f32) / max(self.food, 1.0f32)
    }

    fn without_food(&self) -> f32 {
        min(self.hungry, max(self.people - self.bread, 0.0f32))
    }

    fn without_heat(&self) -> f32 {
        let missing = max(self.heating - self.fuel, 0.0f32);
        min(self.cold, self.people * missing / max(self.heating, 1.0f32))
    }

    fn weight(&self) -> f32 {
        let fortune = self.food_days(0.0f32) / comptime!(FORTUNE_DAYS).runtime();
        self.people * (1.0f32 + fortune)
    }

    fn act(&self, #[comptime] habit: Habit, days: f32, price: f32, wage: f32) -> f32 {
        let people = max(self.people, 1.0f32);
        let cost = max(self.food * price, 1.0f32);
        let left = max(self.cash + (self.income * wage - cost) * days, 0.0f32) / cost;
        let meals = self.bread / people;
        let exposed = min(self.hungry / people, 1.0f32);
        let idle = min(self.jobless / people, 1.0f32);
        let poor = 1.0f32 - reaching(left, 6.0f32);
        match comptime!(habit) {
            Habit::Hungry => poor * (1.0f32 - reaching(meals, 3.0f32)),
            Habit::Cold => {
                let need = self.heating * (days + 1.0f32);
                let short = max(need - self.fuel, 0.0f32) / max(need, 1.0f32);
                poor * short * (1.0f32 + min(self.cold / people, 1.0f32))
            }
            Habit::Survival => (1.0f32 + exposed) * max(1.0f32 - meals - left, 0.0f32),
            Habit::Migration => idle * poor * (1.0f32 + min(self.homeless / people, 1.0f32)),
            Habit::Jobless => poor * idle,
            Habit::Homeless => min(self.homeless / people, 1.0f32),
            _ => 1.0f32 - reaching(left, comptime!(habit.days_of_food()).runtime()),
        }
    }

    pub fn place(&self, turn: u32) -> f32 {
        let people = max(self.people, 1.0f32);
        let wealth = reaching(self.food_days(0.0f32), 30.0f32);
        let later = reaching(self.food_days(28.0f32), 30.0f32);
        let mixed = (wealth + min(self.jobless / people, 1.0f32)) / 2.0f32;
        match turn % comptime!(TURNS) {
            0 => wealth,
            1 => later,
            _ => mixed,
        }
    }
}

#[cube]
pub(crate) fn union_loss(organized: &Living, others: &Living) -> f32 {
    let people = max(organized.people + others.people, 1.0f32);
    let apart = organized.weight() * others.people + others.weight() * organized.people;
    apart / people * comptime!(UNION).runtime()
}

#[cube]
pub(crate) fn loss(one: &Living, other: &Living) -> f32 {
    let both = one.joined(other);
    let mut total = 0.0f32;
    for outlook in 0..comptime!(OUTLOOKS) {
        let days = select(outlook == 0, 0.0f32, select(outlook == 2, 28.0f32, 7.0f32));
        let price = select(outlook == 3, 1.5f32, 1.0f32);
        let wage = select(outlook == 4, 0.75f32, 1.0f32);
        for habit in Habit::ALL {
            let shared = both.act(habit, days, price, wage);
            let own = one.weight() * (one.act(habit, days, price, wage) - shared);
            let others = other.weight() * (other.act(habit, days, price, wage) - shared);
            let nationwide = (own + others).abs();
            let local = own.abs() + others.abs();
            total += (nationwide + local) * comptime!(habit.weight()).runtime();
        }
    }
    let food = one.without_food() * other.without_food();
    let heat = one.without_heat() * other.without_heat();
    let shared_risk = (food + heat) / max(both.people, 1.0f32);
    total * 3.0f32 / comptime!(OUTLOOKS as f32).runtime() + shared_risk
}
