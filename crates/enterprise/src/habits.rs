use bad_econ_agents::households::food::HouseholdRation;
use bad_econ_compute::storage::{layout::LOW_WORD, words::*};
use bad_econ_domain::{Good, codes::WordCode, railway::RailMaterials};
use bad_econ_markets::market::demand::trial_packet;
use bad_econ_world::{
    POLICY_SCALE,
    business::{batch_crew, merchant},
    configuration::EconomyConfig,
    kinds::{KernelActorKind, Kind, KindExpand, good_word},
    stock::each_good,
    tables::ActorView,
};
use cubecl::prelude::*;

const OUTLOOKS: u32 = 5;
const TURNS: u32 = 3;
const FORTUNE_DAYS: f32 = 100.0;
const WORK: f32 = 16.0;
const UNION: f32 = 16.0;
const KINDS_OF_WORK: usize = 2 * Good::COUNT + 1;

fn stages(good: Good) -> u32 {
    1 + good.inputs().into_iter().flatten().map(stages).sum::<u32>()
}

fn customers(input: Good) -> u32 {
    let recipes = Good::ALL
        .iter()
        .filter(|good| good.inputs().contains(&Some(input)))
        .count() as u32;
    recipes + u32::from(RailMaterials::GOODS.contains(&input))
}

#[cube]
fn exposure(config: &EconomyConfig, kind: &KernelActorKind, firm: &ActorView, firms: u32) -> f32 {
    let mut linked = 0u32;
    #[unroll]
    for index in 0..comptime!(Good::ALL.len()) {
        linked = select(
            kind.bits() == comptime!(Good::ALL[index].word()),
            comptime!(customers(Good::ALL[index])),
            linked,
        );
    }
    let crew = f32::cast_from(batch_crew(firm));
    let batch = number(firm.output_ticks()) / crew;
    let workers = max(number(positive(firm.plan(), firm.slots())), 1.0f32);
    let service = number(firm.sales()) / workers;
    let sales = max(number(firm.sales()), number(firm.foreign_orders())) / workers;
    let volume = select(
        merchant(firm),
        sales,
        select(kind.bits() == good_word(Good::Railway), service, batch),
    );
    let mut depleted = 0.0f32;
    if linked > 0 && kind.is_trading_firm() {
        let trials = trial_packet(config, firm, kind.bits(), firms);
        depleted = number(trials) / f32::cast_from(max(firms, 1));
    }
    (1.0f32 + volume).ln() + f32::cast_from(linked) * (1.0f32 + depleted)
}

#[cube]
fn difference(here: f32, own: &Living, there: f32, other: &Living) -> f32 {
    let shared = (here + there) / max(own.people + other.people, 1.0f32);
    own.weight() * (here / max(own.people, 1.0f32) - shared).abs()
        + other.weight() * (there / max(other.people, 1.0f32) - shared).abs()
}

#[derive(CubeType)]
pub(crate) struct Work {
    workers: Array<f32>,
    disrupted: f32,
}

#[cube]
impl Work {
    pub fn none() -> Work {
        let mut workers = Array::<f32>::new(comptime!(KINDS_OF_WORK));
        for kind in 0..comptime!(KINDS_OF_WORK as u32) {
            workers[kind as usize] = 0.0f32;
        }
        Work {
            workers,
            disrupted: 0.0f32,
        }
    }

    pub fn employ(
        &mut self,
        config: &EconomyConfig,
        employer: &KernelActorKind,
        firm: &ActorView,
        firms: u32,
        workers: u32,
        lost: u32,
    ) {
        let trade = select(merchant(firm), comptime!(Good::COUNT as u32), 0u32);
        let kind = (trade + employer.bits()) as usize;
        let weight = comptime!(WORK).runtime() + exposure(config, employer, firm, firms);
        self.workers[kind] += weight * f32::cast_from(workers);
        self.disrupted += weight * f32::cast_from(lost);
    }

    pub fn loss(&self, own: &Living, others: &Work, other: &Living) -> f32 {
        let mut total = self.disrupted + others.disrupted;
        for kind in 0..comptime!(KINDS_OF_WORK as u32) {
            total += difference(
                self.workers[kind as usize],
                own,
                others.workers[kind as usize],
                other,
            );
        }
        total
    }
}

#[derive(CubeType)]
pub(crate) struct Purchases {
    pub bread: u64,
    pub wood: u64,
    pub coal: u64,
    pub clothes: u64,
    pub luxury: u64,
    pub burned_coal: f32,
    pub burned_wood: f32,
    pub unmet: f32,
}

#[cube]
pub(crate) fn order_loss(
    config: &EconomyConfig,
    #[comptime] good: Good,
    here: u64,
    own: &Living,
    there: u64,
    other: &Living,
    days: f32,
) -> f32 {
    let batch = u64::cast_from(config.batch_output(good_word(good)));
    let local = difference(f32::cast_from(here), own, f32::cast_from(there), other);
    let first = f32::cast_from((here == 0) != (there == 0));
    let batches = difference(
        f32::cast_from(quotient_up(here, batch)),
        own,
        f32::cast_from(quotient_up(there, batch)),
        other,
    );
    let steps = comptime!(stages(good) as f32).runtime();
    steps * (local / days + first + select(local > 0.0f32, batches, 0.0f32))
}

#[cube]
impl Purchases {
    pub fn loss(
        &self,
        config: &EconomyConfig,
        own: &Living,
        others: &Purchases,
        other: &Living,
    ) -> f32 {
        let days = f32::cast_from(max(HouseholdRation::shopping_days(config), 1));
        order_loss(
            config,
            Good::Bread,
            self.bread,
            own,
            others.bread,
            other,
            days,
        ) + order_loss(config, Good::Wood, self.wood, own, others.wood, other, days)
            + order_loss(config, Good::Coal, self.coal, own, others.coal, other, days)
            + order_loss(
                config,
                Good::Clothes,
                self.clothes,
                own,
                others.clothes,
                other,
                1.0f32,
            )
            + order_loss(
                config,
                Good::LuxuryClothes,
                self.luxury,
                own,
                others.luxury,
                other,
                1.0f32,
            )
            + difference(self.burned_coal, own, others.burned_coal, other)
            + difference(self.burned_wood, own, others.burned_wood, other)
            + difference(self.unmet, own, others.unmet, other)
                * comptime!(Habit::Cold.weight()).runtime()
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
