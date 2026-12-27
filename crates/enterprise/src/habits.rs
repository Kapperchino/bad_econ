use bad_econ_compute::storage::{layout::LOW_WORD, words::*};
use bad_econ_domain::Good;
use bad_econ_world::{POLICY_SCALE, kinds::good_word, stock::each_good, tables::ActorView};
use cubecl::prelude::*;

const HORIZONS: [u32; 3] = [0, 7, 28];
const TURNS: u32 = 3;
const FORTUNE_DAYS: f32 = 100.0;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Habit {
    Penniless,
    Poor,
    Careful,
    Comfortable,
    Rich,
    Hungry,
    Jobless,
    Homeless,
}

impl Habit {
    const ALL: [Self; 8] = [
        Self::Penniless,
        Self::Poor,
        Self::Careful,
        Self::Comfortable,
        Self::Rich,
        Self::Hungry,
        Self::Jobless,
        Self::Homeless,
    ];

    const fn weight(self) -> f32 {
        match self {
            Self::Penniless | Self::Hungry => 4.0,
            Self::Poor => 3.0,
            Self::Jobless | Self::Homeless => 2.0,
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
    pub fn of(group: &ActorView, jobless: u32) -> Living {
        let people = group.living_members().extract(LOW_WORD);
        let housed = min(group.housing_available().extract(LOW_WORD), people);
        let price = max(group.food_price().extract(LOW_WORD), 1);
        Living {
            people: f32::cast_from(people),
            cash: number(group.cash()),
            income: number(group.income_forecast()) / comptime!(POLICY_SCALE as f32).runtime(),
            bread: number(group.inventory(each_good(good_word(Good::Bread)))),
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
            food: self.food + other.food,
            jobless: self.jobless + other.jobless,
            homeless: self.homeless + other.homeless,
        }
    }

    fn food_days(&self, days: f32) -> f32 {
        let later = self.cash + (self.income - self.food) * days;
        max(later, 0.0f32) / max(self.food, 1.0f32)
    }

    fn weight(&self) -> f32 {
        let fortune = self.food_days(0.0f32) / comptime!(FORTUNE_DAYS).runtime();
        self.people * (1.0f32 + fortune)
    }

    fn act(&self, #[comptime] habit: Habit, #[comptime] days: u32) -> f32 {
        let people = max(self.people, 1.0f32);
        let left = self.food_days(f32::cast_from(comptime!(days).runtime()));
        let poor = 1.0f32 - reaching(left, 6.0f32);
        match comptime!(habit) {
            Habit::Hungry => poor * (1.0f32 - reaching(self.bread / people, 3.0f32)),
            Habit::Jobless => poor * min(self.jobless / people, 1.0f32),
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
pub(crate) fn loss(one: &Living, other: &Living) -> f32 {
    let both = one.joined(other);
    let mut total = 0.0f32;
    for habit in Habit::ALL {
        for days in HORIZONS {
            let shared = both.act(habit, days);
            let own = one.weight() * (one.act(habit, days) - shared);
            let others = other.weight() * (other.act(habit, days) - shared);
            let nationwide = (own + others).abs();
            let local = own.abs() + others.abs();
            total += (nationwide + local) * comptime!(habit.weight()).runtime();
        }
    }
    total
}
