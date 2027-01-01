use crate::{
    Ticks,
    proof::{advance, allocate},
    system::Group,
};
use bad_econ_compute::storage::words::{
    bounded_product_ratio, equal, maximum, minus, narrowed, native, portion, ticks, zero,
};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct Split {
    amount: Ticks,
    whole: Ticks,
    counted: Ticks,
    given: Ticks,
}

#[cube]
impl Split {
    pub fn new(amount: Ticks, whole: Ticks) -> Split {
        Split {
            amount,
            whole: maximum(whole, ticks(1, 0)),
            counted: zero(),
            given: zero(),
        }
    }

    pub fn next(&mut self, weight: Ticks) -> Ticks {
        let mut part = zero();
        if !equal(weight, zero()) && !equal(self.amount, zero()) {
            self.counted = advance(self.counted, weight, self.whole).through;
            let given = self.reached(self.counted);
            part = minus(given, self.given);
            self.given = given;
        }
        part
    }

    pub(crate) fn next_count(&mut self, weight: u64) -> u64 {
        let total = native(self.whole) as u32;
        let before = native(self.counted) as u32;
        let count = before + min(weight, u64::cast_from(total - before)) as u32;
        let through = portion(native(self.amount), count, total);
        let share = through - native(self.given);
        self.counted = ticks(count, 0);
        self.given = narrowed(through);
        share
    }

    fn reached(&self, counted: Ticks) -> Ticks {
        if equal(counted, self.whole) {
            self.amount
        } else {
            bounded_product_ratio(counted, self.amount, self.whole)
        }
    }

    pub fn next_across(&mut self, weight: Ticks, group: &Group) -> Ticks {
        let before = advance(
            self.counted,
            narrowed(group.before64(native(weight))),
            self.whole,
        )
        .through;
        let mut part = zero();
        if !equal(weight, zero()) {
            let through = advance(before, weight, self.whole).through;
            part = allocate(before, through, self.amount, self.whole).share;
        }
        self.counted = advance(
            self.counted,
            narrowed(group.sum64(native(weight))),
            self.whole,
        )
        .through;
        part
    }
}

#[derive(CubeType)]
pub struct Adjustment {
    change: Split,
    adding: bool,
}

#[cube]
impl Adjustment {
    pub fn new(before: u64, after: u64, weights: u32) -> Adjustment {
        let adding = after >= before;
        let change = max(before, after) - min(before, after);
        let whole = select(adding, weights as u64, before);
        Adjustment {
            change: Split::new(narrowed(change), narrowed(whole)),
            adding,
        }
    }

    pub fn next(&mut self, amount: u64, weight: u32) -> u64 {
        let share = select(self.adding, weight as u64, amount);
        let part = native(self.change.next(narrowed(share)));
        select(self.adding, amount + part, amount - part)
    }
}
