use crate::{
    Ticks,
    proof::{advance, allocate},
    system::Group,
};
use bad_econ_compute::storage::words::{
    bounded_product_ratio, equal, maximum, minus, narrowed, native, ticks, zero,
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
