use crate::Ticks;
use bad_econ_compute::storage::words::{
    bounded_product_ratio, equal, maximum, minus, plus, ticks, zero,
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
        if !equal(weight, zero()) {
            self.counted = plus(self.counted, weight).value;
            let given = bounded_product_ratio(self.counted, self.amount, self.whole);
            part = minus(given, self.given);
            self.given = given;
        }
        part
    }
}
