use super::{systems::*, *};
use crate::simulation::storage::{
    codes::Code,
    layout::{HIGH_WORD, LOW_WORD, TICK_BITS, WORD_BITS, WORD_TOP_BIT},
    tiles::{Row, RowMut, Words},
};
use crate::simulation::system::{Members, Partitioning};

#[derive(CubeType)]
struct Recipient {
    row: Row,
}

#[cube]
impl Recipient {
    fn of(row: Row) -> Self {
        Recipient { row }
    }

    fn cash(&self) -> u32 {
        self.row.number(SupportMeta::CASH)
    }

    fn need(&self, balances: &Balances) -> Ticks {
        let need = positive(
            self.row.amount(SupportMeta::TARGET),
            balances.value(self.cash()),
        );
        select(
            Code::<ConsentCode>::load(self.row.number(SupportMeta::CONSENT))
                .is(ConsentCode::Granted),
            need,
            zero(),
        )
    }
}

#[cube]
pub(super) fn needs(mut input: SupportNeedTiles, space: &Partitioning) {
    let recipients = input.recipients.tile(space);
    let balances = Balances::of(&input.state.tile(space));
    let needs = input.needs.tile_mut(space);
    for group in space {
        for unit in &group {
            if (unit.origin(ITEM) as u32) < input.count {
                let recipient = Recipient::of(Row::of(&recipients.at(&unit), ITEM_WORD));
                RowMut::of(needs.at(&unit)).set_amount(0usize, recipient.need(&balances));
            }
        }
    }
}

#[cube]
fn bounded_product_ratio(a: Ticks, b: Ticks, denominator: Ticks) -> Ticks {
    let mut quotient = zero();
    let mut remainder = zero();
    for index in 0..TICK_BITS {
        let bit = TICK_BITS - 1 - index;
        let digit = (select(bit >= WORD_BITS, b.extract(HIGH_WORD), b.extract(LOW_WORD))
            >> (bit & WORD_TOP_BIT))
            & 1;
        let carry = remainder.extract(HIGH_WORD) >> WORD_TOP_BIT;
        remainder = ticks(
            remainder.extract(LOW_WORD) << 1,
            (remainder.extract(HIGH_WORD) << 1) | (remainder.extract(LOW_WORD) >> WORD_TOP_BIT),
        );
        let reduce = carry != 0 || !lt(remainder, denominator);
        remainder = select(reduce, minus(remainder, denominator), remainder);
        let added = plus(remainder, select(digit == 1, a, zero()));
        let reduce_again = added.faults.bits() != 0 || !lt(added.value, denominator);
        remainder = select(reduce_again, minus(added.value, denominator), added.value);
        quotient = ticks(
            quotient.extract(LOW_WORD) << 1,
            (quotient.extract(HIGH_WORD) << 1) | (quotient.extract(LOW_WORD) >> WORD_TOP_BIT),
        );
        quotient = plus(
            quotient,
            ticks(u32::cast_from(reduce) + u32::cast_from(reduce_again), 0),
        )
        .value;
    }
    quotient
}

#[cube]
pub(super) fn plan(mut input: SupportPlanTiles, space: &Partitioning) {
    let recipients = input.recipients.tile(space);
    let balances = Balances::of(&input.state.tile(space));
    let scanned = Words::of(&input.scanned.tile(space), WORD);
    let output = input.output.tile_mut(space);
    let mut outcomes = Words::of(&input.outcomes.tile_mut(space), OUTCOME_WORD);
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            let id = unit.origin(ITEM) as u32;
            let available = balances.value(input.treasury);
            let mut total = zero();
            if input.count > 0 {
                total = scanned.amount((input.count - 1) * TICK_WORDS as u32);
            }
            let capacity = minimum(available, total);
            let mut faults = 0u32;
            let mut events = 0u32;
            if id < input.count {
                let cumulative = scanned.amount(id * TICK_WORDS as u32);
                let mut previous = zero();
                if id > 0 {
                    previous = scanned.amount((id - 1) * TICK_WORDS as u32);
                }
                let divisor = maximum(total, ticks(1, 0));
                let grant = minus(
                    bounded_product_ratio(capacity, cumulative, divisor),
                    bounded_product_ratio(capacity, previous, divisor),
                );
                let recipient = Recipient::of(Row::of(&recipients.at(&unit), ITEM_WORD));
                let new_cash = plus(balances.value(recipient.cash()), grant);
                RowMut::of(output.at(&unit)).set_amount(0usize, new_cash.value);
                faults = new_cash.faults.bits();
                events = u32::cast_from(!equal(grant, zero()));
            }
            if id == input.count {
                RowMut::of(output.at(&unit)).set_amount(0usize, minus(available, capacity));
            }
            let outcome = GroupOutcome::fold(faults, events, &members);
            if members.unit == 0 {
                outcome.write(&mut outcomes, group.coord(ITEM) as u32);
            }
        }
    }
}

#[cube]
pub(super) fn post(mut input: SupportPostTiles, space: &Partitioning) {
    let recipients = input.recipients.tile(space);
    let output = input.output.tile(space);
    let mut balances = Balances::of(&input.state.tile_mut(space));
    for group in space {
        for unit in &group {
            let id = unit.origin(ITEM) as u32;
            if id < input.count {
                let settled = Row::of(&output.at(&unit), TICK_WORD).amount(0usize);
                let recipient = Recipient::of(Row::of(&recipients.at(&unit), ITEM_WORD));
                balances.set(recipient.cash(), settled);
            }
            if id == input.count {
                let remaining = Row::of(&output.at(&unit), TICK_WORD).amount(0usize);
                balances.set(input.treasury, remaining);
            }
        }
    }
}
