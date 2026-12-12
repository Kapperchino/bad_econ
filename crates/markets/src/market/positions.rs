use crate::*;
use bad_econ_domain::{RetailAccount, position::PositionState};

pub const TRIAL_DAYS: u32 = 14;
pub const REVIEW_DAYS: u32 = 7;
pub const DEAD_STOCK_DAYS: u32 = 60;
pub const CLEARANCE_DAYS: u32 = 60;

#[cube]
fn position_field(config: &EconomyConfig, good: u32) -> u32 {
    pricing::retail_field(config, good, comptime!(RetailAccount::Position))
}

#[cube]
pub fn reviewing(firm: u32, good: u32, day: u32) -> bool {
    (day + firm + good).is_multiple_of(comptime!(REVIEW_DAYS))
}

#[cube]
pub fn dormant(config: &EconomyConfig, good: u32) -> bool {
    config.heating_per_person == 0
        && (good == good_word(Good::Coal) || good == good_word(Good::Wood))
}

#[derive(CubeType, Clone, Copy)]
pub struct Position {
    pub state: Code<PositionState>,
    sold: bool,
    since: u32,
}

#[cube]
impl Position {
    pub fn load(ledger: &Ledger<'_>, firm: u32, good: u32) -> Position {
        let word = ledger.number_at(position_field(ledger.config, good), firm);
        Position {
            state: Code::<PositionState>::load(
                word & comptime!((1u32 << PositionState::BITS) - 1),
            ),
            sold: (word & comptime!(PositionState::SOLD_FLAG)) != 0,
            since: word >> comptime!(PositionState::SINCE_SHIFT),
        }
    }

    pub fn store(&self, ledger: &mut Ledger<'_>, firm: u32, good: u32) {
        let config = ledger.config;
        ledger.set_number_at(
            position_field(config, good),
            firm,
            self.state.bits()
                | select(self.sold, comptime!(PositionState::SOLD_FLAG), 0u32)
                | (self.since << comptime!(PositionState::SINCE_SHIFT)),
        );
    }

    pub fn stocks(&self) -> bool {
        self.state.is(PositionState::Trial) || self.state.is(PositionState::Trading)
    }

    pub fn liquidating(&self) -> bool {
        self.state.is(PositionState::Liquidating)
    }

    pub fn clearance_floor(&self, config: &EconomyConfig, cost: u32, day: u32) -> u32 {
        let age = day - min(day, self.since);
        select(
            age >= comptime!(CLEARANCE_DAYS),
            config.minimum_price,
            max(cost, config.minimum_price),
        )
    }
}

#[derive(CubeType)]
pub struct PositionEvidence {
    pub demand: Ticks,
    pub stock: Ticks,
    pub sold: Ticks,
    pub price: u32,
    pub cost: u32,
    pub handling: u32,
    pub review: bool,
    pub dormant: bool,
    pub day: u32,
}

#[cube]
impl PositionEvidence {
    pub fn advance(&self, position: Position) -> Position {
        let age = self.day - min(self.day, position.since);
        let demanded = !equal(self.demand, zero());
        let selling = !equal(self.sold, zero());
        let sold = position.sold || selling;
        let empty = equal(self.stock, zero());
        let covered = self.cost > 0 && self.price >= self.cost + self.handling;
        let dead = age >= comptime!(DEAD_STOCK_DAYS);
        let carry = self.review && self.dormant && !sold && !empty;
        let state = position.state.bits();
        let bits = match state {
            PositionState::TRIAL_WORD => select(
                self.review && sold && covered,
                code_word::<PositionState>(PositionState::Trading),
                select(
                    self.review && age >= comptime!(TRIAL_DAYS),
                    code_word::<PositionState>(PositionState::Liquidating),
                    state,
                ),
            ),
            PositionState::TRADING_WORD => select(
                carry,
                code_word::<PositionState>(PositionState::Holding),
                select(
                    self.review && dead && !empty,
                    code_word::<PositionState>(PositionState::Liquidating),
                    state,
                ),
            ),
            PositionState::LIQUIDATING_WORD => select(
                empty,
                code_word::<PositionState>(PositionState::Absent),
                select(
                    carry,
                    code_word::<PositionState>(PositionState::Holding),
                    select(
                        self.review && sold && self.price >= self.cost,
                        code_word::<PositionState>(PositionState::Trading),
                        state,
                    ),
                ),
            ),
            PositionState::HOLDING_WORD => select(
                empty,
                code_word::<PositionState>(PositionState::Absent),
                select(
                    !self.dormant || (self.review && sold),
                    code_word::<PositionState>(PositionState::Trading),
                    state,
                ),
            ),
            _ => select(
                demanded,
                code_word::<PositionState>(PositionState::Trial),
                state,
            ),
        };
        let next = Code::<PositionState>::load(bits);
        let changed = bits != state;
        let restarted = changed || (next.is(PositionState::Trading) && selling);
        Position {
            state: next,
            sold: sold && !changed && !self.review,
            since: select(restarted, self.day, position.since),
        }
    }
}
