use super::{systems::*, *};
pub use bad_econ_compute::storage::{
    codes::Code,
    tiles::{Row, RowMut, Words},
};
use bad_econ_compute::system::{
    ITEM, ITEM_WORD, Kernel, Members, OUTCOME_WORD, Partitioning, TICK_WORD, WORD,
};
use cubecl::tile::TileTensor;

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportNeedTiles {
    pub state: TileTensor<'static>,
    pub recipients: TileTensor<'static>,
    pub needs: TileTensor<'static>,
    pub count: u32,
}

pub(super) struct SupportNeeds;

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportPlanTiles {
    pub state: TileTensor<'static>,
    pub recipients: TileTensor<'static>,
    pub scanned: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub outcomes: TileTensor<'static>,
    pub count: u32,
    pub treasury: u32,
}

pub(super) struct SupportPlanning;

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportPostTiles {
    pub state: TileTensor<'static>,
    pub recipients: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub count: u32,
    pub treasury: u32,
}

pub(super) struct SupportPosting;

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
            Code::<Consent>::load(self.row.number(SupportMeta::CONSENT)).is(Consent::Granted),
            need,
            zero(),
        )
    }
}

#[cube]
impl Kernel for SupportNeeds {
    type Input = SupportNeedTiles;

    fn execute(mut input: SupportNeedTiles, space: &Partitioning) {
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
}
#[cube]
impl Kernel for SupportPlanning {
    type Input = SupportPlanTiles;

    fn execute(mut input: SupportPlanTiles, space: &Partitioning) {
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
}
#[cube]
impl Kernel for SupportPosting {
    type Input = SupportPostTiles;

    fn execute(mut input: SupportPostTiles, space: &Partitioning) {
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
}
