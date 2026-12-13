use super::{systems::*, *};
pub use bad_econ_compute::storage::{codes::Code, rows::RecordView, tiles::Words};
use bad_econ_compute::system::Members;
use bad_econ_core::{system, system::Config};
use bad_econ_world::{host::Books, tables::actor};

#[derive(CubeType)]
struct Recipient {
    row: RecordView,
}

#[cube]
impl Recipient {
    fn at(recipients: &Words, id: u32) -> Self {
        Recipient {
            row: RecordView::at(
                recipients,
                (id * comptime!(SupportMeta::WORDS as u32)) as usize,
            ),
        }
    }

    fn cash(&self) -> u32 {
        self.row.number(SupportMeta::CASH)
    }

    fn need(&self, balances: &Balances) -> Ticks {
        let need = positive(
            self.row.amount(SupportMeta::TARGET),
            balances.cash(self.cash()),
        );
        select(
            Code::<Consent>::load(self.row.number(SupportMeta::CONSENT)).is(Consent::Granted),
            need,
            zero(),
        )
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportNeedInput {
    pub recipients: Words,
    pub needs: Words,
    pub count: u32,
}

#[system(threads)]
#[access(reads(Actor::cash))]
pub(super) fn measure_support_needs(
    books: Books,
    mut input: Config<SupportNeedInput>,
    members: Members,
) {
    let id = members.item;
    if id < input.value.count {
        let recipient = Recipient::at(&input.value.recipients, id);
        input.value.needs.set_amount(
            id * TICK_WORDS as u32,
            recipient.need(&Balances::new(&books.words)),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportPlanInput {
    pub recipients: Words,
    pub scanned: Words,
    pub output: Words,
    pub outcomes: Words,
    pub count: u32,
    pub treasury: u32,
}

#[system(threads)]
#[access(reads(Actor::cash))]
pub(super) fn plan_support(books: Books, mut input: Config<SupportPlanInput>, members: Members) {
    let id = members.item;
    let count = input.value.count;
    let balances = Balances::new(&books.words);
    let scanned = input.value.scanned.clone();
    let available = balances.value(input.value.treasury);
    let mut total = zero();
    if count > 0 {
        total = scanned.amount((count - 1) * TICK_WORDS as u32);
    }
    let capacity = minimum(available, total);
    let mut faults = 0u32;
    let mut events = 0u32;
    if id < count {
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
        let recipient = Recipient::at(&input.value.recipients, id);
        let new_cash = plus(balances.cash(recipient.cash()), grant);
        input
            .value
            .output
            .set_amount(id * TICK_WORDS as u32, new_cash.value);
        faults = new_cash.faults.bits();
        events = u32::cast_from(!equal(grant, zero()));
    }
    if id == count {
        input
            .value
            .output
            .set_amount(id * TICK_WORDS as u32, minus(available, capacity));
    }
    let outcome = GroupOutcome::fold(faults, events, &members);
    if members.unit == 0 {
        outcome.write(&mut input.value.outcomes, members.group);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportPostInput {
    pub recipients: Words,
    pub output: Words,
    pub count: u32,
    pub treasury: u32,
}

#[system(threads)]
#[access(writes(Actor::cash))]
pub(super) fn post_support(books: Books, input: Config<SupportPostInput>, members: Members) {
    let id = members.item;
    let mut balances = Balances::new(&books.words);
    if id < input.value.count {
        let recipient = Recipient::at(&input.value.recipients, id);
        balances.set_cash(
            recipient.cash(),
            input.value.output.amount(id * TICK_WORDS as u32),
        );
    }
    if id == input.value.count {
        balances.set(
            input.value.treasury,
            input.value.output.amount(id * TICK_WORDS as u32),
        );
    }
}
