use crate::*;
use bad_econ_core::{
    schedule::{Gating, Schedule, Series},
    system,
    system::RowId,
    tally::{Post, Sums, Tally},
};
use bad_econ_world::{
    host::{Books, Control},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, LaterActor},
};

const GRAIN_PER_FLOUR: u32 = 5;
const FLOUR_PER_GRAIN: u32 = 4;
const TOLL_PER_MILLE_OF_WAGES: u32 = 1_250;

#[cube]
fn grain_for(flour: u32) -> u32 {
    ceildiv(flour * GRAIN_PER_FLOUR, FLOUR_PER_GRAIN)
}

#[cube]
fn toll(ledger: &Ledger<'_>, mill: u32) -> u32 {
    let wages = native(crate::firms::batch_payroll(ledger, mill));
    let output = u64::cast_from(max(ledger.number(Field::OutputTicks, mill), 1));
    let scaled = wages * u64::cast_from(TOLL_PER_MILLE_OF_WAGES);
    let divisor = output * u64::cast_from(POLICY_SCALE);
    let toll = scaled.div_ceil(divisor);
    u32::cast_from(max(min(toll, u64::cast_from(PRICE_LIMIT)), 1))
}

#[cube]
fn grinds_own_grain(ledger: &Ledger<'_>, household: u32) -> bool {
    let miller = ledger.number(Field::Miller, household);
    miller > 0
        && food::HomeKitchen::available(ledger, household)
        && ledger.number(Field::LivingMembers, household) > 0
        && ledger
            .code::<EnterpriseState>(max(miller, 1) - 1)
            .is(EnterpriseState::Operating)
}

#[derive(CubeType)]
struct GristOrder {
    mill: u32,
    flour: u32,
    toll: u32,
}

#[cube]
impl GristOrder {
    fn new(ledger: &Ledger<'_>, control: &mut [u32], household: u32) -> GristOrder {
        let config = ledger.config;
        let mill = max(ledger.number(Field::Miller, household), 1) - 1;
        let served = grinds_own_grain(ledger, household);
        let days = food::HouseholdRation::shopping_days(config);
        let bread = ledger
            .stock_with_transit(good_word(Good::Bread), household)
            .record(control);
        let needed = positive(
            times32(ledger.number(Field::FoodNeed, household), days),
            bread,
        );
        let baked = minimum(
            food::HomeKitchen::new(ledger, household).flour_for_bread(control, needed),
            food::HomeKitchen::flour_capacity(ledger, household, days),
        );
        let held = ledger
            .stock_with_transit(good_word(Good::Flour), household)
            .record(control);
        let grain = positive(
            ledger.value(Field::Grain, household),
            home_production::seed_reserve(ledger, control, household),
        );
        let grist = divide(
            times(grain, FLOUR_PER_GRAIN).record(control),
            GRAIN_PER_FLOUR,
        );
        let toll = toll(ledger, mill);
        let cash = positive(
            ledger.value(Field::Cash, household),
            ledger.value(Field::CartagePayable, household),
        );
        let ceiling = ticks(min(u32::MAX / toll, u32::MAX / GRAIN_PER_FLOUR), 0);
        let flour = minimum(
            minimum(positive(baked, held), grist),
            minimum(divide(cash, toll), ceiling),
        );
        GristOrder {
            mill,
            flour: select(served, flour.extract(LOW_WORD), 0u32),
            toll,
        }
    }

    fn key(&self, config: &EconomyConfig) -> u32 {
        self.mill - config.first_firm
    }
}

struct Requested;
struct Exchanged;
struct Tolled;

impl Tally for Requested {
    type By = LaterActor;
}

impl Tally for Exchanged {
    type By = LaterActor;
}

impl Tally for Tolled {
    type By = LaterActor;
}

#[system(over = Actor)]
fn request_grist(id: RowId, books: Books, mut control: Control, mut requested: Post<Requested>) {
    let config = &books.config;
    let ledger = Ledger::new(&books.words, config);
    let order = GristOrder::new(&ledger, &mut control.words, id.row);
    if order.flour > 0 {
        requested.post(order.key(config), order.flour, 0u32);
    }
}

#[system(over = Actor)]
fn serve_grist(
    id: RowId,
    mut books: Books,
    mut control: Control,
    requested: Sums<Requested>,
    mut exchanged: Post<Exchanged>,
    mut tolled: Post<Tolled>,
) {
    let row = id.row;
    let config = &books.config;
    let mut ledger = Ledger::new(&books.words, config);
    let order = GristOrder::new(&ledger, &mut control.words, row);
    if order.flour > 0 {
        let key = order.key(config);
        let requested = max(requested.first(key), order.flour);
        let stock = minimum(
            ledger.good_value(GoodAccount::Inventory, good_word(Good::Flour), order.mill),
            ticks(requested, 0),
        )
        .extract(LOW_WORD);
        let flour = u32::cast_from(
            u64::cast_from(order.flour) * u64::cast_from(stock) / u64::cast_from(requested),
        );
        let grain = grain_for(flour);
        let fee = flour * order.toll;
        ledger.set(
            Field::Cash,
            row,
            minus(ledger.value(Field::Cash, row), ticks(fee, 0)),
        );
        ledger.set(
            Field::Grain,
            row,
            minus(ledger.value(Field::Grain, row), ticks(grain, 0)),
        );
        ledger.increase(&mut control.words, Field::Flour, row, ticks(flour, 0));
        ledger.increase(&mut control.words, Field::Purchased, row, ticks(flour, 0));
        exchanged.post(key, flour, grain);
        tolled.post(key, fee, order.flour - flour);
    }
}

#[system(over = LaterActor)]
fn settle_grist(
    id: RowId,
    mut books: Books,
    mut control: Control,
    exchanged: Sums<Exchanged>,
    tolled: Sums<Tolled>,
) {
    let mill = books.later(id.row);
    let control = &mut control.words;
    let flour = ticks(exchanged.first(id.row), 0);
    let grain = ticks(exchanged.second(id.row), 0);
    let mut ledger = Ledger::new(&books.words, &books.config);
    ledger.set(
        Field::Flour,
        mill,
        minus(ledger.value(Field::Flour, mill), flour),
    );
    ledger.increase(control, Field::Grain, mill, grain);
    ledger.increase(control, Field::Cash, mill, ticks(tolled.first(id.row), 0));
    ledger.increase(control, Field::Sales, mill, flour);
    ledger.increase(
        control,
        Field::Unfilled,
        mill,
        ticks(tolled.second(id.row), 0),
    );
}

fn farming<C: Hosted>(context: &C) -> Gating {
    match context.world().economy.config.home_production {
        HomeProduction::Available => Gating::Run,
        HomeProduction::Unavailable => Gating::Skip,
    }
}

pub fn schedule_grist<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "exchange_grist",
            Series::of(request_grist)
                .then(serve_grist)
                .then(settle_grist),
        )
        .within(Phase::WorkPayment, Slot::Main)
        .when(farming);
}
