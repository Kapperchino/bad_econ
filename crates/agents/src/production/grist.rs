use crate::*;
use bad_econ_core::{
    schedule::{Gating, Schedule, Series},
    system,
    system::RowId,
    table::{Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_world::{
    business::{batch_payroll, operating},
    host::Control,
    service::unfunded_freight,
    stock::{each_good, stock_with_transit},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, ActorView, Actors, LaterActor, Refusal, Refusals},
};

const GRAIN_PER_FLOUR: u32 = 5;
const FLOUR_PER_GRAIN: u32 = 4;
const TOLL_PER_MILLE_OF_WAGES: u32 = 1_250;

#[cube]
fn grain_for(flour: u32) -> u32 {
    ceildiv(flour * GRAIN_PER_FLOUR, FLOUR_PER_GRAIN)
}

#[cube]
fn toll(mill: &ActorView) -> u32 {
    let wages = native(batch_payroll(mill));
    let output = u64::cast_from(max(mill.output_ticks().extract(LOW_WORD), 1));
    let scaled = wages * u64::cast_from(TOLL_PER_MILLE_OF_WAGES);
    let divisor = output * u64::cast_from(POLICY_SCALE);
    let toll = quotient_up(scaled, divisor);
    u32::cast_from(max(min(toll, u64::cast_from(PRICE_LIMIT)), 1))
}

#[cube]
fn grinds_own_grain(config: &EconomyConfig, mill: &ActorView, household: &ActorView) -> bool {
    household.miller().extract(LOW_WORD) > 0
        && food::HomeKitchen::available(config, household)
        && household.living_members().extract(LOW_WORD) > 0
        && operating(mill)
}

#[cube]
fn flour_in_stock(actors: &Actors, mill: u32) -> Ticks {
    actors
        .live(Ref::<Actor>::new(mill))
        .inventory(each_good(good_word(Good::Flour)))
}

#[derive(CubeType)]
struct GristOrder {
    mill: u32,
    flour: u32,
    toll: u32,
}

#[cube]
impl GristOrder {
    fn new(
        config: &EconomyConfig,
        actors: &Actors,
        household: &ActorView,
        control: &mut [u32],
    ) -> GristOrder {
        let mill = max(household.miller().extract(LOW_WORD), 1) - 1;
        let miller = actors.at(Ref::<Actor>::new(mill));
        let served = grinds_own_grain(config, &miller, household);
        let days = food::HouseholdRation::shopping_days(config);
        let bread = stock_with_transit(household, good_word(Good::Bread)).record(control);
        let needed = positive(
            times32(household.food_need().extract(LOW_WORD), days),
            bread,
        );
        let baked = minimum(
            food::HomeKitchen::of(config, household).flour_for_bread(control, needed),
            food::HomeKitchen::flour_capacity(config, household, days),
        );
        let held = stock_with_transit(household, good_word(Good::Flour)).record(control);
        let grain = positive(
            household.inventory(each_good(good_word(Good::Grain))),
            home_production::seed_reserve(config, household, control),
        );
        let grist = divide(
            times(grain, FLOUR_PER_GRAIN).record(control),
            GRAIN_PER_FLOUR,
        );
        let toll = toll(&miller);
        let cash = positive(household.cash(), unfunded_freight(config, household));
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
struct Queued;

impl Tally for Requested {
    type By = LaterActor;
}

impl Tally for Exchanged {
    type By = LaterActor;
}

impl Tally for Tolled {
    type By = LaterActor;
}

impl Tally for Queued {
    type By = LaterActor;
}

#[system(over = Actor)]
fn request_grist(
    row: ActorRow,
    config: EconomyConfig,
    actors: Actors,
    mut control: Control,
    mut requested: Post<Requested>,
) {
    let order = GristOrder::new(&config, &actors, &row.view(), &mut control.words);
    if order.flour > 0 {
        requested.post(order.key(&config), order.flour, 0u32);
    }
}

#[system(over = Actor)]
fn serve_grist(
    mut row: ActorRow,
    config: EconomyConfig,
    actors: Actors,
    mut control: Control,
    requested: Sums<Requested>,
    mut exchanged: Post<Exchanged>,
    mut tolled: Post<Tolled>,
    mut queued: Post<Queued>,
) {
    let order = GristOrder::new(&config, &actors, &row.view(), &mut control.words);
    if order.flour > 0 {
        let key = order.key(&config);
        let requested = max(requested.first(key), order.flour);
        let stock =
            minimum(flour_in_stock(&actors, order.mill), ticks(requested, 0)).extract(LOW_WORD);
        let flour = u32::cast_from(quotient(
            u64::cast_from(order.flour) * u64::cast_from(stock),
            u64::cast_from(requested),
        ));
        let grain = grain_for(flour);
        let fee = flour * order.toll;
        let grain_at = each_good(good_word(Good::Grain));
        let flour_at = each_good(good_word(Good::Flour));
        let cash = row.cash();
        row.set_cash(minus(cash, ticks(fee, 0)));
        let held = row.inventory(grain_at);
        row.set_inventory(grain_at, minus(held, ticks(grain, 0)));
        row.add_inventory(flour_at, ticks(flour, 0));
        row.add_purchased(ticks(flour, 0));
        exchanged.post(key, flour, grain);
        tolled.post(key, fee, order.flour - flour);
        let members = max(row.living_members().extract(LOW_WORD), 1);
        queued.post(key, min(flour, members), min(order.flour - flour, members));
    }
}

#[system(over = LaterActor)]
fn settle_grist(
    id: RowId,
    mut row: ActorRow,
    exchanged: Sums<Exchanged>,
    tolled: Sums<Tolled>,
    queued: Sums<Queued>,
    mut refusals: Refusals,
) {
    let flour = ticks(exchanged.first(id.row), 0);
    let grain = ticks(exchanged.second(id.row), 0);
    let flour_at = each_good(good_word(Good::Flour));
    let held = row.inventory(flour_at);
    row.set_inventory(flour_at, minus(held, flour));
    row.add_inventory(each_good(good_word(Good::Grain)), grain);
    row.add_cash(ticks(tolled.first(id.row), 0));
    row.add_sales(flour);
    row.add_unfilled(ticks(tolled.second(id.row), 0));
    let mut refusal = refusals.claim(Unique::<Refusal>::assume(Ref::<Refusal>::beside(row.id())));
    refusal.add_served(queued.first(id.row));
    refusal.add_orders(queued.second(id.row));
}

fn farming<C: Hosted>(context: &C) -> Gating {
    match context.economy().config().home_production {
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
