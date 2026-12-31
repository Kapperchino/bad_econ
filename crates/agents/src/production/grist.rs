use crate::*;
use bad_econ_core::{
    model,
    schedule::{Gating, Schedule, Series},
    system::RowId,
    table::{Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_world::trade::Grist;
use bad_econ_world::{
    business::{batch_payroll, operating},
    crews::Roster,
    host::Control,
    millers::{mill_of, portion_of, rounds},
    service::unfunded_freight,
    stock::{each_good, stock_with_transit},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, ActorView, Actors, LaterActor, Refusal, Refusals},
};

const GRAIN_PER_FLOUR: u32 = 5;
const FLOUR_PER_GRAIN: u32 = 4;
const TOLL_PER_MILLE_OF_WAGES: u32 = 1_250;

#[calculation]
fn grain_for(flour: u32) -> u32 {
    ceildiv(flour * GRAIN_PER_FLOUR, FLOUR_PER_GRAIN)
}

#[calculation]
fn toll(mill: &ActorView) -> u32 {
    let wages = native(batch_payroll(mill));
    let output = max(mill.output_ticks.extract(LOW_WORD), 1) as u64;
    let scaled = wages * (TOLL_PER_MILLE_OF_WAGES as u64);
    let divisor = output * (POLICY_SCALE as u64);
    let toll = quotient_up(scaled, divisor);
    max(min(toll, PRICE_LIMIT as u64), 1) as u32
}

#[calculation]
fn grinds_own_grain(config: &EconomyConfig, household: &ActorView) -> bool {
    food::HomeKitchen::available(config, household)
        && household.living_members.extract(LOW_WORD) > 0
}

#[calculation]
fn flour_in_stock(actors: &Actors, mill: u32) -> Ticks {
    actors
        .live(Ref::<Actor>::new(mill))
        .inventory(each_good(good_word(Good::Flour)))
}

#[value]
struct Harvest {
    grain: u64,
    cash: u64,
    wanted: u64,
}

#[calculation]
impl Harvest {
    fn of(config: &EconomyConfig, household: &ActorView, control: &mut [u32]) -> Harvest {
        let days = food::HouseholdRation::shopping_days(config);
        let bread = stock_with_transit(household, good_word(Good::Bread)).record(control);
        let needed = positive(times32(household.food_need.extract(LOW_WORD), days), bread);
        let baked = minimum(
            food::HomeKitchen::of(config, household).flour_for_bread(control, needed),
            food::HomeKitchen::flour_capacity(config, household, days),
        );
        let held = stock_with_transit(household, good_word(Good::Flour)).record(control);
        let grain = positive(
            household.inventory[each_good(good_word(Good::Grain))],
            home_production::seed_reserve(config, household, control),
        );
        let cash = positive(household.cash, unfunded_freight(config, household));
        Harvest {
            grain: native(grain),
            cash: native(cash),
            wanted: native(positive(baked, held)),
        }
    }
}

#[value]
struct GristOrder {
    mill: u32,
    flour: u32,
    toll: u32,
}

#[calculation]
impl GristOrder {
    fn new(
        config: &EconomyConfig,
        actors: &Actors,
        roster: &Roster,
        household: &ActorView,
        harvest: &Harvest,
        seat: u32,
        control: &mut [u32],
    ) -> GristOrder {
        let chosen = mill_of(roster, household, seat);
        let portion = portion_of(roster, household, seat);
        let mill = max(chosen, 1) - 1;
        let miller = actors.at(Ref::<Actor>::new(mill));
        let served = chosen > 0 && grinds_own_grain(config, household) && operating(&miller);
        let grain = narrowed(portion.of(harvest.grain));
        let grist = divide(
            times(grain, FLOUR_PER_GRAIN).record(control),
            GRAIN_PER_FLOUR,
        );
        let toll = toll(&miller);
        let cash = narrowed(portion.of(harvest.cash));
        let wanted = narrowed(portion.of(harvest.wanted));
        let ceiling = ticks(min(u32::MAX / toll, u32::MAX / GRAIN_PER_FLOUR), 0);
        let flour = minimum(minimum(wanted, grist), minimum(divide(cash, toll), ceiling));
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

#[model]
fn request_grist(
    row: &Actor,
    config: EconomyConfig,
    actors: Actors,
    roster: Roster,
    mut control: Control,
    mut requested: Post<Requested>,
) {
    let household = row.view();
    let harvest = Harvest::of(&config, &household, &mut control.words);
    for seat in 0..rounds(&roster, row.id().row()) {
        let order = GristOrder::new(
            &config,
            &actors,
            &roster,
            &household,
            &harvest,
            seat,
            &mut control.words,
        );
        if order.flour > 0 {
            requested.post(order.key(&config), order.flour, 0u32);
        }
    }
}

#[model]
fn serve_grist(
    row: &mut Actor,
    config: EconomyConfig,
    actors: Actors,
    roster: Roster,
    mut control: Control,
    requested: Sums<Requested>,
    mut exchanged: Post<Exchanged>,
    mut tolled: Post<Tolled>,
    mut queued: Post<Queued>,
) {
    let harvest = Harvest::of(&config, &row.view(), &mut control.words);
    let mut ground = 0u64;
    let mut brought = 0u64;
    let mut paid = 0u64;
    for seat in 0..rounds(&roster, row.id().row()) {
        let order = GristOrder::new(
            &config,
            &actors,
            &roster,
            &row.view(),
            &harvest,
            seat,
            &mut control.words,
        );
        if order.flour > 0 {
            let key = order.key(&config);
            let requested = max(requested.first(key), order.flour);
            let stock =
                minimum(flour_in_stock(&actors, order.mill), ticks(requested, 0)).extract(LOW_WORD);
            let flour = quotient((order.flour as u64) * (stock as u64), requested as u64) as u32;
            let grain = grain_for(flour);
            let fee = flour * order.toll;
            ground += flour as u64;
            brought += grain as u64;
            paid += fee as u64;
            exchanged.post(key, flour, grain);
            tolled.post(key, fee, order.flour - flour);
            let living = row.living_members.extract(LOW_WORD) as u64;
            let farmers = portion_of(&roster, &row.view(), seat).of(living);
            let members = max(farmers as u32, 1);
            queued.post(key, min(flour, members), min(order.flour - flour, members));
        }
    }
    let grist = Grist::new(narrowed(brought), narrowed(ground), narrowed(paid));
    grist.exchange(&mut row);
}

#[model(LaterActor)]
fn settle_grist(
    id: RowId,
    row: &mut Actor,
    exchanged: Sums<Exchanged>,
    tolled: Sums<Tolled>,
    queued: Sums<Queued>,
    mut refusals: Refusals,
) {
    let flour = ticks(exchanged.first(id.row), 0);
    let grain = ticks(exchanged.second(id.row), 0);
    let grist = Grist::new(grain, flour, ticks(tolled.first(id.row), 0));
    grist.mill(&mut row);
    row.sales += flour;
    row.unfilled += ticks(tolled.second(id.row), 0);
    let mut refusal = refusals.claim(Unique::<Refusal>::beside::<Actor>(row.own()));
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
