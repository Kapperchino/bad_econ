use crate::*;
use bad_econ_compute::parallel::scatter::{ScatterGroups, ScatterSlots};
use bad_econ_compute::system::Sharing;
use bad_econ_core::{
    schedule::{Gating, HostStage, Schedule},
    system,
    system::Config,
};
use bad_econ_world::{
    host::{Books, Control, EconomyHost, control, economy_config},
    subsystem::{Hosted, Placed, Slot},
    tables::actor,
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

#[derive(CubeType, CubeLaunch)]
struct RequestInput {
    requests: Words,
}

#[system(threads)]
#[access(reads(
    Actor::baking_remainder,
    Actor::batch_crew,
    Actor::cartage_payable,
    Actor::cash,
    Actor::crop_work,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::goods_transit,
    Actor::hours,
    Actor::household_budget,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::land_plots,
    Actor::living_members,
    Actor::miller,
    Actor::output_ticks,
    Actor::wage
))]
fn request_grist(
    books: Books,
    mut control: Control,
    mut input: Config<RequestInput>,
    members: Members,
) {
    let row = members.item;
    let config = &books.config;
    if row < config.actors {
        let ledger = Ledger::new(&books.words, config);
        let order = GristOrder::new(&ledger, &mut control.words, row);
        let slots = ScatterSlots::new(config.actors);
        if order.flour > 0 {
            slots.store(
                &mut input.value.requests,
                row,
                order.key(config),
                order.flour,
                0u32,
            );
        } else {
            slots.clear(&mut input.value.requests, row);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ServeInput {
    requests: Words,
    exchanged: Words,
    tolls: Words,
}

#[system(threads)]
#[access(
    reads(
        Actor::baking_remainder,
        Actor::batch_crew,
        Actor::cartage_payable,
        Actor::crop_work,
        Actor::enterprise_status,
        Actor::food_need,
        Actor::goods_transit,
        Actor::hours,
        Actor::household_budget,
        Actor::labor_minutes,
        Actor::land_plots,
        Actor::living_members,
        Actor::miller,
        Actor::output_ticks,
        Actor::wage
    ),
    writes(Actor::cash, Actor::inventory, Actor::purchased)
)]
fn serve_grist(
    books: Books,
    mut control: Control,
    mut input: Config<ServeInput>,
    members: Members,
) {
    let row = members.item;
    let config = &books.config;
    if row < config.actors {
        let mut ledger = Ledger::new(&books.words, config);
        let order = GristOrder::new(&ledger, &mut control.words, row);
        let slots = ScatterSlots::new(config.actors);
        if order.flour > 0 {
            let key = order.key(config);
            let requested = max(input.value.requests.get(2 * key), order.flour);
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
            slots.store(&mut input.value.exchanged, row, key, flour, grain);
            slots.store(&mut input.value.tolls, row, key, fee, order.flour - flour);
        } else {
            slots.clear(&mut input.value.exchanged, row);
            slots.clear(&mut input.value.tolls, row);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct SettleInput {
    exchanged: Words,
    tolls: Words,
}

#[system(threads)]
#[access(writes(Actor::cash, Actor::inventory, Actor::sales, Actor::unfilled))]
fn settle_grist(books: Books, mut control: Control, input: Config<SettleInput>, members: Members) {
    let config = &books.config;
    let mill = config.first_firm + members.item;
    if mill < config.actors {
        let key = 2 * members.item;
        let flour = ticks(input.value.exchanged.get(key), 0);
        let mut ledger = Ledger::new(&books.words, config);
        ledger.set(
            Field::Flour,
            mill,
            minus(ledger.value(Field::Flour, mill), flour),
        );
        ledger.increase(
            &mut control.words,
            Field::Grain,
            mill,
            ticks(input.value.exchanged.get(key + 1), 0),
        );
        ledger.increase(
            &mut control.words,
            Field::Cash,
            mill,
            ticks(input.value.tolls.get(key), 0),
        );
        ledger.increase(&mut control.words, Field::Sales, mill, flour);
        ledger.increase(
            &mut control.words,
            Field::Unfilled,
            mill,
            ticks(input.value.tolls.get(key + 1), 0),
        );
    }
}

pub fn exchange_grist(host: &EconomyHost<'_>) {
    let device = host.device();
    let config = host.config();
    let actors = config.actors as usize;
    let mills = (config.actors - config.first_firm).max(1) as usize;
    let per_actor = || Tiling::whole(ITEMS, actors, device.workgroup());
    let requests = ScatterGroups::new(device, actors, mills);
    host.dispatch::<_, RequestInput>(request_grist, per_actor(), |_| RequestInputLaunch {
        requests: requests.buffer.buffer_arg(),
    });
    let requested = requests.sums(device);
    let exchanged = ScatterGroups::new(device, actors, mills);
    let tolls = ScatterGroups::new(device, actors, mills);
    host.dispatch::<_, ServeInput>(serve_grist, per_actor(), |_| ServeInputLaunch {
        requests: requested.buffer_arg(),
        exchanged: exchanged.buffer.buffer_arg(),
        tolls: tolls.buffer.buffer_arg(),
    });
    let [exchanged, tolls] = [exchanged, tolls].map(|groups| groups.sums(device));
    host.dispatch::<_, SettleInput>(
        settle_grist,
        Tiling::whole(ITEMS, mills, device.workgroup()),
        |_| SettleInputLaunch {
            exchanged: exchanged.buffer_arg(),
            tolls: tolls.buffer_arg(),
        },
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
            HostStage::launching(systems(), |context: &mut C| {
                exchange_grist(&context.world().hosted()?);
                Ok(())
            })
            .touching([economy_config(Sharing::Read), control(Sharing::Write)]),
        )
        .within(Phase::WorkPayment, Slot::Main)
        .when(farming);
}

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
