use crate::households::{food, heating};
use crate::*;
use bad_econ_compute::system::Sharing;
use bad_econ_core::{
    operator::{prefix_words, tick_prefix},
    schedule::{Gating, HostStage, Schedule},
    system,
    system::Config,
};
use bad_econ_world::{
    configuration::market_tables,
    host::{Books, Control, EconomyHost, control, economy_config},
    subsystem::{Hosted, Placed, Slot},
    tables::actor,
};
use burn_wgpu::CubeTensor;

#[derive(CubeType, CubeLaunch)]
struct Roll {
    totals: Words,
    rows: u32,
}

#[cube]
impl Roll {
    fn enter(&mut self, row: u32, amount: Ticks) {
        self.totals
            .set_amount(row * comptime!(TICK_WORDS as u32), amount);
    }

    fn through(&self, row: u32) -> Ticks {
        self.totals.amount(row * comptime!(TICK_WORDS as u32))
    }

    fn before(&self, row: u32) -> Ticks {
        select(row == 0, zero(), self.through(max(row, 1) - 1))
    }

    fn total(&self) -> Ticks {
        self.through(self.rows - 1)
    }

    fn share(&self, row: u32, amount: Ticks) -> Ticks {
        let total = maximum(self.total(), ticks(1, 0));
        minus(
            bounded_product_ratio(self.through(row), amount, total),
            bounded_product_ratio(self.before(row), amount, total),
        )
    }
}

#[derive(CubeType)]
struct Pauper {
    household: u32,
    days: u32,
}

#[cube]
impl Pauper {
    fn fuel_price(tables: &MarketTables) -> u32 {
        min(
            tables.opening_price(good_word(Good::Wood) - 1),
            ceildiv(tables.opening_price(good_word(Good::Coal) - 1), 2),
        )
    }

    fn need(&self, ledger: &Ledger<'_>, tables: &MarketTables, control: &mut [u32]) -> Ticks {
        let household = self.household;
        let living = ledger.number(Field::LivingMembers, household);
        let bread = positive(
            times32(
                food::HouseholdRation::new(ledger, household).minimum(),
                self.days,
            ),
            ledger
                .stock_with_transit(good_word(Good::Bread), household)
                .record(control),
        );
        let heat = plus(
            times(
                ledger
                    .stock_with_transit(good_word(Good::Coal), household)
                    .record(control),
                2,
            )
            .record(control),
            ledger
                .stock_with_transit(good_word(Good::Wood), household)
                .record(control),
        )
        .record(control);
        let fuel = positive(
            times32(heating::freezing_need(ledger.config, living), self.days),
            heat,
        );
        let scale = plus(
            times(bread, ledger.number(Field::FoodPrice, household)).record(control),
            times(fuel, Pauper::fuel_price(tables)).record(control),
        )
        .record(control);
        select(
            living > 0 && ledger.number(Field::LandPlots, household) == 0,
            positive(scale, ledger.value(Field::Cash, household)),
            zero(),
        )
    }
}

#[cube]
fn spare_cash(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    positive(
        ledger.value(Field::Cash, firm),
        ledger.value(Field::OperatingReserve, firm),
    )
}

#[derive(CubeType, CubeLaunch)]
struct ReliefInput {
    tables: MarketTables,
    needs: Roll,
    means: Roll,
    rates: Roll,
}

#[system(threads)]
#[access(reads(
    Actor::cash,
    Actor::food_need,
    Actor::food_price,
    Actor::goods_transit,
    Actor::inventory,
    Actor::land_plots,
    Actor::living_members,
    Actor::nutrition_need
))]
fn assess_poor(
    books: Books,
    mut control: Control,
    mut input: Config<ReliefInput>,
    members: Members,
) {
    let config = &books.config;
    let household = members.item;
    if household < config.first_firm {
        let pauper = Pauper {
            household,
            days: config.relief_days,
        };
        let need = pauper.need(
            &Ledger::new(&books.words, config),
            &input.value.tables,
            &mut control.words,
        );
        input.value.needs.enter(household, need);
    }
}

#[system(threads)]
#[access(reads(Actor::cash, Actor::operating_reserve))]
fn assess_ratepayers(books: Books, mut input: Config<ReliefInput>, members: Members) {
    let config = &books.config;
    let row = members.item;
    let firm = config.first_firm + row;
    if firm < config.actors {
        let means = spare_cash(&Ledger::new(&books.words, config), firm);
        input.value.means.enter(row, means);
    }
}

#[system(threads)]
#[access(reads(Actor::operating_reserve), writes(Actor::cash, Actor::poor_rate))]
fn levy_poor_rate(
    books: Books,
    mut control: Control,
    mut input: Config<ReliefInput>,
    members: Members,
) {
    let config = &books.config;
    let row = members.item;
    let firm = config.first_firm + row;
    if firm < config.actors {
        let mut ledger = Ledger::new(&books.words, config);
        let paid = minimum(
            input.value.means.share(row, input.value.needs.total()),
            spare_cash(&ledger, firm),
        );
        let cash = ledger.value(Field::Cash, firm);
        ledger.set(Field::Cash, firm, minus(cash, paid));
        ledger.increase(&mut control.words, Field::PoorRate, firm, paid);
        input.value.rates.enter(row, paid);
    }
}

#[system(threads)]
#[access(writes(Actor::cash, Actor::poor_relief))]
fn relieve_poor(books: Books, mut control: Control, input: Config<ReliefInput>, members: Members) {
    let config = &books.config;
    let household = members.item;
    if household < config.first_firm {
        let mut ledger = Ledger::new(&books.words, config);
        let relief = input
            .value
            .needs
            .share(household, input.value.rates.total());
        ledger.increase(&mut control.words, Field::Cash, household, relief);
        ledger.increase(&mut control.words, Field::PoorRelief, household, relief);
    }
}

pub fn relieve(host: &EconomyHost<'_>) {
    let device = host.device();
    let config = host.config();
    let width = device.workgroup();
    let households = config.first_firm as usize;
    let firms = (config.actors - config.first_firm).max(1) as usize;
    let [needs, means, rates] =
        [households, firms, firms].map(|rows| device.empty(prefix_words(device, rows)));
    let roll = |totals: &CubeTensor, rows: usize| RollLaunch {
        totals: totals.buffer_arg(),
        rows: rows as u32,
    };
    let input = || ReliefInputLaunch {
        tables: config.tables(),
        needs: roll(&needs, households),
        means: roll(&means, firms),
        rates: roll(&rates, firms),
    };
    let tiling = |rows: usize| Tiling::whole(ITEMS, rows, width);
    host.dispatch::<_, ReliefInput>(assess_poor, tiling(households), |_| input());
    host.dispatch::<_, ReliefInput>(assess_ratepayers, tiling(firms), |_| input());
    tick_prefix(device, &needs, households);
    tick_prefix(device, &means, firms);
    host.dispatch::<_, ReliefInput>(levy_poor_rate, tiling(firms), |_| input());
    tick_prefix(device, &rates, firms);
    host.dispatch::<_, ReliefInput>(relieve_poor, tiling(households), |_| input());
}

fn poor_law<C: Hosted>(context: &C) -> Gating {
    match context.world().economy.config.relief_days {
        0 => Gating::Skip,
        _ => Gating::Run,
    }
}

pub fn schedule_relief<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "relieve_poor",
            HostStage::launching(systems(), |context: &mut C| {
                relieve(&context.world().hosted()?);
                Ok(())
            })
            .touching([
                economy_config(Sharing::Read),
                market_tables(Sharing::Read),
                control(Sharing::Write),
            ]),
        )
        .within(Phase::WorkPayment, Slot::Main)
        .when(poor_law);
}

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
