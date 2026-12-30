pub mod opening;

use crate::market::{
    demand::trial_packet,
    eligibility::{Marketplace, Trader},
    patronage::Patronage,
};
use crate::*;
use bad_econ_agents::production::handicrafts;
use bad_econ_core::{
    proven, system,
    system::Clock,
    table::{At, Reading},
};
use bad_econ_domain::{Economy, codes::word_codes};
use bad_econ_world::{
    business::{self, ShiftBudget, Workday},
    columns::INPUT_SLOTS,
    crews::Roster,
    host::Control,
    purses::{Fortune, Wallets},
    sidelines::sells_on_the_side,
    stock::{consume_final, each_good, return_input, use_input},
    tables::{
        Actor, ActorRow, ActorView, Actors, FirmRow, FirmView, Firms, InputTicks, Inputs,
        Portfolios, Refusal, RefusalView, Refusals,
    },
};

const CONSTRUCTION_KIND: u32 = Good::Construction as u32;

word_codes! {
    #[derive(Clone, Copy)]
    enum PriceSetting {
        Product = 0,
        Merchant = 1 => MERCHANT_WORD,
        Service = 2 => SERVICE_WORD,
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    enum RevenueSource {
        Sales = 0,
        Rentals = 1 => RENTALS_WORD,
        Railway = 2 => RAILWAY_WORD,
        Merchant = 3 => MERCHANT_WORD,
    }
}

#[system(over = Actor)]
pub fn produce_batches(mut firm: ActorRow, config: EconomyConfig, profiles: Profiles<Reading>) {
    let kind = profiles.at(Ref::beside(firm.id())).kind();
    let day = Workday::of(&config, &firm.view());
    if kind.produces(Good::Railway) {
        let hired = firm.plan().extract(LOW_WORD) - firm.slots().extract(LOW_WORD);
        firm.set_batch_work(positive(firm.batch_work(), times32(hired, day.shift)));
    } else {
        finish_batches(&mut firm, &day);
    }
}

#[derive(CubeType)]
struct Material {
    good: u32,
    rate: u32,
    held: Ticks,
}

#[cube]
impl Material {
    fn at(firm: &ActorView, slot: u32) -> Self {
        let good = firm.inputs(At::<Inputs>::new(slot)).extract(LOW_WORD);
        let required = firm
            .input_ticks(At::<InputTicks>::new(slot))
            .extract(LOW_WORD);
        let rate = select(good > 0, required, 0);
        let mut held = zero();
        if rate > 0 {
            held = firm.inventory(each_good(good));
        }
        Material { good, rate, held }
    }

    fn spend(&self, firm: &mut ActorRow, amount: Ticks) {
        if !equal(amount, zero()) {
            use_input(firm, self.good, amount);
        }
    }
}

const _: () = assert!(INPUT_SLOTS == 2);

#[derive(CubeType)]
struct Batch {
    count: u32,
    first: Ticks,
    second: Ticks,
    carried: Ticks,
    output: Ticks,
}

#[proven(
    result.first == result.count * first_rate,
    result.second == result.count * second_rate,
    result.output == result.count * yield_per_batch,
    result.first <= first,
    result.second <= second,
    work == result.carried + result.count * labor
)]
fn plan_batch(
    work: Ticks,
    labor: u32,
    first: Ticks,
    first_rate: u32,
    second: Ticks,
    second_rate: u32,
    yield_per_batch: u32,
) -> Batch {
    let staffed = capacity(work, labor);
    let supplied = capacity(first, first_rate);
    let equipped = capacity(second, second_rate);
    let materials = least(supplied, equipped);
    let count = least(staffed, materials);
    let spent = product(count, labor);
    let carried = minus(work, spent);
    let one = product(count, first_rate);
    let two = product(count, second_rate);
    let output = product(count, yield_per_batch);
    Batch {
        count,
        first: one,
        second: two,
        carried,
        output,
    }
}

#[cube]
fn finish_batches(firm: &mut ActorRow, day: &Workday) {
    let first = Material::at(&firm.view(), 0u32);
    let second = Material::at(&firm.view(), 1u32);
    let plan = plan_batch(
        firm.batch_work(),
        max(day.batch(), 1),
        first.held,
        first.rate,
        second.held,
        second.rate,
        firm.output_ticks().extract(LOW_WORD),
    );
    first.spend(firm, plan.first);
    second.spend(firm, plan.second);
    firm.add_pipeline(plan.output);
    firm.set_batches_finished(ticks(plan.count, 0));
    firm.set_batch_work(day.carried(plan.carried));
}

#[system(over = Actor)]
pub fn plan_production(
    mut actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    firms: Firms,
    tables: MarketTables,
    portfolios: Portfolios,
    networks: routing::Networks,
    actors: Actors,
    mut control: Control,
    clock: Clock,
) {
    let day = clock.day();
    let control = &mut control.words;
    let kind = profiles.at(Ref::beside(actor.id())).kind();
    let previous = employment::PlannedCrew::of(&actor.view());
    if !kind.is_household() {
        let cash = actor.cash();
        let rent = actor.rental_income();
        actor.set_business_opening_cash(cash);
        actor.set_business_opening_rent(rent);
    }
    if kind.produces(Good::Railway) {
        employment::post_wage(&config, &mut actor, control);
        routing::offer_crew_jobs(&config, &profiles, &networks, &actors, &mut actor, control);
    }
    if kind.is_trading_firm() {
        if milling::historical(&config, &profiles, &actor.view()) {
            milling::select_method(&config, &profiles, &mut actor, day);
        } else if comptime!(config.home_production == HomeProduction::Available) {
            enterprises::select_method(&config, &profiles, &mut actor, control);
        }
        let planned = if business::merchant(&actor.view()) {
            let mut retail = firms.beside(&actor);
            market::earmarks::earmark_restocking(
                &Marketplace::new(&tables, &config, &profiles),
                &Trader::new(actor.view(), retail.view()),
                &mut retail,
                day,
                control,
            );
            market::distribution::plan_shifts(
                &portfolios,
                &config,
                &profiles,
                &mut actor,
                &retail.view(),
                day,
                control,
            )
        } else {
            producer_shifts(&config, &profiles, &mut actor, day, control)
        };
        let planned = select(eligibility::operating(&actor.view()), planned, zero());
        actor.set_slots(planned);
        actor.set_plan(planned);
    }
    employment::bid_for_vacancies(&config, &profiles, &mut actor, day, &previous, control);
}

#[cube]
fn producer_shifts(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    day: u32,
    control: &mut [u32],
) -> Ticks {
    let kind = profiles.at(Ref::beside(firm.id())).kind();
    let good = kind.bits();
    employment::post_wage(config, firm, control);
    let firm = firm.view();
    let date = farming::CropCalendar::new(config).on(day);
    let mut demand = firm.demand();
    if kind.produces_staple() {
        demand = farming::production_target(control, demand);
    }
    let firms = profiles.at(Ref::beside(firm.id())).firms();
    let mut desired = proposed_starts(
        KernelStarts {
            coverage: u32::cast_from(config.coverage),
            demand,
            finished: firm.inventory(each_good(good)),
            pipeline: firm.pipeline(),
        },
        control,
    );
    if kind.produces(Good::Construction) {
        desired = demand;
    }
    if farming::is_farm(&firm, good) {
        desired = date.starts(config, &firm, good, control);
    }
    let quotient = divide_up(desired, firm.output_ticks().extract(LOW_WORD), control);
    let mut planned = minimum(
        maximum(quotient, trial_packet(config, &firm, good, firms)),
        ticks(milling::daily_batches(config, profiles, &firm, day), 0),
    );
    for slot in 0u32..INPUT_SLOTS {
        let input = firm.inputs(At::<Inputs>::new(slot)).extract(LOW_WORD);
        let amount = firm
            .input_ticks(At::<InputTicks>::new(slot))
            .extract(LOW_WORD);
        if input > 0 && amount > 0 {
            planned = minimum(planned, divide(firm.inventory(each_good(input)), amount));
        }
    }
    let budget = ShiftBudget::of(config, &firm, control);
    let funded = date.funded_shifts(config, &firm, good, &budget, control);
    let shifts = Workday::of(config, &firm);
    let roster = shifts.roster(milling::positions(config, profiles, &firm));
    shifts.shifts(
        planned,
        firm.batch_work(),
        minimum(funded, ticks(roster, 0)).extract(LOW_WORD),
    )
}

#[system(over = Actor)]
pub fn finish_work(
    mut actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    roster: Roster,
    wallets: Wallets,
    mut control: Control,
    clock: Clock,
) {
    let day = clock.day();
    let control = &mut control.words;
    let mut retail = firms.beside(&actor);
    let kind = profiles.at(Ref::beside(actor.id())).kind();
    actor.set_cartage_minutes(zero());
    if kind.produces(Good::Railway) {
        let crew = actor.plan().extract(LOW_WORD) - actor.slots().extract(LOW_WORD);
        let shift = business::shift_minutes(&config, &actor.view());
        actor.set_crew_minutes(ticks(crew * shift, 0));
        actor.set_pipeline(zero());
    }
    if kind.is_household() {
        employment::finish_day(&config, &profiles, &actors, &roster, &mut actor, control);
    }
    if kind.produces(Good::Grain) {
        farming::offer_wheat(&config, &mut actor, kind.bits(), day, control);
        farming::quote_fodder(&actor.view(), &mut retail, kind.bits());
        handicrafts::open_quotes(&tables, &profiles, &actor.view(), &mut retail);
    }
    if business::merchant(&actor.view()) {
        market::distribution::open_trading(&tables, &profiles, &mut actor, &mut retail, control);
        let services = actor.pipeline();
        let services = property::scale_output(&mut actor, services, control);
        actor.set_retail_open(services);
        actor.set_pipeline(zero());
    }
    if kind.produces(Good::Construction) {
        let completed = actor.pipeline();
        let available = property::scale_output(&mut actor, completed, control);
        bad_econ_world::stock::offer_construction(&mut actor, available);
        actor.add_unscaled_produced(completed);
    }
    let settled = kind.is_household() && actor.living_members().extract(LOW_WORD) > 0;
    if settled && comptime!(config.home_production == HomeProduction::Available) {
        run_home_farm(&config, &mut actor, &wallets, day, control);
    }
}

#[cube]
fn run_home_farm(
    config: &EconomyConfig,
    household: &mut ActorRow,
    wallets: &Wallets,
    day: u32,
    control: &mut [u32],
) {
    let has_kitchen = food::HomeKitchen::available(config, &household.view());
    let farm = home_production::HomeFarm::on(config, day);
    farm.open_grain_quote(config, household);
    if has_kitchen {
        let wood = each_good(good_word(Good::Wood));
        let held = household.inventory(wood);
        farm.produce(config, household, control);
        let gathered = positive(household.inventory(wood), held);
        wallets.gather_firewood(
            &household.view(),
            gathered,
            food::HouseholdRation::shopping_days(config),
        );
        farm.reserve_grain(config, household, control);
    } else {
        household.set_grain_reserve(zero());
    }
}

#[system(over = Actor)]
pub fn update_accounts(
    mut actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    firms: Firms,
    tables: MarketTables,
    refusals: Refusals,
    mut control: Control,
    clock: Clock,
) {
    let day = clock.day();
    let control = &mut control.words;
    let mut retail = firms.beside(&actor);
    let market = Marketplace::new(&tables, &config, &profiles);
    let kind = profiles.at(Ref::beside(actor.id())).kind();
    if !kind.is_household() {
        book_revenue(&profiles, &mut actor, &retail.view(), kind, control);
    }
    if kind.produces(Good::Grain) {
        handicrafts::reprice(&config, &profiles, &actor.view(), &mut retail, day);
    }
    if kind.is_household() && comptime!(config.home_production == HomeProduction::Available) {
        home_production::adjust_bread_quote(&config, &mut actor, control);
        home_production::HomeFarm::on(&config, day).close_grain_sales(&config, &mut actor, control);
    }
    if kind.produces(Good::Railway) {
        close_railway(&market, &mut actor, day, control);
    }
    if kind.is_trading_firm() {
        let refusal = refusals.at(Ref::<Refusal>::beside(actor.id()));
        close_trading_firm(&market, &mut actor, &mut retail, &refusal, day, control);
    }
}

#[cube]
fn book_revenue(
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    retail: &FirmView,
    kind: Code<ActorKind>,
    control: &mut [u32],
) {
    let business = code_word::<RevenueSource>(RevenueSource::Rentals)
        * u32::cast_from(kind.produces(Good::Housing))
        + code_word::<RevenueSource>(RevenueSource::Railway)
            * u32::cast_from(kind.produces(Good::Railway));
    let source = Code::<RevenueSource>::select(
        business::merchant(&firm.view()),
        Code::<RevenueSource>::of(RevenueSource::Merchant),
        Code::<RevenueSource>::load(business),
    );
    let revenue = match source.bits() {
        RevenueSource::MERCHANT_WORD => firm.business_revenue(),
        RevenueSource::RAILWAY_WORD => zero(),
        RevenueSource::RENTALS_WORD => minus(firm.rental_income(), firm.business_opening_rent()),
        _ => {
            let product = times(firm.sales(), firm.price().extract(LOW_WORD)).record(control);
            plus(
                product,
                sideline_revenue(profiles, &firm.view(), retail, control),
            )
            .record(control)
        }
    };
    let cash = firm.cash();
    firm.set_business_closing_cash(cash);
    let carriage = routing::operator_revenue(&firm.view(), control);
    firm.set_business_revenue(plus(revenue, carriage).record(control));
}

#[cube]
fn sideline_revenue(
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    retail: &FirmView,
    control: &mut [u32],
) -> Ticks {
    let mut revenue = zero();
    for good in [Good::Fodder as u32, Good::Wood as u32, Good::Tools as u32] {
        if sells_on_the_side(profiles, firm, good) {
            let at = each_good(good);
            let price = retail.retail_quote(at).extract(LOW_WORD);
            let sales = times(retail.retail_sold(at), price).record(control);
            revenue = plus(revenue, sales).record(control);
        }
    }
    revenue
}

#[cube]
fn close_railway(market: &Marketplace<'_>, railway: &mut ActorRow, day: u32, control: &mut [u32]) {
    let config = market.config;
    let book = routing::cartage::haulage_book(config, &railway.view());
    book.reprice(market.tables, config, railway, control);
    let forecast = blend(
        railway.demand(),
        ticks(
            routing::operator_workload(
                &railway.view(),
                market.profiles.at(Ref::beside(railway.id())).firms(),
            ),
            0,
        ),
        config.forecast_weight,
        control,
    );
    railway.set_demand(forecast);
    enterprises::reserve_operating_costs(market.tables, config, market.profiles, railway, control);
    employment::adjust_wage(config, market.profiles, railway, day, control);
    if comptime!(config.home_production == HomeProduction::Available) {
        enterprises::advance_lifecycle(
            market.tables,
            config,
            market.profiles,
            railway,
            day,
            control,
        );
    }
}

#[cube]
fn close_trading_firm(
    market: &Marketplace<'_>,
    firm: &mut ActorRow,
    retail: &mut FirmRow,
    refusal: &RefusalView,
    day: u32,
    control: &mut [u32],
) {
    let tables = market.tables;
    let config = market.config;
    let profiles = market.profiles;
    let kind = profiles.at(Ref::beside(firm.id())).kind();
    let good = kind.bits();
    let dealer = business::merchant(&firm.view());
    if comptime!(config.home_production == HomeProduction::Available) {
        let packets = Workday::of(config, &firm.view()).packets(
            firm.plan().extract(LOW_WORD) - firm.slots().extract(LOW_WORD),
            firm.batches_finished().extract(LOW_WORD),
        );
        let capacity = profiles.at(Ref::beside(firm.id())).capacity();
        let packets = select(dealer, min(packets, capacity), packets);
        enterprises::maintain_equipment(config, profiles, firm, packets);
    }
    if comptime!(config.home_production == HomeProduction::Available) || dealer {
        enterprises::advance_lifecycle(tables, config, profiles, firm, day, control);
    }
    let trader = Trader::new(firm.view(), retail.view());
    let orders = pricing::ProductOrders::of(config, &trader, good, control);
    let demand = blend(
        firm.demand(),
        orders.requested,
        config.forecast_weight,
        control,
    );
    firm.set_demand(demand);
    let target =
        pricing::inventory_target(config, profiles, &firm.view(), good, demand, day, control);
    let stock = firm.inventory(each_good(good));
    let firms = profiles.at(Ref::beside(firm.id())).firms();
    let mut excess = positive(stock, target);
    let mut shortage = zero();
    if comptime!(
        config.economy == Economy::Industrial
            && config.home_production == HomeProduction::Available
    ) && config.home.seasonal()
        && kind.produces(Good::Grain)
        && farming::is_farm(&firm.view(), good)
    {
        let days = farming::CropCalendar::new(config).on(day).days_to_harvest();
        shortage = divide(positive(target, stock), days);
        excess = divide(excess, days);
    }
    let setting = Code::<PriceSetting>::select(
        dealer,
        Code::<PriceSetting>::of(PriceSetting::Merchant),
        Code::<PriceSetting>::load(
            code_word::<PriceSetting>(PriceSetting::Service)
                * u32::cast_from(kind.produces(Good::Construction)),
        ),
    );
    match setting.bits() {
        PriceSetting::MERCHANT_WORD => {
            market::distribution::close_trading(
                tables, config, profiles, firm, retail, day, control,
            );
        }
        PriceSetting::SERVICE_WORD => {
            let book = market::services::construction_book(&firm.view());
            book.reprice(tables, config, firm, control);
        }
        _ => {
            pricing::reprice_output(
                tables,
                config,
                firm,
                &orders,
                &pricing::Balance {
                    excess,
                    shortage,
                    demand,
                },
                &Patronage::of(firms, &orders, refusal),
                control,
            );
        }
    }
    enterprises::reserve_operating_costs(tables, config, profiles, firm, control);
    employment::adjust_wage(config, profiles, firm, day, control);
}

#[system(over = Actor)]
pub fn close_production(
    mut actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    wallets: Wallets,
    mut control: Control,
    clock: Clock,
) {
    let day = clock.day();
    let control = &mut control.words;
    let kind = profiles.at(Ref::beside(actor.id())).kind();
    match kind.bits() {
        ActorKind::HOUSEHOLD_WORD => {
            let fortune = wallets.look(&actor.view());
            close_household(&config, &mut actor, &fortune, &wallets, day, control)
        }
        self::CONSTRUCTION_KIND => close_construction(&mut actor, control),
        _ => {
            let date = farming::CropCalendar::new(&config).on(day);
            let completed = actor.pipeline();
            let output = date.finish(&config, &mut actor, kind.bits(), completed, control);
            actor.set_finished_today(output.finished);
            actor.add_unscaled_produced(output.unscaled);
            bad_econ_world::stock::finish(&mut actor, each_good(kind.bits()), output.finished);
            actor.set_pipeline(zero());
        }
    }
}

#[cube]
fn close_household(
    config: &EconomyConfig,
    household: &mut ActorRow,
    fortune: &Fortune,
    wallets: &Wallets,
    day: u32,
    control: &mut [u32],
) {
    let paid = home_production::PaidWork::of(&household.view(), control);
    let income = blend(
        household.income_forecast(),
        times(paid.earnings, POLICY_SCALE).record(control),
        POLICY_SCALE / REVIEW_DAYS,
        control,
    );
    household.set_income_forecast(income);
    if config.heating_per_person > 0 {
        consumption::HeatingDemand::of(config, &household.view()).serve(config, household, wallets);
    }
    eat(config, household, wallets);
    if comptime!(config.economy == Economy::Industrial) {
        wear_durables(config, household, fortune, day);
    }
    let previous = household.fatigue().extract(LOW_WORD);
    let work = paid.minutes;
    let workers = match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(
            household.eligible_workers().extract(LOW_WORD)
                + household.medical_officers().extract(LOW_WORD),
            1,
        ),
        HouseholdMembers::Single => 1u32,
    };
    let home = household.home_minutes().extract(LOW_WORD);
    let research = household.research_minutes().extract(LOW_WORD);
    let exertion = match comptime!(config.household_members) {
        HouseholdMembers::Multiple => (work + home + research) / workers,
        HouseholdMembers::Single => work + research,
    };
    let fatigue = config.fatigue.next(previous, work, exertion);
    household.set_fatigue(ticks(fatigue, 0));
}

#[cube]
fn eat(config: &EconomyConfig, household: &mut ActorRow, wallets: &Wallets) {
    let bread_at = each_good(good_word(Good::Bread));
    let bread = household.inventory(bread_at);
    let need = household.food_need();
    let ration = food::HouseholdRation::of(&household.view());
    let consumed = wallets.eat(&household.view(), bread, &ration.meals(config));
    consume_final(household, good_word(Good::Bread), consumed);
    household.add_consumed(consumed);
    household.set_shortage(minus(need, consumed));
}

#[cube]
fn wear_durables(config: &EconomyConfig, household: &mut ActorRow, fortune: &Fortune, day: u32) {
    let turn = day + household.id().row();
    let members = households::consumers(config, &household.view());
    let inhabited = household.living_members().extract(LOW_WORD) > 0;
    for good in 1..Good::COUNT as u32 + 1 {
        let interval = config.market.at(Ref::new(good - 1)).value();
        let scaled = consumption::scaled_luxury(config, good);
        if interval > 1 && inhabited {
            let stock = household.inventory(each_good(good));
            let due = select(
                scaled,
                members,
                fortune.taking_turns(members, turn, interval),
            );
            let used = consumption::durable_use(config, due, stock, good, turn);
            consume_final(household, good, used);
        }
    }
}

#[cube]
fn close_construction(builder: &mut ActorRow, control: &mut [u32]) {
    let unused = builder.pipeline();
    if !equal(unused, zero()) {
        let batches = builder.batches_finished().extract(LOW_WORD);
        let available = plus(unused, builder.sales()).record(control);
        for input in 0u32..INPUT_SLOTS {
            let good = builder.inputs(At::<Inputs>::new(input)).extract(LOW_WORD);
            if good > 0 {
                let reserved = batches
                    * builder
                        .input_ticks(At::<InputTicks>::new(input))
                        .extract(LOW_WORD);
                let refund = ratio(unused, reserved, available.extract(LOW_WORD)).record(control);
                return_input(builder, good, refund);
            }
        }
    }
    bad_econ_world::stock::close_construction(builder, each_good(good_word(Good::Construction)));
}

#[system(over = Actor)]
pub fn collect_firm_rent(
    mut firm: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
) {
    rent::settle_firm_rent(&config, &profiles, &mut firm, &mut control.words);
}

#[system(over = Actor)]
pub fn collect_household_rent(
    mut household: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    wallets: Wallets,
    roster: Roster,
    mut control: Control,
) {
    let landlord = rent::landlord_of(&actors, &household.view());
    rent::settle_household_rent(
        &config,
        &profiles,
        &mut household,
        &landlord,
        &actors,
        &wallets,
        &roster,
        &mut control.words,
    );
}
