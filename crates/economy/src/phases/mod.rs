pub mod actors;
pub mod opening;

use crate::market::{
    demand::trial_packet,
    eligibility::{Marketplace, Trader},
    news::Board,
};
use crate::*;
use bad_econ_agents::production::handicrafts::{self, Crafts};
use bad_econ_core::table::{At, Reading, Unique};
use bad_econ_domain::{Economy, codes::word_codes, handicrafts::Handicraft};
use bad_econ_world::{
    business::{self, ShiftBudget, Workday},
    columns::INPUT_SLOTS,
    sidelines::sells_on_the_side,
    stock::{consume_final, each_good, return_input, use_input},
    tables::{
        Actor, ActorRow, ActorView, Actors, FirmRow, FirmView, Firms, InputTicks, Inputs,
        Portfolios, Regions,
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

#[cube]
pub fn run_batches(config: &EconomyConfig, firm: &mut ActorRow) {
    let day = Workday::of(config, &firm.view());
    let batch = max(day.batch(), 1);
    let banked = firm.batch_work();
    let mut batches = divide(banked, batch).extract(LOW_WORD);
    for slot in 0u32..INPUT_SLOTS {
        let good = firm.inputs(At::<Inputs>::new(slot)).extract(LOW_WORD);
        let amount = firm
            .input_ticks(At::<InputTicks>::new(slot))
            .extract(LOW_WORD);
        if good > 0 && amount > 0 {
            let stocked = divide(firm.inventory(each_good(good)), amount);
            batches = min(
                batches,
                minimum(stocked, ticks(batches, 0)).extract(LOW_WORD),
            );
        }
    }
    for slot in 0u32..INPUT_SLOTS {
        let good = firm.inputs(At::<Inputs>::new(slot)).extract(LOW_WORD);
        let amount = firm
            .input_ticks(At::<InputTicks>::new(slot))
            .extract(LOW_WORD);
        if good > 0 && amount > 0 && batches > 0 {
            let stock = firm.inventory(each_good(good));
            use_input(firm, good, stock, times32(amount, batches));
        }
    }
    let output = firm.output_ticks().extract(LOW_WORD);
    firm.add_pipeline(times32(output, batches));
    firm.set_batches_finished(ticks(batches, 0));
    firm.set_batch_work(day.carried(minus(banked, times32(batch, batches))));
}

#[cube]
fn plan_day(
    market: &Marketplace<'_>,
    portfolios: &Portfolios,
    networks: &routing::Networks,
    actor: &mut ActorRow,
    retail: &mut FirmRow,
    day: u32,
    control: &mut [u32],
) {
    let config = market.config;
    let profiles = market.profiles;
    let kind = profiles.at(Ref::beside(actor.id())).kind();
    let previous = employment::PlannedCrew::of(&actor.view());
    if !kind.is_household() {
        let cash = actor.cash();
        let rent = actor.rental_income();
        actor.set_business_opening_cash(cash);
        actor.set_business_opening_rent(rent);
    }
    if kind.produces(Good::Railway) {
        employment::post_wage(config, actor, control);
        routing::offer_crew_jobs(config, profiles, networks, actor, control);
    }
    if kind.is_trading_firm() {
        if milling::historical(config, profiles, &actor.view()) {
            milling::select_method(config, profiles, actor, day);
        } else if comptime!(config.home_production == HomeProduction::Available) {
            enterprises::select_method(config, profiles, actor, control);
        }
        let planned = if business::merchant(&actor.view()) {
            let trader = Trader::new(actor.view(), retail.view());
            market::earmarks::earmark_restocking(market, &trader, retail, day, control);
            market::distribution::plan_shifts(
                portfolios,
                config,
                profiles,
                actor,
                &retail.view(),
                day,
                control,
            )
        } else {
            producer_shifts(config, profiles, actor, day, control)
        };
        let operating = actor
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating);
        let planned = select(operating, planned, zero());
        actor.set_slots(planned);
        actor.set_plan(planned);
    }
    employment::bid_for_vacancies(config, actor, kind.bits(), day, &previous, control);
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
        maximum(quotient, trial_packet(config, &firm, good)),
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

#[derive(CubeType)]
struct Neighbors<'a> {
    actors: &'a Actors,
    firms: &'a Firms,
    regions: &'a Regions,
    board: &'a Board,
    crafts: &'a Crafts,
}

#[cube]
impl<'a> Neighbors<'a> {
    fn new(
        actors: &'a Actors,
        firms: &'a Firms,
        regions: &'a Regions,
        board: &'a Board,
        crafts: &'a Crafts,
    ) -> Self {
        Neighbors::<'a> {
            actors,
            firms,
            regions,
            board,
            crafts,
        }
    }
}

#[cube]
fn finish_day(
    market: &Marketplace<'_>,
    neighbors: &Neighbors<'_>,
    actor: &mut ActorRow,
    retail: &mut FirmRow,
    day: u32,
    control: &mut [u32],
) {
    let config = market.config;
    let profiles = market.profiles;
    let kind = profiles.at(Ref::beside(actor.id())).kind();
    actor.set_cartage_minutes(zero());
    if kind.produces(Good::Railway) {
        let crew = actor.plan().extract(LOW_WORD) - actor.slots().extract(LOW_WORD);
        let shift = business::shift_minutes(config, &actor.view());
        actor.set_crew_minutes(ticks(crew * shift, 0));
        actor.set_pipeline(zero());
        actor.set_batch_work(zero());
    }
    if kind.is_household() {
        employment::finish_day(config, profiles, neighbors.actors, actor, control);
    }
    if kind.produces(Good::Grain) {
        farming::offer_wheat(config, actor, kind.bits(), day, control);
        farming::quote_fodder(&actor.view(), retail, kind.bits());
        handicrafts::open_quotes(market.tables, profiles, &actor.view(), retail);
    }
    if business::merchant(&actor.view()) {
        market::distribution::open_trading(market.tables, profiles, actor, retail, control);
        let services = actor.pipeline();
        let services = property::scale_output(actor, services, control);
        actor.set_retail_open(services);
        actor.set_pipeline(zero());
    }
    if kind.produces(Good::Construction) {
        let completed = actor.pipeline();
        let available = property::scale_output(actor, completed, control);
        actor.set_pipeline(available);
        actor.set_finished_today(available);
        actor.add_produced(available);
        actor.add_unscaled_produced(completed);
    }
    let settled = kind.is_household() && actor.living_members().extract(LOW_WORD) > 0;
    if settled && comptime!(config.home_production == HomeProduction::Available) {
        expand_owned_firm(market, neighbors, &actor.view(), control);
        run_home_farm(config, actor, day, control);
        equip_owned_firm(market, neighbors, actor, day);
        practise_crafts(market, neighbors, actor, day);
    }
    if settled {
        raise_own_workshop(market, neighbors, actor);
    }
}

#[cube]
fn run_home_farm(config: &EconomyConfig, household: &mut ActorRow, day: u32, control: &mut [u32]) {
    let has_kitchen = food::HomeKitchen::available(config, &household.view());
    let farm = home_production::HomeFarm::on(config, day);
    farm.open_grain_quote(config, household);
    if has_kitchen {
        farm.produce(config, household, control);
        farm.reserve_grain(config, household, control);
    } else {
        household.set_grain_reserve(zero());
    }
}

#[cube]
fn expand_owned_firm(
    market: &Marketplace<'_>,
    neighbors: &Neighbors<'_>,
    owner: &ActorView,
    control: &mut [u32],
) {
    let owned = owner.investment_firm().extract(LOW_WORD);
    if owned > 0 {
        let venture = solely_owned(owned - 1);
        let mut firm = neighbors.actors.claim(venture);
        let growth = enterprises::Expansion::plan(
            market.tables,
            market.config,
            market.profiles,
            &firm.view(),
            &neighbors.firms.of(venture.target()),
            control,
        );
        enterprises::expand(
            market.config,
            market.profiles,
            neighbors.regions,
            owner.id().row(),
            &mut firm,
            &growth,
        );
    }
}

#[cube]
fn equip_owned_firm(
    market: &Marketplace<'_>,
    neighbors: &Neighbors<'_>,
    owner: &mut ActorRow,
    day: u32,
) {
    let owned = owner.investment_firm().extract(LOW_WORD);
    let home = market.profiles.at(Ref::beside(owner.id())).location();
    if owned > 0 && !neighbors.board.names_seller(home, Good::Tools, day) {
        let mut firm = neighbors.actors.claim(solely_owned(owned - 1));
        property::bring_tools(market.config, market.profiles, &mut firm, owner);
    }
}

#[cube]
fn practise_crafts(
    market: &Marketplace<'_>,
    neighbors: &Neighbors<'_>,
    farmer: &mut ActorRow,
    day: u32,
) {
    let owned = farmer.investment_firm().extract(LOW_WORD);
    let turn = day + farmer.id().row();
    if owned > 0 && turn.is_multiple_of(comptime!(Handicraft::DAYS_APART)) {
        let mut farm = neighbors.actors.claim(solely_owned(owned - 1));
        handicrafts::practise(neighbors.crafts, market.profiles, &mut farm, farmer);
    }
}

#[cube]
fn raise_own_workshop(market: &Marketplace<'_>, neighbors: &Neighbors<'_>, owner: &mut ActorRow) {
    let owned = owner.investment_firm().extract(LOW_WORD);
    if owned > 0 {
        let mut firm = neighbors.actors.claim(solely_owned(owned - 1));
        let trade = market.profiles.at(Ref::beside(firm.id())).kind();
        if trade.produces(Good::Construction) {
            property::build_by_hand(market.config, &mut firm, owner);
        }
    }
}

#[cube]
fn solely_owned(firm: u32) -> Unique<Actor> {
    Unique::<Actor>::assume(Ref::<Actor>::new(firm))
}

#[cube]
fn close_accounts(
    market: &Marketplace<'_>,
    actor: &mut ActorRow,
    retail: &mut FirmRow,
    day: u32,
    control: &mut [u32],
) {
    let config = market.config;
    let kind = market.profiles.at(Ref::beside(actor.id())).kind();
    if !kind.is_household() {
        book_revenue(market.profiles, actor, &retail.view(), kind, control);
    }
    if kind.produces(Good::Grain) {
        handicrafts::reprice(config, market.profiles, &actor.view(), retail, day);
    }
    if kind.is_household() && comptime!(config.home_production == HomeProduction::Available) {
        home_production::adjust_bread_quote(config, actor, control);
        home_production::HomeFarm::on(config, day).close_grain_sales(config, actor, control);
    }
    if kind.produces(Good::Railway) {
        close_railway(market, actor, day, control);
    }
    if kind.is_trading_firm() {
        close_trading_firm(market, actor, retail, day, control);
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
        ticks(routing::operator_workload(&railway.view()), 0),
        config.forecast_weight,
        control,
    );
    railway.set_demand(forecast);
    enterprises::reserve_operating_costs(market.tables, config, market.profiles, railway, control);
    employment::adjust_wage(config, railway, day, control);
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
        enterprises::maintain_equipment(config, firm, packets);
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
    let mut excess = positive(stock, target);
    let mut unfilled = orders.unfilled;
    if comptime!(
        config.economy == Economy::Industrial
            && config.home_production == HomeProduction::Available
    ) && config.home.seasonal()
        && kind.produces(Good::Grain)
        && farming::is_farm(&firm.view(), good)
    {
        let days = farming::CropCalendar::new(config).on(day).days_to_harvest();
        let shortage = divide(positive(target, stock), days);
        excess = divide(excess, days);
        unfilled = maximum(unfilled, shortage);
    }
    let positive_sign = !lt(unfilled, excess);
    let magnitude = select(
        positive_sign,
        minus(unfilled, excess),
        minus(excess, unfilled),
    );
    let denominator = maximum(demand, ticks(1, 0));
    let scaled = fraction_index(magnitude, denominator) * config.price_response / POLICY_SCALE;
    let table_index = select(
        positive_sign,
        PRICE_INDEX_LIMIT + scaled,
        PRICE_INDEX_LIMIT - scaled,
    );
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
                excess,
                tables.multiplier(table_index),
                control,
            );
        }
    }
    enterprises::reserve_operating_costs(tables, config, profiles, firm, control);
    employment::adjust_wage(config, firm, day, control);
}

#[cube]
fn close_day(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actor: &mut ActorRow,
    day: u32,
    control: &mut [u32],
) {
    let kind = profiles.at(Ref::beside(actor.id())).kind();
    match kind.bits() {
        ActorKind::HOUSEHOLD_WORD => close_household(config, actor, day, control),
        self::CONSTRUCTION_KIND => close_construction(actor, control),
        _ => {
            let date = farming::CropCalendar::new(config).on(day);
            let completed = actor.pipeline();
            let output = date.finish(config, actor, kind.bits(), completed, control);
            actor.set_finished_today(output.finished);
            actor.add_unscaled_produced(output.unscaled);
            actor.add_inventory(each_good(kind.bits()), output.finished);
            actor.add_produced(output.finished);
            actor.set_pipeline(zero());
        }
    }
}

#[cube]
fn close_household(
    config: &EconomyConfig,
    household: &mut ActorRow,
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
        consumption::HeatingDemand::of(config, &household.view()).serve(config, household, control);
    }
    eat(config, household);
    if comptime!(config.economy == Economy::Industrial) {
        wear_durables(config, household, day);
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
fn eat(config: &EconomyConfig, household: &mut ActorRow) {
    let bread_at = each_good(good_word(Good::Bread));
    let bread = household.inventory(bread_at);
    let need = household.food_need();
    let reserve = food::HouseholdRation::of(&household.view()).consumption_reserve(config);
    let available = maximum(household.nutrition_need(), positive(bread, reserve));
    let consumed = minimum(minimum(bread, available), need);
    household.set_inventory(bread_at, minus(bread, consumed));
    household.add_consumed(consumed);
    household.add_goods_consumed(bread_at, consumed);
    household.set_shortage(minus(need, consumed));
}

#[cube]
fn wear_durables(config: &EconomyConfig, household: &mut ActorRow, day: u32) {
    let turn = day + household.id().row();
    let members = households::consumers(config, &household.view());
    let inhabited = household.living_members().extract(LOW_WORD) > 0;
    for good in 1..Good::COUNT as u32 + 1 {
        let interval = config.market.at(Ref::new(good - 1)).value();
        if interval > 1
            && (turn.is_multiple_of(max(interval, 1)) || consumption::scaled_luxury(config, good))
            && inhabited
        {
            let stock = household.inventory(each_good(good));
            let used = consumption::durable_use(config, members, stock, good, turn);
            consume_final(household, good, stock, used);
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
        builder.add_goods_consumed(each_good(good_word(Good::Construction)), unused);
    }
    builder.set_pipeline(zero());
}
