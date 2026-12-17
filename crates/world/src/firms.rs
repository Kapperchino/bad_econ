use crate::configuration::HomeProduction;
use crate::service::{Service, going_price};
use crate::*;
use bad_econ_domain::RetailAccount;
use bad_econ_domain::enterprise::{BusinessScale, EnterpriseModel};
use bad_econ_domain::industry::{Plant, ProductionMethod};

#[derive(Clone, Copy)]
enum PlantPart {
    Building,
    Tools,
}

impl PlantPart {
    const fn of(self, plant: Plant) -> u32 {
        match self {
            Self::Building => plant.building_work,
            Self::Tools => plant.tools,
        }
    }
}

#[cube]
fn plant_rate(method: u32, #[comptime] part: PlantPart) -> u32 {
    let mut rate = u32::new(comptime!(i64::from(part.of(Plant::HANDICRAFT))));
    #[unroll]
    for index in 0..comptime!(ProductionMethod::ALL.len()) {
        let candidate = comptime!(ProductionMethod::ALL[index]);
        rate = select(
            method == comptime!(candidate as u32),
            u32::new(comptime!(i64::from(part.of(candidate.plant())))),
            rate,
        );
    }
    rate
}

#[cube]
pub fn unit_building(ledger: &Ledger<'_>, firm: u32, method: u32) -> u32 {
    unit_crew(ledger, firm) * plant_rate(method, comptime!(PlantPart::Building))
}

#[cube]
fn equips(economy: &EconomyView<'_>, firm: u32) -> bool {
    let kind = economy.actors.kind(firm);
    !kind.is_household()
        && !kind.produces(Good::Housing)
        && !kind.produces(Good::Railway)
        && !merchant(&economy.ledger, firm)
}

#[cube]
pub fn machine_tools(economy: &EconomyView<'_>, firm: u32, units: u32, method: u32) -> u32 {
    let config = economy.ledger.config;
    let mut tools = 0u32;
    if comptime!(config.home_production == HomeProduction::Available) && equips(economy, firm) {
        tools = units
            * unit_crew(&economy.ledger, firm)
            * plant_rate(method, comptime!(PlantPart::Tools));
    }
    tools
}

#[cube]
pub fn plant_units(economy: &EconomyView<'_>, firm: u32) -> u32 {
    installed_units(economy, firm)
        + ceildiv(
            economy.ledger.number(Field::PendingCapacity, firm),
            unit_crew(&economy.ledger, firm),
        )
        + economy.ledger.number(Field::ReservedPlots, firm)
}

#[cube]
pub fn machine_shortfall(economy: &EconomyView<'_>, firm: u32) -> u32 {
    let required = machine_tools(
        economy,
        firm,
        plant_units(economy, firm),
        economy.ledger.number(Field::PlantMethod, firm),
    );
    required - min(required, economy.ledger.number(Field::InstalledTools, firm))
}

#[cube]
pub fn fitted(economy: &EconomyView<'_>, firm: u32, method: u32) -> bool {
    economy.ledger.number(Field::InstalledTools, firm)
        >= machine_tools(economy, firm, installed_units(economy, firm), method)
}

#[cube]
pub fn distributor(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseModel>(firm)
        .is(EnterpriseModel::Distributor)
}

#[cube]
pub fn merchant(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseModel>(firm)
        .is_not(EnterpriseModel::Producer)
}

#[cube]
pub fn shop(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseModel>(firm)
        .is(EnterpriseModel::Store)
}

#[cube]
pub fn construction_commitment(ledger: &Ledger<'_>, firm: u32) -> u32 {
    ledger.number(Field::ConstructionRemaining, firm) + ledger.number(Field::RequestedWork, firm)
}

#[cube]
pub fn unit_crew(ledger: &Ledger<'_>, firm: u32) -> u32 {
    max(ledger.number(Field::WorkersPerPlot, firm), 1)
}

#[cube]
pub fn installed_units(economy: &EconomyView<'_>, firm: u32) -> u32 {
    ceildiv(
        economy.actors.capacity(firm),
        unit_crew(&economy.ledger, firm),
    )
}

#[cube]
pub fn batch_crew(ledger: &Ledger<'_>, firm: u32) -> u32 {
    max(ledger.number(Field::BatchCrew, firm), 1)
}

#[cube]
pub fn batch_labor(ledger: &Ledger<'_>, firm: u32) -> u32 {
    ledger.number(Field::LaborMinutes, firm) * batch_crew(ledger, firm)
}

#[cube]
pub fn batch_payroll(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    times32(ledger.number(Field::Wage, firm), batch_labor(ledger, firm))
}

#[cube]
pub fn batches_staffed(economy: &EconomyView<'_>, firm: u32) -> u32 {
    staffing(economy, firm) / batch_crew(&economy.ledger, firm)
}

#[cube]
pub fn crew_at(ledger: &Ledger<'_>, firm: u32, output: u32) -> u32 {
    let crew = unit_crew(ledger, firm);
    let basic = max(ledger.number(Field::BasicOutputTicks, firm), 1);
    select(
        merchant(ledger, firm),
        crew,
        max(ceildiv(crew * basic, max(output, 1)), 1),
    )
}

#[cube]
pub fn staffing_at(economy: &EconomyView<'_>, firm: u32, output: u32) -> u32 {
    min(
        economy.actors.geographic_capacity(firm),
        installed_units(economy, firm) * crew_at(&economy.ledger, firm, output),
    )
}

#[cube]
pub fn staffing(economy: &EconomyView<'_>, firm: u32) -> u32 {
    staffing_at(
        economy,
        firm,
        economy.ledger.number(Field::OutputTicks, firm),
    )
}

#[derive(CubeType)]
pub struct ShiftBudget {
    pub cash: Ticks,
    pub pay: u32,
}

#[cube]
impl ShiftBudget {
    pub fn new(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Self {
        let config = ledger.config;
        let cash = positive(
            ledger.value(Field::BusinessOpeningCash, firm),
            obligation(ledger, control, firm),
        );
        let wage = match comptime!(config.bargaining.wages) {
            WageSetting::Bargained => legal_grid_rate(config),
            WageSetting::Posted => ledger.number(Field::Wage, firm),
        };
        ShiftBudget {
            cash,
            pay: wage * ledger.number(Field::LaborMinutes, firm),
        }
    }
}

#[cube]
pub fn obligation(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
    plus(
        ledger.value(Field::RentArrears, firm),
        select(
            ledger.number(Field::LaborMinutes, firm) == 0,
            zero(),
            ledger.value(Field::PremisesRent, firm),
        ),
    )
    .record(control)
}

#[cube]
pub fn premises_rent(economy: &EconomyView<'_>, firm: u32) -> Ticks {
    times32(
        installed_units(economy, firm),
        economy.ledger.config.firm_rent,
    )
}

#[cube]
pub fn storage_decilitres(config: &EconomyConfig, good: u32) -> u32 {
    config
        .market_table
        .get(comptime!(crate::configuration::STORAGE_TABLE_START as u32) + good - 1)
}

#[cube]
pub fn storage_capacity(economy: &EconomyView<'_>, firm: u32) -> Ticks {
    times32(
        installed_units(economy, firm),
        economy.ledger.number(Field::StorageSpace, firm),
    )
}

#[cube]
pub fn storage_used(economy: &EconomyView<'_>, control: &mut [u32], firm: u32) -> Ticks {
    let config = economy.ledger.config;
    let mut used = zero();
    for good in 1..Good::COUNT as u32 + 1 {
        let held = economy
            .ledger
            .stock_with_transit(good, firm)
            .record(control);
        let space = times(held, storage_decilitres(config, good)).record(control);
        used = plus(used, space).record(control);
    }
    used
}

#[cube]
pub fn expands(economy: &EconomyView<'_>, firm: u32) -> bool {
    let config = economy.ledger.config;
    let kind = economy.actors.kind(firm);
    let industrial_goods = comptime!(
        Good::ALL
            .into_iter()
            .filter(|&good| BusinessScale::industrial_producer(good))
            .fold(0u32, |mask, good| mask | (1 << good as u32))
    );
    let industrial_producer = industrial_goods & (1u32 << kind.bits()) != 0
        && economy
            .ledger
            .code::<EnterpriseModel>(firm)
            .is(EnterpriseModel::Producer);
    let workers = economy.actors.capacity(firm);
    let homes = times32(
        economy.ledger.number(Field::OccupiedPlots, firm),
        economy.ledger.number(Field::OutputTicks, firm),
    );
    let capacity = select(kind.produces(Good::Housing), homes, ticks(workers, 0));
    let at_industrial_capacity = !lt(
        capacity,
        ticks(comptime!(BusinessScale::INDUSTRIAL_CAPACITY), 0),
    );
    let draw = economy.actors.expansion_draw(firm);
    draw < select(
        industrial_producer || at_industrial_capacity,
        config.industrial_expansion,
        config.small_business_expansion,
    )
}

#[cube]
pub fn household_seller(ledger: &Ledger<'_>, firm: u32) -> bool {
    comptime!(ledger.config.store_network == StoreNetwork::Combined) || shop(ledger, firm)
}

#[cube]
fn rounded_price(precise: Ticks, control: &mut [u32]) -> Ticks {
    divide(
        plus(precise, ticks(PRICE_SCALE / 2, 0)).record(control),
        PRICE_SCALE,
    )
}

#[derive(CubeType)]
pub struct PriceQuote {
    actor: u32,
    price: Ticks,
    precise: Ticks,
}

#[cube]
impl PriceQuote {
    pub fn load(ledger: &Ledger<'_>, actor: u32) -> Self {
        PriceQuote {
            actor,
            price: ledger.value(Field::Price, actor),
            precise: ledger.value(Field::PriceQuote, actor),
        }
    }

    pub fn post(ledger: &mut Ledger<'_>, actor: u32, price: u32) {
        ledger.set(Field::PriceQuote, actor, times32(price, PRICE_SCALE));
        ledger.set_number(Field::Price, actor, price);
    }

    pub fn adjust(&self, ledger: &mut Ledger<'_>, control: &mut [u32], multiplier: u32) {
        let actor = self.actor;
        let config = ledger.config;
        let price = self.price;
        let previous = self.precise;
        let rounded = rounded_price(previous, control);
        let quote = select(
            equal(rounded, price),
            previous,
            times(price, PRICE_SCALE).record(control),
        );
        let next = divide(times(quote, multiplier).record(control), PRICE_SCALE);
        let next = minimum(
            maximum(next, times32(config.minimum_price, PRICE_SCALE)),
            times32(comptime!(PRICE_LIMIT), PRICE_SCALE),
        );
        ledger.set(Field::PriceQuote, actor, next);
        ledger.set(Field::Price, actor, rounded_price(next, control));
    }
}

#[cube]
pub fn daily_handling_capacity(economy: &EconomyView<'_>, firm: u32) -> Ticks {
    let ledger = &economy.ledger;
    let minutes = min(
        ledger.config.work_cap,
        1440u32 - ledger.config.reserved_minutes,
    );
    let batches = minutes / max(ledger.number(Field::BasicLaborMinutes, firm), 1);
    times32(
        economy.actors.capacity(firm) * batches,
        ledger.number(Field::BasicOutputTicks, firm),
    )
}

#[cube]
pub fn handling_demand(economy: &EconomyView<'_>, control: &mut [u32], firm: u32) -> Ticks {
    let ledger = &economy.ledger;
    let primary = economy.actors.kind(firm).bits();
    let stock = ledger.good_value(GoodAccount::Inventory, primary, firm);
    let demand = maximum(ledger.value(Field::Demand, firm), ticks(1, 0));
    let mut total = minimum(stock, demand);
    for good in 1..Good::COUNT as u32 + 1 {
        if good != primary {
            let forecast = ledger.value_at(
                LedgerField::retail(ledger.config, good, comptime!(RetailAccount::Demand)),
                firm,
            );
            let stock = ledger.good_value(GoodAccount::Inventory, good, firm);
            total = plus(total, minimum(stock, maximum(forecast, ticks(1, 0)))).record(control);
        }
    }
    total
}

#[cube]
pub fn tools_cost(tables: &MarketTables, units: u32) -> Ticks {
    let quote = tables.tools_quote();
    times32(
        units,
        select(
            quote == u32::MAX,
            tables.opening_price(comptime!(Good::Tools as u32 - 1)),
            quote,
        ),
    )
}

#[cube]
pub fn capital_commitment(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    firm: u32,
) -> Ticks {
    plus(
        cost(
            economy.ledger.config,
            construction_commitment(&economy.ledger, firm),
        ),
        tools_cost(tables, machine_shortfall(economy, firm)),
    )
    .record(control)
}

#[cube]
pub fn construction_price(config: &EconomyConfig) -> u32 {
    going_price(config, comptime!(Service::Construction))
}

#[cube]
pub fn cost(config: &EconomyConfig, units: u32) -> Ticks {
    times32(units, construction_price(config))
}
