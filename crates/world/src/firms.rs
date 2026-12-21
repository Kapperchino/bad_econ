use crate::configuration::HomeProduction;
use crate::fatigue::DAY_MINUTES;
use crate::legislation::workday_limit;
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
    let kind = economy.profiles.at(Ref::new(firm)).kind();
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
        economy.profiles.at(Ref::new(firm)).capacity(),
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

#[derive(CubeType)]
pub struct BusinessDay {
    open: u32,
    limit: u32,
}

#[cube]
impl BusinessDay {
    pub fn new(open: u32, customary: u32, limit: u32) -> Self {
        BusinessDay {
            open: max(open, customary),
            limit,
        }
    }

    pub fn turns(&self, shift: u32) -> u32 {
        max((2 * self.open + shift) / max(2 * shift, 1), 1)
    }

    pub fn shift(&self, labor: u32) -> u32 {
        select(
            labor > self.limit,
            min(self.limit, self.open / self.turns(self.limit)),
            labor,
        )
    }
}

#[derive(CubeType)]
pub struct Workday {
    labor: u32,
    crew: u32,
    turns: u32,
    customary_turns: u32,
    pub shift: u32,
}

#[cube]
impl Workday {
    pub fn within(limit: u32, open: u32, labor: u32, crew: u32) -> Self {
        let day = BusinessDay::new(open, labor, limit);
        let shift = day.shift(labor);
        Workday {
            labor,
            crew,
            turns: day.turns(shift),
            customary_turns: day.turns(labor),
            shift,
        }
    }

    pub fn of(ledger: &Ledger<'_>, firm: u32) -> Self {
        Workday::within(
            workday_limit(ledger.config),
            ledger.number(Field::OpeningMinutes, firm),
            ledger.number(Field::LaborMinutes, firm),
            batch_crew(ledger, firm),
        )
    }

    pub fn roster(&self, positions: u32) -> u32 {
        positions * self.turns / self.customary_turns
    }

    pub fn positions_for(&self, workers: Ticks) -> Ticks {
        CheckedTicks::ceiling_ratio(workers, self.customary_turns, self.turns).value
    }

    pub fn shortened(&self) -> bool {
        self.shift < self.labor
    }

    pub fn batch(&self) -> u32 {
        self.labor * self.crew
    }

    fn worked(&self, workers: u32) -> u64 {
        u64::cast_from(workers) * u64::cast_from(self.shift)
    }

    fn crewed(&self, workers: u32) -> u32 {
        select(self.shortened(), workers, workers - workers % self.crew)
    }

    pub fn staff(&self, batches: Ticks, banked: Ticks) -> Ticks {
        let work = positive(
            times32(batches.extract(LOW_WORD), max(self.batch(), 1)),
            banked,
        );
        CheckedTicks::ceiling_ratio(work, 1, max(self.shift, 1)).value
    }

    pub fn shifts(&self, batches: Ticks, banked: Ticks, workers: u32) -> Ticks {
        let batch = max(self.batch(), 1);
        let crewed = self.crewed(workers);
        let reachable = (native(banked) + self.worked(crewed)).div_ceil(u64::cast_from(batch));
        let target = minimum(
            batches,
            select(
                self.shortened(),
                wide(reachable),
                ticks(crewed / self.crew, 0),
            ),
        );
        minimum(self.staff(target, banked), ticks(crewed, 0))
    }

    pub fn workers_for(&self, days: Ticks) -> Ticks {
        select(
            self.shortened(),
            CheckedTicks::ceiling_ratio(days, self.labor, max(self.shift, 1)).value,
            days,
        )
    }

    pub fn packets(&self, workers: u32, finished: u32) -> u32 {
        select(self.shortened(), finished * self.crew, workers)
    }

    pub fn carried(&self, rest: Ticks) -> Ticks {
        let batch = max(self.batch(), 1);
        select(
            lt(rest, ticks(batch, 0)),
            rest,
            ticks(batch - max(self.shift, 1), 0),
        )
    }

    pub fn days_of(&self, workers: Ticks) -> Ticks {
        select(
            self.shortened(),
            ratio(workers, self.shift, max(self.labor, 1)).value,
            workers,
        )
    }

    pub fn shifts_within(&self, days: Ticks) -> Ticks {
        select(
            self.shortened(),
            ratio(days, self.labor, max(self.shift, 1)).value,
            days,
        )
    }
}

#[cube]
fn wide(value: u64) -> Ticks {
    ticks(u32::cast_from(value), u32::cast_from(value >> 32))
}

#[cube]
pub fn shift_minutes(ledger: &Ledger<'_>, firm: u32) -> u32 {
    let labor = ledger.number(Field::LaborMinutes, firm);
    BusinessDay::new(
        ledger.number(Field::OpeningMinutes, firm),
        labor,
        workday_limit(ledger.config),
    )
    .shift(labor)
}

#[cube]
pub fn batches_staffed(economy: &EconomyView<'_>, firm: u32) -> u32 {
    let ledger = &economy.ledger;
    let relieved = ceildiv(
        economy.profiles.at(Ref::new(firm)).capacity() * HandlingBatch::of(ledger, firm).daily,
        max(ledger.number(Field::OutputTicks, firm), 1),
    );
    select(
        merchant(ledger, firm) && HandlingBatch::of(ledger, firm).relieved(),
        relieved,
        staffing(economy, firm) / batch_crew(ledger, firm),
    )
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
        economy.profiles.at(Ref::new(firm)).geographic_capacity(),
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
    pub customary: u32,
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
        ShiftBudget::at(ledger, firm, cash, wage)
    }

    pub fn at(ledger: &Ledger<'_>, firm: u32, cash: Ticks, wage: u32) -> Self {
        ShiftBudget {
            cash,
            pay: wage * shift_minutes(ledger, firm),
            customary: wage * ledger.number(Field::LaborMinutes, firm),
        }
    }
}

#[derive(CubeType)]
pub struct HandlingBatch {
    pub minutes: u32,
    pub units: u32,
    pub longest: u32,
    pub daily: u32,
    turns: u32,
}

#[cube]
impl HandlingBatch {
    pub fn of(ledger: &Ledger<'_>, firm: u32) -> Self {
        let config = ledger.config;
        let customary = max(ledger.number(Field::BasicLaborMinutes, firm), 1);
        let handled = ledger.number(Field::BasicOutputTicks, firm);
        let batches = min(config.work_cap, DAY_MINUTES - config.reserved_minutes) / customary;
        let full = max(batches, 1) * customary;
        let day = BusinessDay::new(
            ledger.number(Field::OpeningMinutes, firm),
            full,
            workday_limit(config),
        );
        let shift = day.shift(full);
        let minutes = min(customary, shift);
        let units = select(
            minutes < customary,
            max(handled * minutes / customary, 1),
            handled,
        );
        let turns = select(shift < full, day.turns(shift), 1);
        let longest = max(shift / minutes, 1);
        HandlingBatch {
            minutes,
            units,
            longest,
            daily: min(batches * handled, turns * longest * units),
            turns,
        }
    }

    pub fn relieved(&self) -> bool {
        self.turns > 1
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
        .market
        .at(Ref::new(
            comptime!(crate::configuration::STORAGE_TABLE_START as u32) + good - 1,
        ))
        .value()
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
    let profile = economy.profiles.at(Ref::new(firm));
    let kind = profile.kind();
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
    let workers = profile.capacity();
    let homes = times32(
        economy.ledger.number(Field::OccupiedPlots, firm),
        economy.ledger.number(Field::OutputTicks, firm),
    );
    let capacity = select(kind.produces(Good::Housing), homes, ticks(workers, 0));
    let at_industrial_capacity = !lt(
        capacity,
        ticks(comptime!(BusinessScale::INDUSTRIAL_CAPACITY), 0),
    );
    let draw = profile.expansion_draw();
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
    times32(
        economy.profiles.at(Ref::new(firm)).capacity(),
        HandlingBatch::of(&economy.ledger, firm).daily,
    )
}

#[cube]
pub fn handling_demand(economy: &EconomyView<'_>, control: &mut [u32], firm: u32) -> Ticks {
    let ledger = &economy.ledger;
    let primary = economy.profiles.at(Ref::new(firm)).kind().bits();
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
