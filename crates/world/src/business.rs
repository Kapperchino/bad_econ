use crate::columns::{INPUT_SLOTS, cost_cell};
use crate::configuration::HomeProduction;
use crate::fatigue::DAY_MINUTES;
use crate::legislation::workday_limit;
use crate::service::{Service, going_price};
use crate::stock;
use crate::tables::{ActorRow, ActorView, FirmRow, FirmView, InputCosts, InputTicks, Inputs};
use crate::*;
use bad_econ_core::table::At;
use bad_econ_core::table::Reading;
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

#[calculation]
fn plant_rate(method: u32, #[fixed] part: PlantPart) -> u32 {
    let mut rate = const { part.of(Plant::HANDICRAFT) };
    for index in const { 0..const { ProductionMethod::ALL.len() } } {
        let candidate = const { ProductionMethod::ALL[index] };
        rate = select(
            method == const { candidate as u32 },
            const { part.of(candidate.plant()) },
            rate,
        );
    }
    rate
}

#[calculation]
fn number(value: Ticks) -> u32 {
    value.extract(LOW_WORD)
}

#[calculation]
pub fn unit_building(firm: &ActorView, method: u32) -> u32 {
    unit_crew(firm) * plant_rate(method, const { PlantPart::Building })
}

#[calculation]
fn equips(profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    let kind = profiles.at(Ref::beside(firm.id())).kind();
    !kind.is_household()
        && !kind.produces(Good::Housing)
        && !kind.produces(Good::Railway)
        && !merchant(firm)
}

#[calculation]
pub fn machine_tools(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    units: u32,
    method: u32,
) -> u32 {
    let mut tools = 0u32;
    if (const { config.home_production == HomeProduction::Available }) && equips(profiles, firm) {
        tools = units * unit_crew(firm) * plant_rate(method, const { PlantPart::Tools });
    }
    tools
}

#[calculation]
pub fn plant_units(profiles: &Profiles<Reading>, firm: &ActorView) -> u32 {
    installed_units(profiles, firm)
        + ceildiv(number(firm.pending_capacity), unit_crew(firm))
        + number(firm.reserved_plots)
}

#[calculation]
pub fn machine_shortfall(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
) -> u32 {
    let required = machine_tools(
        config,
        profiles,
        firm,
        plant_units(profiles, firm),
        number(firm.plant_method),
    );
    required - min(required, number(firm.installed_tools))
}

#[calculation]
pub fn fitted(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    method: u32,
) -> bool {
    number(firm.installed_tools)
        >= machine_tools(
            config,
            profiles,
            firm,
            installed_units(profiles, firm),
            method,
        )
}

#[calculation]
pub fn distributor(firm: &ActorView) -> bool {
    firm.code::<EnterpriseModel>()
        .is(EnterpriseModel::Distributor)
}

#[calculation]
pub fn merchant(firm: &ActorView) -> bool {
    firm.code::<EnterpriseModel>()
        .is_not(EnterpriseModel::Producer)
}

#[calculation]
pub fn shop(firm: &ActorView) -> bool {
    firm.code::<EnterpriseModel>().is(EnterpriseModel::Store)
}

#[calculation]
pub fn operating(firm: &ActorView) -> bool {
    firm.code::<EnterpriseState>()
        .is(EnterpriseState::Operating)
}

#[calculation]
pub fn construction_commitment(firm: &ActorView) -> u32 {
    number(firm.construction_remaining) + number(firm.requested_work)
}

#[calculation]
pub fn unit_crew(firm: &ActorView) -> u32 {
    max(number(firm.workers_per_plot), 1)
}

#[calculation]
pub fn installed_units(profiles: &Profiles<Reading>, firm: &ActorView) -> u32 {
    ceildiv(
        profiles.at(Ref::beside(firm.id())).capacity(),
        unit_crew(firm),
    )
}

#[calculation]
pub fn batch_crew(firm: &ActorView) -> u32 {
    max(number(firm.batch_crew), 1)
}

#[calculation]
pub fn batch_labor(firm: &ActorView) -> u32 {
    number(firm.labor_minutes) * batch_crew(firm)
}

#[calculation]
pub fn batch_payroll(firm: &ActorView) -> Ticks {
    times32(number(firm.wage), batch_labor(firm))
}

#[value]
pub struct BusinessDay {
    open: u32,
    limit: u32,
}

#[calculation]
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

#[value]
pub struct Workday {
    labor: u32,
    crew: u32,
    turns: u32,
    customary_turns: u32,
    pub shift: u32,
}

#[calculation]
impl Workday {
    pub fn of(config: &EconomyConfig, firm: &ActorView) -> Self {
        Workday::within(
            workday_limit(config),
            number(firm.opening_minutes),
            number(firm.labor_minutes),
            batch_crew(firm),
        )
    }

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
        (workers as u64) * (self.shift as u64)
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
        let reachable = quotient_up(native(banked) + self.worked(crewed), batch as u64);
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

#[calculation]
fn wide(value: u64) -> Ticks {
    ticks(value as u32, (value >> 32) as u32)
}

#[calculation]
pub fn shift_minutes(config: &EconomyConfig, firm: &ActorView) -> u32 {
    let labor = number(firm.labor_minutes);
    BusinessDay::new(number(firm.opening_minutes), labor, workday_limit(config)).shift(labor)
}

#[calculation]
pub fn batches_staffed(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
) -> u32 {
    let relieved = ceildiv(
        profiles.at(Ref::beside(firm.id())).capacity() * HandlingBatch::of(config, firm).daily,
        max(number(firm.output_ticks), 1),
    );
    select(
        merchant(firm) && HandlingBatch::of(config, firm).relieved(),
        relieved,
        staffing(profiles, firm) / batch_crew(firm),
    )
}

#[calculation]
pub fn crew_at(firm: &ActorView, output: u32) -> u32 {
    let crew = unit_crew(firm);
    let basic = max(number(firm.basic_output_ticks), 1);
    select(
        merchant(firm),
        crew,
        max(ceildiv(crew * basic, max(output, 1)), 1),
    )
}

#[calculation]
pub fn staffing_at(profiles: &Profiles<Reading>, firm: &ActorView, output: u32) -> u32 {
    min(
        profiles.at(Ref::beside(firm.id())).geographic_capacity(),
        installed_units(profiles, firm) * crew_at(firm, output),
    )
}

#[calculation]
pub fn staffing(profiles: &Profiles<Reading>, firm: &ActorView) -> u32 {
    staffing_at(profiles, firm, number(firm.output_ticks))
}

#[value]
pub struct ShiftBudget {
    pub cash: Ticks,
    pub pay: u32,
    pub customary: u32,
}

#[calculation]
impl ShiftBudget {
    pub fn of(config: &EconomyConfig, firm: &ActorView, control: &mut [u32]) -> Self {
        let cash = positive(firm.business_opening_cash, obligation(firm, control));
        let wage = match const { config.bargaining.wages } {
            WageSetting::Bargained => legal_grid_rate(config),
            WageSetting::Posted => number(firm.wage),
        };
        ShiftBudget::paying(config, firm, cash, wage)
    }

    pub fn paying(config: &EconomyConfig, firm: &ActorView, cash: Ticks, wage: u32) -> Self {
        ShiftBudget {
            cash,
            pay: wage * shift_minutes(config, firm),
            customary: wage * number(firm.labor_minutes),
        }
    }
}

#[value]
pub struct HandlingBatch {
    pub minutes: u32,
    pub units: u32,
    pub longest: u32,
    pub daily: u32,
    turns: u32,
}

#[calculation]
impl HandlingBatch {
    pub fn of(config: &EconomyConfig, firm: &ActorView) -> Self {
        let customary = max(number(firm.basic_labor_minutes), 1);
        let handled = number(firm.basic_output_ticks);
        let batches = min(config.work_cap, DAY_MINUTES - config.reserved_minutes) / customary;
        let full = max(batches, 1) * customary;
        let day = BusinessDay::new(number(firm.opening_minutes), full, workday_limit(config));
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

#[calculation]
pub fn obligation(firm: &ActorView, control: &mut [u32]) -> Ticks {
    plus(
        firm.rent_arrears,
        select(number(firm.labor_minutes) == 0, zero(), firm.premises_rent),
    )
    .record(control)
}

#[calculation]
pub fn premises_rent(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
) -> Ticks {
    times32(installed_units(profiles, firm), config.firm_rent)
}

#[calculation]
pub fn storage_decilitres(config: &EconomyConfig, good: u32) -> u32 {
    config
        .market
        .at(Ref::new(
            const { crate::configuration::STORAGE_TABLE_START as u32 } + good - 1,
        ))
        .value()
}

#[calculation]
pub fn storage_capacity(profiles: &Profiles<Reading>, firm: &ActorView) -> Ticks {
    times32(installed_units(profiles, firm), number(firm.storage_space))
}

#[calculation]
pub fn storage_used(config: &EconomyConfig, firm: &ActorView, control: &mut [u32]) -> Ticks {
    let mut used = zero();
    for good in 1..Good::COUNT as u32 + 1 {
        let held = stock::stock_with_transit(firm, good).record(control);
        let space = times(held, storage_decilitres(config, good)).record(control);
        used = plus(used, space).record(control);
    }
    used
}

#[calculation]
pub fn expanding_firms(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
) -> u32 {
    let profile = profiles.at(Ref::beside(firm.id()));
    let kind = profile.kind();
    let industrial_goods = const {
        Good::ALL
            .into_iter()
            .filter(|&good| BusinessScale::industrial_producer(good))
            .fold(0u32, |mask, good| mask | (1 << good as u32))
    };
    let industrial_producer = industrial_goods & (1u32 << kind.bits()) != 0
        && firm.code::<EnterpriseModel>().is(EnterpriseModel::Producer);
    let workers = profile.typical_capacity();
    let homes = times32(number(firm.occupied_plots), number(firm.output_ticks));
    let capacity = select(kind.produces(Good::Housing), homes, ticks(workers, 0));
    let at_industrial_capacity = !lt(
        capacity,
        ticks(const { BusinessScale::INDUSTRIAL_CAPACITY }, 0),
    );
    let rate = select(
        industrial_producer || at_industrial_capacity,
        config.industrial_expansion,
        config.small_business_expansion,
    );
    select(profile.expansion_draw() < rate, profile.firms(), 0u32)
}

#[calculation]
pub fn expands(config: &EconomyConfig, profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    expanding_firms(config, profiles, firm) > 0
}

#[calculation]
pub fn household_seller(config: &EconomyConfig, firm: &ActorView) -> bool {
    (const { config.store_network == StoreNetwork::Combined }) || shop(firm)
}

#[calculation]
fn rounded_price(precise: Ticks, control: &mut [u32]) -> Ticks {
    divide(
        plus(precise, ticks(PRICE_SCALE / 2, 0)).record(control),
        PRICE_SCALE,
    )
}

#[value]
pub struct PriceQuote {
    price: Ticks,
    precise: Ticks,
}

#[calculation]
impl PriceQuote {
    pub fn of(actor: &ActorView) -> Self {
        PriceQuote {
            price: actor.price,
            precise: actor.price_quote,
        }
    }

    pub fn adjust(
        &self,
        config: &EconomyConfig,
        actor: &mut ActorRow,
        multiplier: u32,
        control: &mut [u32],
    ) {
        let price = self.price;
        let previous = self.precise;
        let rounded = rounded_price(previous, control);
        let held = select(
            equal(rounded, price),
            previous,
            times(price, PRICE_SCALE).record(control),
        );
        let next = divide(times(held, multiplier).record(control), PRICE_SCALE);
        let next = minimum(
            maximum(next, times32(config.minimum_price, PRICE_SCALE)),
            times32(const { PRICE_LIMIT }, PRICE_SCALE),
        );
        actor.price_quote = next;
        actor.price = rounded_price(next, control);
    }
}

#[calculation]
pub fn daily_handling_capacity(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
) -> Ticks {
    times32(
        profiles.at(Ref::beside(firm.id())).capacity(),
        HandlingBatch::of(config, firm).daily,
    )
}

#[calculation]
pub fn batches_apart(firms: u32, units: Ticks, batch: u32, control: &mut [u32]) -> Ticks {
    let apiece = divide_up(divide_up(units, firms, control), batch, control);
    times(apiece, firms).record(control)
}

#[calculation]
pub fn handling_demand(
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    retail: &FirmView,
    control: &mut [u32],
) -> Ticks {
    let profile = profiles.at(Ref::beside(firm.id()));
    let primary = profile.kind().bits();
    let least = ticks(profile.firms(), 0);
    let stock = firm.inventory[stock::each_good(primary)];
    let demand = maximum(firm.demand, least);
    let mut total = minimum(stock, demand);
    for good in 1..Good::COUNT as u32 + 1 {
        if good != primary {
            let at = stock::each_good(good);
            let forecast = retail.retail_demand[at];
            let stock = firm.inventory[at];
            total = plus(total, minimum(stock, maximum(forecast, least))).record(control);
        }
    }
    total
}

#[calculation]
pub fn tools_cost(tables: &MarketTables, units: u32) -> Ticks {
    let quote = tables.tools_quote();
    times32(
        units,
        select(
            quote == u32::MAX,
            tables.opening_price(const { Good::Tools as u32 - 1 }),
            quote,
        ),
    )
}

#[calculation]
pub fn capital_commitment(
    tables: &MarketTables,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    control: &mut [u32],
) -> Ticks {
    plus(
        cost(config, construction_commitment(firm)),
        tools_cost(tables, machine_shortfall(config, profiles, firm)),
    )
    .record(control)
}

#[calculation]
pub fn construction_price(config: &EconomyConfig) -> u32 {
    going_price(config, const { Service::Construction })
}

#[calculation]
pub fn cost(config: &EconomyConfig, units: u32) -> Ticks {
    times32(units, construction_price(config))
}

#[calculation]
pub fn input_ticks_of(firm: &ActorView, good: u32) -> u32 {
    let mut amount = 0u32;
    for slot in 0u32..INPUT_SLOTS {
        if number(firm.inputs(At::<Inputs>::new(slot))) == good {
            amount += number(firm.input_ticks(At::<InputTicks>::new(slot)));
        }
    }
    amount
}

#[calculation]
pub fn lower_input_cost(
    buyer: &mut ActorRow,
    retail: &mut FirmRow,
    profiles: &Profiles<Reading>,
    good: u32,
    saving: Ticks,
) {
    for input in 0u32..INPUT_SLOTS {
        let slot = At::<InputCosts>::new(input);
        if number(buyer.inputs(At::<Inputs>::new(input))) == good {
            let cost = buyer.input_costs(slot);
            buyer.set_input_costs(slot, positive(cost, saving));
        }
    }
    if merchant(&buyer.view()) {
        let output = profiles.at(Ref::beside(buyer.id())).kind().bits();
        let mut cell = cost_cell(&buyer.view(), &retail.view(), output, good);
        let cost = cell.get::<Ticks>();
        cell.set::<Ticks>(positive(cost, saving));
    }
}

#[calculation]
pub fn record_input_cost(
    buyer: &mut ActorRow,
    retail: &mut FirmRow,
    profiles: &Profiles<Reading>,
    good: u32,
    cost: Ticks,
) {
    for input in 0u32..INPUT_SLOTS {
        if number(buyer.inputs(At::<Inputs>::new(input))) == good {
            buyer.set_input_costs(At::<InputCosts>::new(input), cost);
        }
    }
    if merchant(&buyer.view()) {
        let output = profiles.at(Ref::beside(buyer.id())).kind().bits();
        let mut cell = cost_cell(&buyer.view(), &retail.view(), output, good);
        cell.set::<Ticks>(cost);
    }
}

#[calculation]
pub fn agreed_wage(firm: &ActorView) -> u32 {
    select(Workplace::of(firm).agrees(), number(firm.agreed_wage), 0)
}
