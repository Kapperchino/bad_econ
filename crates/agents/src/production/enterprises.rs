use crate::columns::INPUT_SLOTS;
use crate::*;
use bad_econ_core::table::At;
use bad_econ_domain::{codes::word_codes, legislation::VOLUNTARY_SAFETY};
use bad_econ_world::{
    business::{
        batch_crew, batch_labor, batch_payroll, batches_staffed, capital_commitment, cost, crew_at,
        daily_handling_capacity, expanding_firms, fitted, handling_demand, installed_units,
        machine_tools, merchant, obligation, operating, plant_units, shift_minutes, staffing_at,
        storage_capacity, storage_used, tools_cost, unit_building, unit_crew,
    },
    stock::{each_good, stock_with_transit, use_input},
    tables::{
        ActorRow, ActorView, BasicRecipe, FirmView, InputCosts, InputTicks, Inputs, Recipe, Regions,
    },
};

word_codes! {
    #[derive(Clone, Copy)]
    enum SafetyDuty {
        Met = 0,
        Voluntary = 1,
        Mandated = 2,
    }
}

#[derive(CubeType)]
struct Growers {
    growing: u64,
    firms: u64,
}

#[cube]
impl Growers {
    fn of(config: &EconomyConfig, profiles: &Profiles<Reading>, firm: &ActorView) -> Self {
        Growers {
            growing: u64::cast_from(expanding_firms(config, profiles, firm)),
            firms: u64::cast_from(profiles.at(Ref::beside(firm.id())).firms()),
        }
    }

    fn share(&self, whole: u64) -> u64 {
        quotient(whole * self.growing, self.firms)
    }

    fn missing(&self, needed: u64, opening: u64, planned: u64) -> u64 {
        let steady = self.firms - self.growing;
        let goal = quotient(
            needed * self.growing + opening * steady + self.firms / 2,
            self.firms,
        );
        select(self.growing == 0, 0u64, goal - min(goal, planned))
    }
}

#[derive(CubeType)]
pub struct Expansion {
    pub units: u32,
    pub work: u32,
}

#[cube]
impl Expansion {
    pub fn plan(
        tables: &MarketTables,
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        firm: &ActorView,
        retail: &FirmView,
        control: &mut [u32],
    ) -> Self {
        let installed = installed_units(profiles, firm);
        let planned = plant_units(profiles, firm) + firm.requested_plots().extract(LOW_WORD);
        let batch = firm.output_ticks().extract(LOW_WORD);
        let merchant = merchant(firm);
        let handling = divide(
            daily_handling_capacity(config, profiles, firm),
            max(installed, 1),
        )
        .extract(LOW_WORD);
        let production = select(
            super::milling::historical(config, profiles, firm),
            super::milling::unit_output(firm),
            crew_at(firm, batch) * batch / batch_crew(firm),
        );
        let output = select(merchant, handling, production);
        let demand = select(
            merchant,
            handling_demand(profiles, firm, retail, control),
            firm.demand(),
        );
        let throughput = divide_up(demand, max(output, 1), control);
        let room = positive(
            storage_capacity(profiles, firm),
            storage_used(config, firm, control),
        );
        let cramped = merchant && lt(room, firm.storage_wanted());
        let stored = ticks(select(cramped, installed + 1, 0u32), 0);
        let needed = maximum(throughput, stored);
        let growers = Growers::of(config, profiles, firm);
        let opening = ceildiv(
            profiles.at(Ref::beside(firm.id())).opening_capacity(),
            unit_crew(firm),
        );
        let missing = growers.missing(
            native(needed),
            u64::cast_from(opening),
            u64::cast_from(planned),
        );
        let method = firm.plant_method().extract(LOW_WORD);
        let work = unit_building(firm, method);
        let machines = machine_tools(config, profiles, firm, 1, method);
        let price = max(
            native(plus(cost(config, work), tools_cost(tables, machines)).record(control)),
            1,
        );
        let spare = growers.share(native(positive(firm.cash(), firm.operating_reserve())));
        let units = u32::cast_from(min(missing, quotient(spare, price)));
        Expansion { units, work }
    }
}

#[cube]
pub fn expand(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    regions: &Regions,
    owner: u32,
    firm: &mut ActorRow,
    growth: &Expansion,
) {
    let kind = profiles.at(Ref::beside(firm.id())).kind();
    let units = growth.units;
    if units > 0
        && operating(&firm.view())
        && !kind.produces(Good::Housing)
        && !kind.produces(Good::Railway)
        && property::authorized(config, regions, &firm.view(), owner)
    {
        property::extend_construction(config, profiles, firm, units, units * growth.work);
        let granted = match comptime!(config.property) {
            PropertyModel::Implicit => units * unit_crew(&firm.view()),
            PropertyModel::Regional => 0u32,
        };
        let pending = firm.pending_capacity().extract(LOW_WORD);
        firm.set_pending_capacity(ticks(pending + granted, 0));
    }
}

#[derive(Clone, Copy)]
enum ProductionRecipe {
    Basic,
    Active,
}

impl ProductionRecipe {
    const FIELDS: u32 = 7;
    const LABOR: u32 = 0;
    const INPUT_TICKS: u32 = 1;
    const OUTPUT: u32 = 3;
    const FIRST_INPUT: u32 = 4;
    const CREW: u32 = 6;
}

#[cube]
fn recipe_cell(firm: &ActorView, #[comptime] recipe: ProductionRecipe, offset: u32) -> Ticks {
    match comptime!(recipe) {
        ProductionRecipe::Basic => firm.basic_recipe(At::<BasicRecipe>::new(offset)),
        ProductionRecipe::Active => firm.recipe(At::<Recipe>::new(offset)),
    }
}

#[cube]
fn replacement_cost(firm: &ActorView, output: u32, control: &mut [u32]) -> Ticks {
    let mut cost = zero();
    #[unroll]
    for input in 0..INPUT_SLOTS {
        if firm.inputs(At::<Inputs>::new(input)).extract(LOW_WORD) > 0 {
            cost = plus(
                cost,
                times32(
                    firm.input_ticks(At::<InputTicks>::new(input))
                        .extract(LOW_WORD),
                    firm.input_costs(At::<InputCosts>::new(input))
                        .extract(LOW_WORD),
                ),
            )
            .record(control);
        }
    }
    if merchant(firm) {
        cost = times32(output, firm.replacement_cost().extract(LOW_WORD));
    }
    cost
}

#[cube]
pub fn maintain_equipment(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    packets: u32,
) {
    let firms = profiles.at(Ref::beside(firm.id())).firms();
    let needed = ticks(firms, 0);
    let status = firm.code::<EnterpriseState>();
    let condition = firm.equipment_condition().extract(LOW_WORD);
    let wear = min(packets / firms, POLICY_SCALE);
    let worn = max(condition, wear) - wear;
    let tools_at = each_good(good_word(Good::Tools));
    let tools = firm.inventory(tools_at);
    let maintenance = worn < 700 && !lt(tools, needed) && status.is(EnterpriseState::Operating);
    if maintenance {
        use_input(firm, good_word(Good::Tools), tools, needed);
    }
    firm.set_equipment_condition(ticks(select(maintenance, POLICY_SCALE, worn), 0));
    let safety = firm.safety_provision().extract(LOW_WORD);
    let spare = firm.inventory(tools_at);
    let funded = !lt(firm.cash(), times32(firms, 5000));
    let mandate = config.statutes.setting(Statute::LaborProtection);
    let duty = Code::<SafetyDuty>::select(
        safety < mandate,
        Code::<SafetyDuty>::of(SafetyDuty::Mandated),
        Code::<SafetyDuty>::select(
            safety == 0 && funded,
            Code::<SafetyDuty>::of(SafetyDuty::Voluntary),
            Code::<SafetyDuty>::of(SafetyDuty::Met),
        ),
    );
    if duty.is_not(SafetyDuty::Met) && !lt(spare, needed) {
        use_input(firm, good_word(Good::Tools), spare, needed);
        firm.set_safety_provision(ticks(
            select(
                duty.is(SafetyDuty::Mandated),
                max(mandate, VOLUNTARY_SAFETY),
                VOLUNTARY_SAFETY,
            ),
            0,
        ));
    }
}

#[cube]
pub fn advance_lifecycle(
    tables: &MarketTables,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    day: u32,
    control: &mut [u32],
) {
    let status = firm.code::<EnterpriseState>();
    let cash = firm.cash();
    let profile = profiles.at(Ref::beside(firm.id()));
    let payroll = times(
        times32(
            firm.wage().extract(LOW_WORD),
            shift_minutes(config, &firm.view()),
        ),
        profile.firms(),
    )
    .record(control);
    let good = profile.kind().bits();
    let crop = farming::is_farm(&firm.view(), good);
    let payroll = select(
        crop && !farming::CropCalendar::new(config).on(day).fieldwork(good),
        zero(),
        payroll,
    );
    let carrying = crop
        && (!equal(firm.crop_work(), zero()) || !equal(firm.inventory(each_good(good)), zero()));
    let arrears = firm.rent_arrears();
    let current = equal(arrears, zero());
    let rent = firm.premises_rent();
    let funded = current && !lt(cash, plus(payroll, rent).value);
    let financed = current
        && !lt(
            cash,
            plus(
                capital_commitment(tables, config, profiles, &firm.view(), control),
                rent,
            )
            .value,
        );
    let sales = !equal(firm.sales(), zero());
    let established = sales || funded || carrying;
    let viable = select(status.is(EnterpriseState::Forming), financed, established);
    let inactive = firm.idle_days().extract(LOW_WORD);
    let days = select(viable && current, 0, min(inactive + 1, 365));
    let funded_state = Code::select(
        funded,
        Code::of(EnterpriseState::Operating),
        Code::of(EnterpriseState::Dormant),
    );
    let active_state = Code::select(status.is(EnterpriseState::Forming), status, funded_state);
    let next = Code::select(
        days >= 30,
        Code::of(EnterpriseState::Liquidating),
        active_state,
    );
    let next = Code::select(status.at_least(EnterpriseState::Liquidating), status, next);
    firm.set_idle_days(ticks(days, 0));
    firm.set_code(next);
}

#[cube]
fn method_output(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    #[comptime] recipe: ProductionRecipe,
    control: &mut [u32],
) -> Ticks {
    let crew = max(
        recipe_cell(firm, recipe, ProductionRecipe::CREW).extract(LOW_WORD),
        1,
    );
    let labor = recipe_cell(firm, recipe, ProductionRecipe::LABOR).extract(LOW_WORD) * crew;
    let output = max(
        recipe_cell(firm, recipe, ProductionRecipe::OUTPUT).extract(LOW_WORD),
        1,
    );
    let desired = proposed_starts(
        KernelStarts {
            coverage: u32::cast_from(config.coverage),
            demand: firm.demand(),
            finished: firm.inventory(each_good(profiles.at(Ref::beside(firm.id())).kind().bits())),
            pipeline: firm.pipeline(),
        },
        control,
    );
    let mut packets = minimum(
        divide_up(desired, output, control),
        ticks(staffing_at(profiles, firm, output) / crew, 0),
    );
    #[unroll]
    for input in 0..INPUT_SLOTS {
        let good =
            recipe_cell(firm, recipe, ProductionRecipe::FIRST_INPUT + input).extract(LOW_WORD);
        if good > 0 {
            packets = minimum(
                packets,
                divide(
                    firm.inventory(each_good(good)),
                    max(
                        recipe_cell(firm, recipe, ProductionRecipe::INPUT_TICKS + input)
                            .extract(LOW_WORD),
                        1,
                    ),
                ),
            );
        }
    }
    packets = minimum(
        packets,
        divide(firm.cash(), max(labor * firm.wage().extract(LOW_WORD), 1)),
    );
    minimum(times(packets, output).record(control), desired)
}

#[cube]
pub fn select_method(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    control: &mut [u32],
) {
    let method = firm.active_method().extract(LOW_WORD);
    firm.set_plant_method(ticks(method, 0));
    let mut available = true;
    #[unroll]
    for input in 0..INPUT_SLOTS {
        let good = firm.inputs(At::<Inputs>::new(input)).extract(LOW_WORD);
        if good > 0 {
            available = available
                && !lt(
                    firm.inventory(each_good(good)),
                    firm.input_ticks(At::<InputTicks>::new(input)),
                );
        }
    }
    let equipped = fitted(config, profiles, &firm.view(), method);
    let mut constrained = false;
    if method > 0 {
        let upgraded = method_output(
            config,
            profiles,
            &firm.view(),
            comptime!(ProductionRecipe::Active),
            control,
        );
        let basic = method_output(
            config,
            profiles,
            &firm.view(),
            comptime!(ProductionRecipe::Basic),
            control,
        );
        constrained = lt(upgraded, basic);
    }
    if method > 0 && (!available || !equipped || constrained) {
        for field in 0..ProductionRecipe::FIELDS {
            let basic = firm.basic_recipe(At::<BasicRecipe>::new(field));
            firm.set_recipe(At::<Recipe>::new(field), basic);
        }
        firm.set_active_method(zero());
    }
}

#[cube]
pub fn reserve_operating_costs(
    tables: &MarketTables,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    control: &mut [u32],
) {
    let output_good = profiles.at(Ref::beside(firm.id())).kind().bits();
    let distributor = merchant(&firm.view());
    if comptime!(config.home_production == HomeProduction::Available)
        || distributor
        || config.firm_rent > 0
    {
        let labor = firm.wage().extract(LOW_WORD) * batch_labor(&firm.view());
        let output = max(firm.output_ticks().extract(LOW_WORD), 1);
        let input_cost = replacement_cost(&firm.view(), output, control);
        let demand = firm.demand();
        let least = ticks(profiles.at(Ref::beside(firm.id())).firms(), 0);
        let forecast_packets = maximum(divide_up(demand, output, control), least);
        let capacity = ticks(batches_staffed(config, profiles, &firm.view()), 0);
        let packets = minimum(forecast_packets, capacity);
        let coverage = select(
            distributor,
            firm.stock_coverage().extract(LOW_WORD),
            config.coverage,
        ) + config.ring;
        let replacement = times(input_cost, coverage).record(control);
        let payroll_days = select(
            farming::is_farm(&firm.view(), output_good),
            max(
                coverage,
                farming::CropCalendar::new(config).paid_days(output_good),
            ),
            coverage,
        );
        let reserve = times(
            plus(times32(labor, payroll_days), replacement).record(control),
            packets.extract(LOW_WORD),
        )
        .record(control);
        let construction = capital_commitment(tables, config, profiles, &firm.view(), control);
        let reserve = plus(
            plus(reserve, construction).record(control),
            obligation(&firm.view(), control),
        )
        .record(control);
        firm.set_operating_reserve(reserve);
    }
}

#[cube]
pub fn purchasing_power(
    tables: &MarketTables,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    control: &mut [u32],
) -> Ticks {
    positive(
        construction_budget(config, profiles, firm, control),
        capital_commitment(tables, config, profiles, firm, control),
    )
}

#[cube]
pub fn construction_budget(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    control: &mut [u32],
) -> Ticks {
    let kind = profiles.at(Ref::beside(firm.id())).kind();
    let cash = firm.cash();
    let distributor = merchant(firm);
    let mut available = cash;
    if !kind.is_household()
        && (comptime!(config.home_production == HomeProduction::Available) || distributor)
    {
        let labor = batch_payroll(firm);
        let output = max(firm.output_ticks().extract(LOW_WORD), 1);
        let replacement = replacement_cost(firm, output, control);
        let packet_cost = plus(labor, replacement).record(control);
        let affordable = if packet_cost.extract(HIGH_WORD) > 0 {
            narrowed(quotient(native(cash), native(packet_cost)))
        } else {
            divide(cash, max(packet_cost.extract(LOW_WORD), 1))
        };
        let demand = firm.demand();
        let least = ticks(profiles.at(Ref::beside(firm.id())).firms(), 0);
        let forecast = maximum(divide_up(demand, output, control), least);
        let funded = maximum(affordable, least);
        let capacity = ticks(batches_staffed(config, profiles, firm), 0);
        let packets = minimum(minimum(forecast, funded), capacity);
        let mut payroll = times(labor, packets.extract(LOW_WORD)).record(control);
        if distributor {
            let days = config.ring;
            let stock = stock_with_transit(firm, kind.bits()).record(control);
            let handling = CheckedTicks::ceiling_ratio(stock, 1, output).record(control);
            let planned = minimum(forecast, capacity);
            let shifts = maximum(handling, times(planned, days).record(control));
            payroll = plus(
                times(shifts, labor.extract(LOW_WORD)).record(control),
                times(firm.premises_rent(), days - 1).record(control),
            )
            .record(control);
        }
        available = positive(cash, payroll);
    }
    if !kind.is_household() {
        available = positive(available, obligation(firm, control));
    }
    available
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_core::{system, table, testing::run_cases};

    const OPENING: u32 = 4;
    const MONTH: u32 = 30;

    #[table]
    pub struct Works {
        firms: u32,
        growing: u32,
        needed: u32,
        planned: u32,
    }

    #[system(over = Works)]
    fn build_for_a_month(mut works: WorksRow) {
        let growers = Growers {
            growing: u64::cast_from(works.growing()),
            firms: u64::cast_from(works.firms()),
        };
        let needed = u64::cast_from(works.needed());
        let opening = works.firms() * comptime!(OPENING);
        let mut planned = opening;
        for _ in 0..comptime!(MONTH) {
            let missing = growers.missing(needed, u64::cast_from(opening), u64::cast_from(planned));
            planned += u32::cast_from(missing);
        }
        works.set_planned(planned);
    }

    #[test]
    fn a_row_asked_every_day_builds_only_what_its_growing_firms_would_on_gpu() -> Result<()> {
        let cases = [
            ((1, 1, 12), 12),
            ((1, 0, 12), OPENING),
            ((10, 5, 120), 80),
            ((10, 0, 120), 40),
            ((10, 5, 20), 40),
        ];
        let works = run_cases::<Works, _>(
            &device(64)?,
            cases,
            |works, row, ((firms, growing, needed), _)| {
                works.set_firms(row, firms);
                works.set_growing(row, growing);
                works.set_needed(row, needed);
            },
            build_for_a_month,
        )?;
        cases
            .into_iter()
            .enumerate()
            .for_each(|(row, (case, planned))| assert_eq!(works.planned(row), planned, "{case:?}"));
        Ok(())
    }
}
