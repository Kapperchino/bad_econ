use crate::columns::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::*;
pub use bad_econ_world::firms::expands;

#[derive(CubeType)]
struct Expansion {
    units: u32,
    work: u32,
}

#[cube]
impl Expansion {
    fn plan(
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        firm: u32,
    ) -> Self {
        let ledger = &economy.ledger;
        let crew = crate::firms::unit_crew(ledger, firm);
        let installed = crate::firms::installed_units(economy, firm);
        let planned = installed
            + ceildiv(ledger.number(Field::PendingCapacity, firm), crew)
            + ledger.number(Field::RequestedPlots, firm)
            + ledger.number(Field::ReservedPlots, firm);
        let batch = ledger.number(Field::OutputTicks, firm);
        let merchant = crate::firms::merchant(ledger, firm);
        let handling = divide(
            crate::firms::daily_handling_capacity(economy, firm),
            max(installed, 1),
        )
        .extract(LOW_WORD);
        let production = select(
            super::milling::historical(economy, firm),
            super::milling::unit_output(economy, firm),
            crate::firms::crew_at(ledger, firm, batch) * batch,
        );
        let output = select(merchant, handling, production);
        let demand = select(
            merchant,
            crate::firms::handling_demand(economy, control, firm),
            ledger.value(Field::Demand, firm),
        );
        let missing = positive(
            divide_up(demand, max(output, 1), control),
            ticks(planned, 0),
        );
        let method = ledger.number(Field::PlantMethod, firm);
        let work = crate::firms::unit_building(ledger, firm, method);
        let machines = crate::firms::machine_tools(economy, firm, 1, method);
        let price = max(
            native(
                plus(
                    crate::firms::cost(tables, work),
                    crate::firms::tools_cost(tables, machines),
                )
                .record(control),
            ),
            1,
        );
        let spare = native(positive(
            ledger.value(Field::Cash, firm),
            ledger.value(Field::OperatingReserve, firm),
        ));
        let units = u32::cast_from(min(native(missing), spare / price));
        Expansion {
            units,
            work: units * work,
        }
    }
}

#[cube]
pub fn expand(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    owner: u32,
) {
    let config = economy.ledger.config;
    let owned = economy.ledger.number(Field::InvestmentFirm, owner);
    if owned > 0 {
        let firm = owned - 1;
        let kind = economy.actors.kind(firm);
        let site = property::PropertySite::new(firm);
        let growth = Expansion::plan(tables, &*economy, control, firm);
        if growth.units > 0
            && economy
                .ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
            && expands(&*economy, firm)
            && !kind.produces(Good::Housing)
            && !kind.produces(Good::Railway)
            && site.authorized(&economy.ledger, owner)
        {
            site.extend_construction(economy, growth.units, growth.work);
            let granted = match comptime!(config.property) {
                PropertyModel::Implicit => {
                    growth.units * crate::firms::unit_crew(&economy.ledger, firm)
                }
                PropertyModel::Regional => 0u32,
            };
            let pending = economy.ledger.number(Field::PendingCapacity, firm);
            economy
                .ledger
                .set_number(Field::PendingCapacity, firm, pending + granted);
        }
    }
}

#[derive(Clone, Copy)]
enum ProductionRecipe {
    Basic,
    Active,
}

impl ProductionRecipe {
    const FIELDS: u32 = 5;

    const fn labor(self) -> Field {
        match self {
            Self::Basic => Field::BasicLaborMinutes,
            Self::Active => Field::LaborMinutes,
        }
    }

    const fn inputs(self) -> Field {
        match self {
            Self::Basic => Field::BasicInputTicks,
            Self::Active => Field::InputTicks,
        }
    }

    const fn output(self) -> Field {
        match self {
            Self::Basic => Field::BasicOutputTicks,
            Self::Active => Field::OutputTicks,
        }
    }

    const fn first_input(self) -> Field {
        match self {
            Self::Basic => Field::BasicFirstInput,
            Self::Active => Field::FirstInput,
        }
    }
}

#[derive(CubeType)]
pub struct RetailBooks {
    pub revenue: Ticks,
    pub costs: Ticks,
    pub overhead: Ticks,
}

#[derive(CubeType)]
pub struct FirmPolicy {
    firm: u32,
}

#[cube]
impl FirmPolicy {
    pub fn new(firm: u32) -> Self {
        FirmPolicy { firm }
    }

    fn replacement_cost(&self, control: &mut [u32], ledger: &Ledger<'_>, output: u32) -> Ticks {
        let firm = self.firm;
        let inputs = ledger.number(Field::InputTicks, firm);
        let mut cost = zero();
        #[unroll]
        for input in 0..INPUT_SLOTS {
            if ledger.number_at(input_good_field(ledger.config, input), firm) > 0 {
                cost = plus(
                    cost,
                    times32(
                        inputs,
                        ledger.number_at(input_cost_field(ledger.config, input), firm),
                    ),
                )
                .record(control);
            }
        }
        if crate::firms::merchant(ledger, firm) {
            cost = times32(output, ledger.number(Field::ReplacementCost, firm));
        }
        cost
    }

    pub fn maintain(&self, control: &mut [u32], ledger: &mut Ledger<'_>, packets: u32) {
        let firm = self.firm;
        let status = ledger.code::<EnterpriseState>(firm);
        let condition = ledger.number(Field::EquipmentCondition, firm);
        let worn = max(condition, min(packets, POLICY_SCALE)) - min(packets, POLICY_SCALE);
        let tools = ledger.value(Field::Tools, firm);
        let maintenance =
            worn < 700 && !equal(tools, zero()) && status.is(EnterpriseState::Operating);
        if maintenance {
            ledger.use_input(control, good_word(Good::Tools), firm, tools, ticks(1, 0));
        }
        ledger.set_number(
            Field::EquipmentCondition,
            firm,
            select(maintenance, POLICY_SCALE, worn),
        );
        let safety = ledger.number(Field::SafetyProvision, firm);
        let spare = ledger.value(Field::Tools, firm);
        let funded = !lt(ledger.value(Field::Cash, firm), ticks(5000, 0));
        if safety == 0 && !equal(spare, zero()) && funded {
            ledger.use_input(control, good_word(Good::Tools), firm, spare, ticks(1, 0));
            ledger.set_number(Field::SafetyProvision, firm, 750);
        }
    }

    pub fn retail_books(&self, control: &mut [u32], ledger: &Ledger<'_>) -> RetailBooks {
        let firm = self.firm;
        let config = ledger.config;
        let replacement = ledger.value_at(
            LedgerField::history(config, bad_econ_domain::RetailHistory::ReplacementExpense),
            firm,
        );
        let shifts = ledger.number(Field::Plan, firm) - ledger.number(Field::Slots, firm);
        let payroll = times(
            times32(
                ledger.number(Field::Wage, firm),
                ledger.number(Field::LaborMinutes, firm),
            ),
            shifts,
        )
        .record(control);
        let overhead = plus(
            plus(payroll, ledger.value(Field::OutboundFreight, firm)).record(control),
            ticks(config.firm_rent, 0),
        )
        .record(control);
        RetailBooks {
            revenue: ledger.value(Field::BusinessRevenue, firm),
            costs: plus(replacement, overhead).record(control),
            overhead,
        }
    }

    fn retail_viable(&self, control: &mut [u32], ledger: &Ledger<'_>) -> bool {
        let books = self.retail_books(control, ledger);
        !equal(ledger.value(Field::Sales, self.firm), zero()) && !lt(books.revenue, books.costs)
    }

    pub fn advance_lifecycle(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        day: u32,
    ) {
        let firm = self.firm;
        let config = economy.ledger.config;
        let status = economy.ledger.code::<EnterpriseState>(firm);
        let cash = economy.ledger.value(Field::Cash, firm);
        let payroll = times32(
            economy.ledger.number(Field::Wage, firm),
            economy.ledger.number(Field::LaborMinutes, firm),
        );
        let good = economy.actors.kind(firm).bits();
        let crop = farming::FarmSite::new(firm, good).is_farm(&economy.ledger);
        let payroll = select(
            crop && !farming::CropCalendar::new(config).on(day).fieldwork(good),
            zero(),
            payroll,
        );
        let carrying = crop
            && (!equal(economy.ledger.value(Field::CropWork, firm), zero())
                || !equal(
                    economy
                        .ledger
                        .good_value(GoodAccount::Inventory, good, firm),
                    zero(),
                ));
        let arrears = economy.ledger.value(Field::RentArrears, firm);
        let current = equal(arrears, zero());
        let funded = current && !lt(cash, plus(payroll, ticks(config.firm_rent, 0)).value);
        let financed = current
            && !lt(
                cash,
                plus(
                    crate::firms::capital_commitment(tables, &*economy, control, firm),
                    ticks(config.firm_rent, 0),
                )
                .value,
            );
        let sales = !equal(economy.ledger.value(Field::Sales, firm), zero());
        let established = if crate::firms::merchant(&economy.ledger, firm) {
            (good == good_word(Good::Grain) && funded)
                || self.retail_viable(control, &economy.ledger)
        } else {
            sales || funded || carrying
        };
        let viable = select(status.is(EnterpriseState::Forming), financed, established);
        let inactive = economy.ledger.number(Field::IdleDays, firm);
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
        economy.ledger.set_number(Field::IdleDays, firm, days);
        economy.ledger.set_code(firm, next);
    }

    fn method_output(
        &self,
        control: &mut [u32],
        economy: &EconomyView<'_>,
        #[comptime] recipe: ProductionRecipe,
    ) -> Ticks {
        let firm = self.firm;
        let config = economy.ledger.config;
        let labor = economy.ledger.number(comptime!(recipe.labor()), firm);
        let inputs = economy.ledger.number(comptime!(recipe.inputs()), firm);
        let output = max(economy.ledger.number(comptime!(recipe.output()), firm), 1);
        let desired = proposed_starts(
            KernelStarts {
                coverage: u32::cast_from(config.coverage),
                demand: economy.ledger.value(Field::Demand, firm),
                finished: economy.ledger.good_value(
                    GoodAccount::Inventory,
                    economy.actors.kind(firm).bits(),
                    firm,
                ),
                pipeline: economy.ledger.value(Field::Pipeline, firm),
            },
            control,
        );
        let mut packets = minimum(
            divide_up(desired, output, control),
            ticks(crate::firms::staffing_at(economy, firm, output), 0),
        );
        #[unroll]
        for input in 0..INPUT_SLOTS {
            let good = economy.ledger.number_at(
                LedgerField::member(config, recipe.first_input(), input),
                firm,
            );
            if good > 0 {
                packets = minimum(
                    packets,
                    divide(
                        economy
                            .ledger
                            .good_value(GoodAccount::Inventory, good, firm),
                        max(inputs, 1),
                    ),
                );
            }
        }
        packets = minimum(
            packets,
            divide(
                economy.ledger.value(Field::Cash, firm),
                max(labor * economy.ledger.number(Field::Wage, firm), 1),
            ),
        );
        minimum(times(packets, output).record(control), desired)
    }

    pub fn select_method(&self, control: &mut [u32], economy: &mut EconomyView<'_>) {
        let firm = self.firm;
        let config = economy.ledger.config;
        let method = economy.ledger.number(Field::ActiveMethod, firm);
        economy.ledger.set_number(Field::PlantMethod, firm, method);
        let mut available = true;
        #[unroll]
        for input in 0..INPUT_SLOTS {
            let good = economy
                .ledger
                .number_at(input_good_field(config, input), firm);
            if good > 0 {
                available = available
                    && !lt(
                        economy
                            .ledger
                            .good_value(GoodAccount::Inventory, good, firm),
                        economy.ledger.value(Field::InputTicks, firm),
                    );
            }
        }
        let equipped = crate::firms::fitted(&*economy, firm, method);
        let mut constrained = false;
        if method > 0 {
            let upgraded =
                self.method_output(control, &*economy, comptime!(ProductionRecipe::Active));
            let basic = self.method_output(control, &*economy, comptime!(ProductionRecipe::Basic));
            constrained = lt(upgraded, basic);
        }
        if method > 0 && (!available || !equipped || constrained) {
            for field in 0..ProductionRecipe::FIELDS {
                let basic = economy.ledger.value_at(
                    LedgerField::member(config, ProductionRecipe::Basic.labor(), field),
                    firm,
                );
                economy.ledger.set_at(
                    LedgerField::member(config, ProductionRecipe::Active.labor(), field),
                    firm,
                    basic,
                );
            }
            economy.ledger.set_number(Field::ActiveMethod, firm, 0);
        }
    }

    pub fn reserve_operating_costs(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
    ) {
        let firm = self.firm;
        let config = economy.ledger.config;
        let distributor = crate::firms::merchant(&economy.ledger, firm);
        if comptime!(config.home_production == HomeProduction::Available)
            || distributor
            || config.firm_rent > 0
        {
            let labor = economy.ledger.number(Field::Wage, firm)
                * economy.ledger.number(Field::LaborMinutes, firm);
            let output = max(economy.ledger.number(Field::OutputTicks, firm), 1);
            let input_cost = self.replacement_cost(control, &economy.ledger, output);
            let demand = economy.ledger.value(Field::Demand, firm);
            let forecast_packets = maximum(divide_up(demand, output, control), ticks(1, 0));
            let capacity = ticks(crate::firms::staffing(&*economy, firm), 0);
            let packets = minimum(forecast_packets, capacity);
            let coverage = select(
                distributor,
                economy.ledger.number(Field::StockCoverage, firm),
                config.coverage,
            ) + config.ring;
            let replacement = times(input_cost, coverage).record(control);
            let payroll_days = select(
                farming::FarmSite::new(firm, economy.actors.kind(firm).bits())
                    .is_farm(&economy.ledger),
                max(
                    coverage,
                    farming::CropCalendar::new(config).paid_days(economy.actors.kind(firm).bits()),
                ),
                coverage,
            );
            let reserve = times(
                plus(times32(labor, payroll_days), replacement).record(control),
                packets.extract(LOW_WORD),
            )
            .record(control);
            let construction = crate::firms::capital_commitment(tables, &*economy, control, firm);
            let reserve = plus(
                plus(reserve, construction).record(control),
                rent::obligation(&economy.ledger, control, firm),
            )
            .record(control);
            economy.ledger.set(Field::OperatingReserve, firm, reserve);
        }
    }

    pub fn purchasing_power(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &EconomyView<'_>,
    ) -> Ticks {
        positive(
            self.construction_budget(control, economy),
            crate::firms::capital_commitment(tables, economy, control, self.firm),
        )
    }

    pub fn construction_budget(&self, control: &mut [u32], economy: &EconomyView<'_>) -> Ticks {
        let firm = self.firm;
        let config = economy.ledger.config;
        let cash = economy.ledger.value(Field::Cash, firm);
        let distributor = crate::firms::merchant(&economy.ledger, firm);
        let mut available = cash;
        if !economy.actors.kind(firm).is_household()
            && (comptime!(config.home_production == HomeProduction::Available) || distributor)
        {
            let labor = times32(
                economy.ledger.number(Field::Wage, firm),
                economy.ledger.number(Field::LaborMinutes, firm),
            );
            let output = max(economy.ledger.number(Field::OutputTicks, firm), 1);
            let replacement = self.replacement_cost(control, &economy.ledger, output);
            let packet_cost = plus(labor, replacement).record(control);
            let affordable = if packet_cost.extract(HIGH_WORD) > 0 {
                ticks(u32::cast_from(native(cash) / native(packet_cost)), 0)
            } else {
                divide(cash, max(packet_cost.extract(LOW_WORD), 1))
            };
            let demand = economy.ledger.value(Field::Demand, firm);
            let forecast = maximum(divide_up(demand, output, control), ticks(1, 0));
            let funded = maximum(affordable, ticks(1, 0));
            let capacity = ticks(crate::firms::staffing(economy, firm), 0);
            let packets = minimum(minimum(forecast, funded), capacity);
            let mut payroll = times(labor, packets.extract(LOW_WORD)).record(control);
            if distributor {
                let days = config.ring;
                let stock = economy
                    .ledger
                    .stock_with_transit(economy.actors.kind(firm).bits(), firm)
                    .record(control);
                let handling = CheckedTicks::ceiling_ratio(stock, 1, output).record(control);
                let planned = minimum(forecast, capacity);
                let shifts = maximum(handling, times(planned, days).record(control));
                payroll = plus(
                    times(shifts, labor.extract(LOW_WORD)).record(control),
                    times32(days - 1, config.firm_rent),
                )
                .record(control);
            }
            available = positive(cash, payroll);
        }
        if !economy.actors.kind(firm).is_household() {
            available = positive(available, rent::obligation(&economy.ledger, control, firm));
        }
        available
    }
}
