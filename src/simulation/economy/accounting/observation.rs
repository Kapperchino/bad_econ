#[cfg(test)]
use crate::domain::CONSUMPTION_FIELDS;
#[cfg(test)]
use crate::simulation::storage::state::EconomyViewExpand;
#[cfg(test)]
#[cfg(test)]
use crate::simulation::system::Kernel;
#[cfg(test)]
use crate::simulation::system::Partitioning;
use crate::simulation::{economy::*, storage::state::LedgerExpand};

#[cube]
pub(in crate::simulation::economy) fn wealth_bin<L: ReadLedger>(
    ledger: &L,
    actor: u32,
    members: u32,
) -> u32 {
    let cash = divide(ledger.value(Field::Cash, actor), max(members, 1));
    let high = cash.extract(HIGH_WORD);
    let bits = select(
        high > 0,
        TICK_BITS - high.leading_zeros(),
        WORD_BITS - cash.extract(LOW_WORD).leading_zeros(),
    );
    min(bits, SummaryLayout::WEALTH_BINS as u32 - 1)
}

#[cube]
pub(in crate::simulation::economy) fn histogram_region(
    actors: &ActorTable,
    config: &EconomyConfig,
    actor: u32,
) -> u32 {
    let side = SummaryLayout::REGION_SIDE as u32;
    let x = actors.x(actor) * side / config.map_size;
    let y = actors.y(actor) * side / config.map_size;
    y * side + x
}

#[cfg(test)]
#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct SummaryReferenceInput {
    pub state: Box<[u32]>,
    pub actors: Box<[u32]>,
    pub config: EconomySettings,
    pub bundles: Box<[u32]>,
    pub control: Box<[u32]>,
}

#[cfg(test)]
#[derive(CubeType)]
pub(in crate::simulation) struct SummaryReferenceTiles {
    pub state: Words,
    pub actors: ActorTable,
    pub config: EconomyConfig,
    pub bundles: Words,
    pub control: Box<[u32]>,
}

#[cfg(test)]
#[cube]
impl SummaryReferenceTiles {
    pub(in crate::simulation) fn of(input: SummaryReferenceInput) -> SummaryReferenceTiles {
        SummaryReferenceTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            bundles: Words::buffer(&input.bundles),
            control: input.control,
        }
    }
}

#[cfg(test)]
pub(in crate::simulation) struct SummaryReference;

#[cfg(test)]
pub(in crate::simulation) const HISTOGRAM_BINS: usize =
    SummaryLayout::WEALTH_BINS + SummaryLayout::REGIONS;

#[cfg(test)]
pub(in crate::simulation) struct HistogramReference;

#[cfg(test)]
#[cube]
impl Kernel for HistogramReference {
    type Input = SummaryReferenceInput;

    fn execute(input: SummaryReferenceInput, space: &Partitioning) {
        let mut input = SummaryReferenceTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                if members.item < HISTOGRAM_BINS as u32 {
                    economy.reference_histogram(&mut input.control, members.item);
                }
            }
        }
    }
}

#[cfg(test)]
#[cube]
impl<'a> EconomyView<'a> {
    fn reference_histogram(&self, control: &mut [u32], bin: u32) {
        let config = self.ledger.config;
        let mut total = 0u32;
        for actor in 0..config.actors {
            if self.actors.kind(actor).bits() == ActorKind::HOUSEHOLD_WORD {
                let members = consumption::consumers(&self.ledger, actor);
                total += select(
                    wealth_bin::<Ledger>(&self.ledger, actor, members) == bin,
                    members,
                    0u32,
                );
                total += select(
                    SummaryLayout::WEALTH_BINS as u32
                        + histogram_region(&self.actors, config, actor)
                        == bin,
                    self.ledger.number(Field::Shortage, actor),
                    0u32,
                );
            }
        }
        let target = select(
            bin < SummaryLayout::WEALTH_BINS as u32,
            SummaryLayout::WEALTH_START as u32 + bin,
            SummaryLayout::REGIONS_START as u32 + bin - SummaryLayout::WEALTH_BINS as u32,
        ) as usize;
        control[target] = control[target] + total;
    }
}

#[cfg(test)]
#[cube]
impl Kernel for SummaryReference {
    type Input = SummaryReferenceInput;

    fn execute(input: SummaryReferenceInput, space: &Partitioning) {
        let mut input = SummaryReferenceTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                economy.summarize(&mut input.bundles, &mut input.control, members.item);
            }
        }
    }
}

#[cfg(test)]
#[derive(CubeType)]
struct ObservationTotals {
    values: Array<Ticks>,
}

#[cfg(test)]
#[cube]
impl ObservationTotals {
    fn new() -> Self {
        let mut totals = Array::<Ticks>::new(SummaryLayout::METRICS);
        for metric in 0..SummaryLayout::METRICS {
            totals[metric] = zero();
        }
        totals[SummaryLayout::MINIMUM_WAGE as usize] = ticks(u32::MAX, u32::MAX);
        totals[SummaryLayout::MINIMUM_PRICE as usize] = ticks(u32::MAX, u32::MAX);
        for good in 0u32..Good::COUNT as u32 {
            totals[(SummaryLayout::WAGE_MINIMA + good) as usize] = ticks(u32::MAX, u32::MAX);
            totals[(SummaryLayout::PRICE_MINIMA + good) as usize] = ticks(u32::MAX, u32::MAX);
        }
        ObservationTotals { values: totals }
    }

    fn add(&mut self, control: &mut [u32], metric: u32, value: Ticks) {
        let index = metric as usize;
        self.values[index] = plus(self.values[index], value).record(control);
    }

    fn lower(&mut self, metric: u32, value: Ticks) {
        let index = metric as usize;
        self.values[index] = minimum(self.values[index], value);
    }

    fn raise(&mut self, metric: u32, value: Ticks) {
        let index = metric as usize;
        self.values[index] = maximum(self.values[index], value);
    }

    fn price(&mut self, control: &mut [u32], good: u32, price: Ticks) {
        self.add(control, SummaryLayout::PRICE_COUNTS + good, ticks(1, 0));
        self.lower(SummaryLayout::PRICE_MINIMA + good, price);
        self.raise(SummaryLayout::PRICE_MAXIMA + good, price);
        self.add(control, SummaryLayout::PRICE_TOTALS + good, price);
        self.add(
            control,
            SummaryLayout::PRICE_SQUARES + good,
            times32(price.extract(LOW_WORD), price.extract(LOW_WORD)),
        );
        self.lower(SummaryLayout::MINIMUM_PRICE, price);
        self.raise(SummaryLayout::MAXIMUM_PRICE, price);
    }

    fn write(&self, bundles: &mut Words, id: u32) {
        for metric in 0u32..SummaryLayout::METRICS as u32 {
            let base = (id * SummaryLayout::METRICS as u32 + metric) * TICK_WORDS as u32;
            write_tick_words(bundles, base as usize, self.values[metric as usize]);
        }
    }
}

#[cfg(test)]
#[cube]
impl<'a> EconomyView<'a> {
    fn summarize(&self, bundles: &mut Words, control: &mut [u32], id: u32) {
        let config = self.ledger.config;
        let groups = ceildiv(config.actors, SummaryLayout::ACTORS_PER_GROUP);
        if id < groups {
            let mut totals = ObservationTotals::new();
            let count = config.actors;
            for offset in 0..ceildiv(count - id, groups) {
                let actor = id + offset * groups;
                let recorded = plus(
                    self.ledger.value(Field::Cash, actor),
                    self.ledger.value(Field::Escrow, actor),
                )
                .record(control);
                totals.add(control, SummaryLayout::CASH, recorded);
                totals.add(
                    control,
                    SummaryLayout::CASH,
                    self.ledger.value(Field::DeliveryEscrow, actor),
                );
                let rent = self.ledger.value(Field::RentTreasury, actor);
                totals.add(control, SummaryLayout::RENT_COLLECTED, rent);
                totals.add(
                    control,
                    SummaryLayout::RENT_ARREARS,
                    self.ledger.value(Field::RentArrears, actor),
                );
                totals.add(
                    control,
                    SummaryLayout::CASH,
                    self.ledger.value(Field::RentPending, actor),
                );
                let payroll_reserve = self.ledger.value(Field::PayrollReserve, actor);
                let tax = self.ledger.value(Field::TaxTreasury, actor);
                let charge = self.ledger.value(Field::ChargeTreasury, actor);
                totals.add(control, SummaryLayout::PAYROLL_RESERVES, payroll_reserve);
                totals.add(control, SummaryLayout::INCOME_TAX, tax);
                totals.add(control, SummaryLayout::EMPLOYEE_CHARGES, charge);
                let recorded =
                    plus(payroll_reserve, plus(tax, charge).record(control)).record(control);
                totals.add(control, SummaryLayout::CASH, recorded);
                if comptime!(config.payroll == Feature::Enabled) {
                    let accrued = PayrollAccrual::new(
                        self.ledger.value(Field::GrossIncome, actor),
                        employment::payroll_members(&self.actors, config, actor),
                        config,
                        control,
                    );
                    if !equal(payroll_reserve, accrued.reserve)
                        || !equal(tax, accrued.tax)
                        || !equal(charge, accrued.charge)
                    {
                        KernelFaults::new(comptime!(FaultFlags::PAYROLL_MISMATCH)).record(control);
                    }
                }
                for g in 0u32..Good::COUNT as u32 {
                    totals.add(
                        control,
                        SummaryLayout::INVENTORIES + g,
                        self.ledger.value_at(g + 1u32, actor),
                    );
                }
                if !equal(self.ledger.value(Field::Escrow, actor), zero())
                    || !equal(self.ledger.value(Field::Pipeline, actor), zero())
                    || !equal(self.ledger.value(Field::Due, actor), zero())
                {
                    KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
                }
                let employer = self.ledger.number(Field::Employer, actor);
                if employer > 0
                    && employer <= config.actors
                    && self.actors.kind(max(employer, 1) - 1).bits()
                        == comptime!(Good::Railway as u32)
                {
                    totals.add(
                        control,
                        SummaryLayout::TRANSPORT_WORKERS,
                        self.ledger.value(Field::Employed, actor),
                    );
                }
                totals.add(
                    control,
                    SummaryLayout::CARTAGE_MINUTES,
                    self.ledger.value(Field::CartageMinutes, actor),
                );
                totals.add(
                    control,
                    SummaryLayout::CARTAGE_RECEIPTS,
                    self.ledger.value(Field::CartageIncome, actor),
                );
                totals.add(
                    control,
                    SummaryLayout::AWAITING_PICKUP,
                    self.ledger.value(Field::RoadFreight, actor),
                );
                let k = self.actors.kind(actor);
                match k.bits() {
                    ActorKind::HOUSEHOLD_WORD => {
                        totals.add(
                            control,
                            SummaryLayout::HOMELESS_HOUSEHOLDS,
                            ticks(
                                u32::cast_from(
                                    self.ledger.number(Field::LivingMembers, actor) > 0
                                        && self.ledger.number(Field::HousingStatus, actor)
                                            == comptime!(
                                                crate::domain::HousingState::Homeless as u32
                                            ),
                                ),
                                0,
                            ),
                        );
                        totals.add(
                            control,
                            SummaryLayout::EMPLOYED,
                            self.ledger.value(Field::Employed, actor),
                        );
                        totals.add(
                            control,
                            SummaryLayout::SHORTAGES,
                            self.ledger.value(Field::Shortage, actor),
                        );
                        totals.add(
                            control,
                            SummaryLayout::CONSUMED,
                            self.ledger.value(Field::Consumed, actor),
                        );
                    }
                    _ => {
                        totals.add(
                            control,
                            SummaryLayout::INVENTORIES + k.output() - 1,
                            self.ledger.value(Field::Pipeline, actor),
                        );
                        totals.add(
                            control,
                            SummaryLayout::PRODUCED + k.output() - 1,
                            self.ledger.value(Field::Produced, actor),
                        );
                        totals.add(
                            control,
                            SummaryLayout::DISTRIBUTORS,
                            ticks(
                                u32::cast_from(
                                    self.ledger.number(Field::EnterpriseModel, actor) == 1
                                        && self.ledger.number(Field::EnterpriseStatus, actor)
                                            != comptime!(
                                                crate::domain::enterprise::EnterpriseState::Closed
                                                    as u32
                                            ),
                                ),
                                0,
                            ),
                        );
                        totals.add(
                            control,
                            SummaryLayout::CLOSURES,
                            ticks(
                                u32::cast_from(
                                    self.ledger.number(Field::EnterpriseStatus, actor) == 4,
                                ),
                                0,
                            ),
                        );
                        let status = self.ledger.number(Field::EnterpriseStatus, actor);
                        let trading = status
                            > comptime!(crate::domain::enterprise::EnterpriseState::Forming as u32)
                            && status
                                < comptime!(
                                    crate::domain::enterprise::EnterpriseState::Liquidating as u32
                                );
                        if trading {
                            let good = k.output() - 1;
                            let wage = self.ledger.value(Field::Wage, actor);
                            totals.add(control, SummaryLayout::FIRMS_BY_GOOD + good, ticks(1, 0));
                            totals.lower(SummaryLayout::WAGE_MINIMA + good, wage);
                            totals.raise(SummaryLayout::WAGE_MAXIMA + good, wage);
                            totals.add(control, SummaryLayout::WAGE_TOTALS + good, wage);
                            totals.add(
                                control,
                                SummaryLayout::WAGE_SQUARES + good,
                                times32(wage.extract(LOW_WORD), wage.extract(LOW_WORD)),
                            );
                            totals.lower(SummaryLayout::MINIMUM_WAGE, wage);
                            totals.raise(SummaryLayout::MAXIMUM_WAGE, wage);
                            if pricing::stocked::<Ledger>(&self.ledger, actor, k.output()) {
                                let price = self.ledger.value(Field::Price, actor);
                                totals.price(control, good, price);
                            }
                            if pricing::merchant(&self.ledger, actor) {
                                for item in 1..Good::COUNT as u32 + 1 {
                                    let field = pricing::retail_field(
                                        config,
                                        item,
                                        comptime!(crate::domain::RetailAccount::Quote),
                                    );
                                    let price = self.ledger.value_at(field, actor);
                                    if item != k.output()
                                        && !equal(price, zero())
                                        && !equal(self.ledger.value_at(item, actor), zero())
                                    {
                                        totals.price(control, item - 1, price);
                                    }
                                }
                            }
                        }
                    }
                }
                match k.bits() {
                    ActorKind::HOUSEHOLD_WORD => {
                        let working = self.ledger.number(Field::Worker, actor) != NO_ACTOR
                            && self.ledger.number(Field::LivingMembers, actor) > 0;
                        let subsistence =
                            comptime!(config.economy == crate::domain::Economy::Industrial)
                                && self.ledger.number(Field::LandPlots, actor) > 0;
                        let category = select(working, select(subsistence, 1u32, 0u32), 2u32);
                        let metric = SummaryLayout::WORKFORCE + category;
                        if comptime!(config.cohorts == Feature::Enabled) {
                            let living = self.ledger.number(Field::LivingMembers, actor);
                            let workers =
                                min(living, self.ledger.number(Field::EligibleWorkers, actor));
                            totals.add(
                                control,
                                SummaryLayout::INACTIVE,
                                ticks(living - workers, 0),
                            );
                            totals.add(control, metric, ticks(workers, 0));
                        } else {
                            totals.add(control, metric, ticks(1, 0));
                        }
                        totals.add(
                            control,
                            SummaryLayout::RURAL_EMPLOYED,
                            select(
                                subsistence,
                                self.ledger.value(Field::Employed, actor),
                                zero(),
                            ),
                        );
                        totals.add(
                            control,
                            SummaryLayout::HOUSEHOLD_CASH,
                            self.ledger.value(Field::Cash, actor),
                        );
                    }
                    _ => {
                        let good = k.output() - 1;
                        let status = self.ledger.number(Field::EnterpriseStatus, actor);
                        if status < 4 {
                            let category = select(
                                k.output() == comptime!(Good::Housing as u32),
                                3u32,
                                self.ledger.number(Field::EnterpriseModel, actor),
                            );
                            totals.add(control, SummaryLayout::ACTIVE_BY_GOOD + good, ticks(1, 0));
                            totals.add(
                                control,
                                SummaryLayout::BUSINESS_TYPES + category,
                                ticks(1, 0),
                            );
                            totals.add(
                                control,
                                SummaryLayout::BUSINESS_STATES + status,
                                ticks(1, 0),
                            );
                        }
                        totals.add(
                            control,
                            SummaryLayout::FIRM_CASH + good,
                            self.ledger.value(Field::Cash, actor),
                        );
                        totals.add(
                            control,
                            SummaryLayout::BUSINESS_OPENING + good,
                            self.ledger.value(Field::BusinessOpeningCash, actor),
                        );
                        totals.add(
                            control,
                            SummaryLayout::BUSINESS_CLOSING + good,
                            self.ledger.value(Field::BusinessClosingCash, actor),
                        );
                        totals.add(
                            control,
                            SummaryLayout::BUSINESS_REVENUE + good,
                            self.ledger.value(Field::BusinessRevenue, actor),
                        );
                    }
                }
                let mut transit = ticks(0u32, 0u32);
                for good in 0u32..Good::COUNT as u32 {
                    let held = self.ledger.value_at(TRANSIT_FIELDS as u32 + good, actor);
                    totals.add(control, SummaryLayout::TRANSIT + good, held);
                    let household_output =
                        self.ledger.value_at(PRODUCTION_FIELDS as u32 + good, actor);
                    totals.add(
                        control,
                        SummaryLayout::HOUSEHOLD_PRODUCTION + good,
                        household_output,
                    );
                    totals.add(control, SummaryLayout::PRODUCED + good, household_output);
                    totals.add(
                        control,
                        SummaryLayout::USED + good,
                        self.ledger.value_at(USED_FIELDS as u32 + good, actor),
                    );
                    totals.add(
                        control,
                        SummaryLayout::CONSUMPTION + good,
                        self.ledger
                            .value_at(CONSUMPTION_FIELDS as u32 + good, actor),
                    );
                    let mut in_ring = zero();
                    for slot in 0u32..config.ring {
                        in_ring = plus(
                            in_ring,
                            self.ledger.value_at(
                                BASE_FIELDS as u32
                                    + (Good::COUNT as u32 + good) * config.ring
                                    + slot,
                                actor,
                            ),
                        )
                        .record(control);
                        in_ring = plus(
                            in_ring,
                            self.ledger
                                .value_at(BASE_FIELDS as u32 + good * config.ring + slot, actor),
                        )
                        .record(control);
                    }
                    if !equal(in_ring, held) {
                        KernelFaults::new(comptime!(FaultFlags::TRANSIT_MISMATCH)).record(control);
                    }
                    transit = plus(transit, held).record(control);
                }
                if !equal(transit, self.ledger.value(Field::Transit, actor)) {
                    KernelFaults::new(comptime!(FaultFlags::TRANSIT_MISMATCH)).record(control);
                }
            }
            totals.write(bundles, id);
        }
    }
}

#[cube]
impl<'a> Ledger<'a> {
    pub(in crate::simulation::economy) fn inspect(
        &self,
        proposals: &mut Words,
        parameters: &EconomyParameters,
        id: u32,
    ) {
        if id < self.config.fields {
            store(proposals, id, self.value_at(id, parameters.offset));
        }
    }
}
