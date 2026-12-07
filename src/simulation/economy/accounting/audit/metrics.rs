use super::*;
use crate::domain::{
    ActorRows, Economy, HousingState,
    codes::{WordCode, word_codes},
    enterprise::EnterpriseModel,
};
use crate::simulation::parallel::reduction::{checked_sum, combine_metrics, reduce_metric};
use crate::simulation::parallel::workgroup::WorkgroupTree;
use crate::simulation::storage::codes::CodeExpand;
use crate::simulation::system::{Kernel, Partitioning};
use bytemuck::{Pod, Zeroable};

const METRIC_PLANE_WIDTH: u32 = PlaneProfile::WIDTH;
const HOUSING_BUSINESS_TYPE: u32 = 3;

word_codes! {
    #[derive(Clone, Copy)]
    enum MetricOperation {
        Sum = 0,
        Minimum = 1 => MINIMUM_WORD,
        Maximum = 2,
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    enum LaborCategory {
        Workforce = 0,
        Subsistence = 1,
        Inactive = 2,
    }
}

#[derive(Clone, Copy)]
enum MetricScope {
    Everyone,
    Households,
    Output(u32),
    Firms,
}

impl MetricScope {
    const FIRMS_WORD: u32 = Good::COUNT as u32 + 1;

    fn word(self) -> u32 {
        match self {
            Self::Everyone => NO_ACTOR,
            Self::Households => ActorKind::HOUSEHOLD_WORD,
            Self::Output(good) => good,
            Self::Firms => Self::FIRMS_WORD,
        }
    }
}

#[repr(C)]
#[derive(CubeType, Clone, Copy, Pod, Zeroable)]
struct Metric {
    field: u32,
    kind: u32,
    operation: u32,
    source: u32,
}

impl Metric {
    fn definition(metric: u32) -> Self {
        use SummaryLayout as S;
        let goods = Good::COUNT as u32;
        let measured =
            |source: Source, field, scope: MetricScope, operation: MetricOperation| Self {
                source: source.word(),
                field,
                kind: scope.word(),
                operation: operation.word(),
            };
        let sum = |source, field, scope| measured(source, field, scope, MetricOperation::Sum);
        let field = |coordinate: Field, scope| sum(Source::Field, coordinate as u32, scope);
        let account =
            |account: GoodAccount, offset| account.first_column() as u32 + metric - offset;
        match metric {
            S::CASH => sum(Source::Cash, 0, MetricScope::Everyone),
            S::PAYROLL_RESERVES => field(Field::PayrollReserve, MetricScope::Everyone),
            S::INCOME_TAX => field(Field::TaxTreasury, MetricScope::Everyone),
            S::EMPLOYEE_CHARGES => field(Field::ChargeTreasury, MetricScope::Everyone),
            S::RENT_COLLECTED => field(Field::RentTreasury, MetricScope::Everyone),
            S::RENT_ARREARS => field(Field::RentArrears, MetricScope::Everyone),
            S::HOMELESS_HOUSEHOLDS => sum(Source::Homeless, 0, MetricScope::Households),
            S::EMPLOYED => field(Field::Employed, MetricScope::Households),
            S::SHORTAGES => field(Field::Shortage, MetricScope::Households),
            S::INVENTORIES..S::TRANSIT => sum(
                Source::Inventory,
                account(GoodAccount::Inventory, S::INVENTORIES),
                MetricScope::Everyone,
            ),
            S::TRANSIT..S::PRODUCED => sum(
                Source::Field,
                account(GoodAccount::Transit, S::TRANSIT),
                MetricScope::Everyone,
            ),
            S::PRODUCED..S::USED => sum(
                Source::Produced,
                account(GoodAccount::HouseholdOutput, S::PRODUCED),
                MetricScope::Everyone,
            ),
            S::USED..S::CONSUMED => sum(
                Source::Field,
                account(GoodAccount::Used, S::USED),
                MetricScope::Everyone,
            ),
            S::CONSUMED => field(Field::Consumed, MetricScope::Households),
            S::HOUSEHOLD_PRODUCTION..S::DISTRIBUTORS => sum(
                Source::Field,
                account(GoodAccount::HouseholdOutput, S::HOUSEHOLD_PRODUCTION),
                MetricScope::Everyone,
            ),
            S::DISTRIBUTORS => sum(Source::Distributor, 0, MetricScope::Firms),
            S::CLOSURES => sum(Source::Closure, 0, MetricScope::Firms),
            S::CONSUMPTION..S::MINIMUM_WAGE => sum(
                Source::Field,
                account(GoodAccount::Consumption, S::CONSUMPTION),
                MetricScope::Everyone,
            ),
            S::MINIMUM_WAGE | S::MAXIMUM_WAGE | S::MINIMUM_PRICE | S::MAXIMUM_PRICE => {
                let operation = match metric {
                    S::MINIMUM_WAGE | S::MINIMUM_PRICE => MetricOperation::Minimum,
                    _ => MetricOperation::Maximum,
                };
                match metric {
                    S::MINIMUM_WAGE | S::MAXIMUM_WAGE => measured(
                        Source::QuoteField,
                        Field::Wage as u32,
                        MetricScope::Firms,
                        operation,
                    ),
                    _ => measured(
                        Source::PriceField,
                        Field::Price as u32,
                        MetricScope::Firms,
                        operation,
                    ),
                }
            }
            S::FIRMS_BY_GOOD..S::WORKFORCE => {
                let index = (metric - S::FIRMS_BY_GOOD) % goods;
                let quote = |coordinate: Field, source, operation| {
                    measured(
                        source,
                        coordinate as u32,
                        MetricScope::Output(index + 1),
                        operation,
                    )
                };
                match metric - index {
                    S::FIRMS_BY_GOOD => {
                        quote(Field::Price, Source::QuotedFirm, MetricOperation::Sum)
                    }
                    S::WAGE_MINIMA => {
                        quote(Field::Wage, Source::QuoteField, MetricOperation::Minimum)
                    }
                    S::WAGE_MAXIMA => {
                        quote(Field::Wage, Source::QuoteField, MetricOperation::Maximum)
                    }
                    S::WAGE_TOTALS => quote(Field::Wage, Source::QuoteField, MetricOperation::Sum),
                    S::WAGE_SQUARES => {
                        quote(Field::Wage, Source::QuoteSquare, MetricOperation::Sum)
                    }
                    S::PRICE_MINIMA => {
                        quote(Field::Price, Source::PriceField, MetricOperation::Minimum)
                    }
                    S::PRICE_MAXIMA => {
                        quote(Field::Price, Source::PriceField, MetricOperation::Maximum)
                    }
                    S::PRICE_TOTALS => {
                        quote(Field::Price, Source::PriceField, MetricOperation::Sum)
                    }
                    S::PRICE_SQUARES => {
                        quote(Field::Price, Source::PriceSquare, MetricOperation::Sum)
                    }
                    _ => unreachable!("summary quote metric"),
                }
            }
            S::WORKFORCE | S::SUBSISTENCE | S::INACTIVE => sum(
                Source::Labor,
                metric - S::WORKFORCE,
                MetricScope::Households,
            ),
            S::RURAL_EMPLOYED => sum(
                Source::RuralEmployed,
                Field::Employed as u32,
                MetricScope::Households,
            ),
            S::TRANSPORT_WORKERS => sum(
                Source::TransportEmployment,
                Field::Employed as u32,
                MetricScope::Households,
            ),
            S::CARTAGE_MINUTES => field(Field::CartageMinutes, MetricScope::Everyone),
            S::CARTAGE_RECEIPTS => field(Field::CartageIncome, MetricScope::Everyone),
            S::AWAITING_PICKUP => field(Field::RoadFreight, MetricScope::Everyone),
            S::HOUSEHOLD_CASH => field(Field::Cash, MetricScope::Households),
            S::ACTIVE_BY_GOOD..S::BUSINESS_TYPES => sum(
                Source::ActiveFirm,
                0,
                MetricScope::Output(metric - S::ACTIVE_BY_GOOD + 1),
            ),
            S::BUSINESS_TYPES..S::BUSINESS_STATES => sum(
                Source::BusinessType,
                metric - S::BUSINESS_TYPES,
                MetricScope::Firms,
            ),
            S::BUSINESS_STATES..S::FIRM_CASH => sum(
                Source::BusinessState,
                metric - S::BUSINESS_STATES,
                MetricScope::Firms,
            ),
            S::FIRM_CASH..S::PRICE_COUNTS => {
                let index = (metric - S::FIRM_CASH) % goods;
                let coordinate = match metric - index {
                    S::FIRM_CASH => Field::Cash,
                    S::BUSINESS_OPENING => Field::BusinessOpeningCash,
                    S::BUSINESS_CLOSING => Field::BusinessClosingCash,
                    S::BUSINESS_REVENUE => Field::BusinessRevenue,
                    _ => unreachable!("summary firm metric"),
                };
                field(coordinate, MetricScope::Output(index + 1))
            }
            S::PRICE_COUNTS.. => sum(
                Source::PricedFirm,
                0,
                MetricScope::Output(metric - S::PRICE_COUNTS + 1),
            ),
        }
    }

    fn population(&self) -> MetricPopulation {
        match self.kind {
            ActorKind::HOUSEHOLD_WORD | NO_ACTOR => MetricPopulation::Actors,
            _ => MetricPopulation::Firms,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum MetricPopulation {
    Actors,
    Firms,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum MetricReduction {
    Shared,
    PlaneSum,
}

struct MetricSet {
    ids: CubeTensor,
    groups: usize,
    population: MetricPopulation,
    reduction: MetricReduction,
}

impl MetricSet {
    fn new(
        device: &Device,
        metrics: &[Metric],
        actors: &ActorRows,
        population: MetricPopulation,
    ) -> Self {
        let ids = metrics
            .iter()
            .enumerate()
            .filter_map(|(index, metric)| {
                (metric.population() == population).then_some(index as u32)
            })
            .collect::<Vec<_>>();
        let count = match population {
            MetricPopulation::Actors => actors.len(),
            MetricPopulation::Firms => actors.firms(),
        };
        let reduction = match (
            population,
            device.capabilities.plane_profile(device.workgroup),
            ids.iter()
                .all(|&id| metrics[id as usize].operation == MetricOperation::Sum.word()),
        ) {
            (MetricPopulation::Actors, PlaneProfile::Wide, true)
                if !cfg!(all(target_os = "macos", target_arch = "x86_64")) =>
            {
                MetricReduction::PlaneSum
            }
            _ => MetricReduction::Shared,
        };
        Self {
            ids: device.tensor(&ids),
            groups: count.div_ceil(TILE_ACTORS).max(1),
            population,
            reduction,
        }
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    enum Source {
        Field = 0,
        Cash = 1 => CASH,
        Inventory = 2 => INVENTORY,
        Produced = 3 => PRODUCED,
        QuotedFirm = 4 => QUOTED_FIRM,
        Distributor = 5 => DISTRIBUTOR,
        Closure = 6 => CLOSURE,
        QuoteSquare = 7 => QUOTE_SQUARE,
        Homeless = 8 => HOMELESS,
        Labor = 9 => LABOR,
        ActiveFirm = 10 => ACTIVE_FIRM,
        BusinessType = 11 => BUSINESS_TYPE,
        BusinessState = 12 => BUSINESS_STATE,
        QuoteField = 13,
        PriceField = 14 => PRICE_FIELD,
        PriceSquare = 15 => PRICE_SQUARE,
        PricedFirm = 16 => PRICED_FIRM,
        RuralEmployed = 17 => RURAL_EMPLOYED,
        TransportEmployment = 18 => TRANSPORT_EMPLOYMENT,
    }
}

#[cube]
impl Code<EnterpriseState> {
    fn is_trading(&self) -> bool {
        self.bits() > code_word::<EnterpriseState>(EnterpriseState::Forming)
            && self.before(EnterpriseState::Liquidating)
    }
}

pub(in crate::simulation) struct AuditBuffers {
    metrics: CubeTensor,
    sets: [MetricSet; 2],
    groups: CubeTensor,
}

impl AuditBuffers {
    pub fn new(device: &Device, actors: &ActorRows) -> Self {
        let metrics = (0..SummaryLayout::METRICS as u32)
            .map(Metric::definition)
            .collect::<Vec<_>>();
        let sets = [MetricPopulation::Actors, MetricPopulation::Firms]
            .map(|population| MetricSet::new(device, &metrics, actors, population));
        let groups = metrics
            .iter()
            .map(|metric| sets[metric.population() as usize].groups as u32)
            .collect::<Vec<_>>();
        Self {
            metrics: device.tensor(bytemuck::cast_slice(&metrics)),
            sets,
            groups: device.tensor(&groups),
        }
    }

    pub fn summarize(&self, input: AuditInput<'_>) -> Result<()> {
        input.check_actors();
        let DeviceEconomy {
            device,
            state,
            actors,
            config,
        } = input.economy;
        for set in &self.sets {
            MetricSummary::launch_tiled(
                device,
                dispatch(device.workgroup, set.groups, set.ids.meta.num_elements()),
                |_| SummaryInputLaunch {
                    state: state.buffer_arg(),
                    actors: actors.buffer_arg(),
                    config: config.launch(),
                    spatial: input.spatial.buffer_arg(),
                    metrics: self.metrics.buffer_arg(),
                    ids: set.ids.buffer_arg(),
                    output: input.partials.buffer_arg(),
                    control: input.control.buffer_arg(),
                    groups: set.groups as u32,
                    population: set.population,
                    reduction: set.reduction,
                },
            );
        }
        parallel::reduction::summary(
            device,
            input.partials,
            input.summary,
            input.control,
            &self.groups,
        )
    }
}

#[derive(CubeType, CubeLaunch)]
struct SummaryInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    spatial: Box<[u32]>,
    metrics: Box<[u32]>,
    ids: Box<[u32]>,
    output: Box<[u32]>,
    control: Box<[u32]>,
    groups: u32,
    #[cube(comptime)]
    population: MetricPopulation,
    #[cube(comptime)]
    reduction: MetricReduction,
}

#[derive(CubeType)]
struct SummaryTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    spatial: Words,
    metrics: Words,
    ids: Words,
    output: Words,
    control: Box<[u32]>,
    groups: u32,
    #[cube(comptime)]
    population: MetricPopulation,
    #[cube(comptime)]
    reduction: MetricReduction,
}

#[cube]
impl SummaryTiles {
    fn of(input: SummaryInput) -> SummaryTiles {
        SummaryTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            spatial: Words::buffer(&input.spatial),
            metrics: Words::buffer(&input.metrics),
            ids: Words::buffer(&input.ids),
            output: Words::buffer(&input.output),
            control: input.control,
            groups: input.groups,
            population: comptime!(input.population),
            reduction: comptime!(input.reduction),
        }
    }
}

struct MetricSummary;

#[cube]
impl Kernel for MetricSummary {
    type Input = SummaryInput;

    fn execute(input: SummaryInput, space: &Partitioning) {
        let mut input = SummaryTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let block = members.group;
                if block < input.groups {
                    let metric = input.ids.get(group.coord(LANES) as u32);
                    let total = input.measure(metric, block, &members);
                    if members.unit == 0 {
                        let base = block * SummaryLayout::METRICS as u32 + metric;
                        input.output.set_amount(
                            base * comptime!(TICK_WORDS as u32),
                            ticks(u32::cast_from(total), u32::cast_from(total >> 32)),
                        );
                    }
                }
            }
        }
    }
}

#[cube]
impl Metric {
    fn of(metrics: &Words, metric: u32) -> Self {
        let base = metric * 4;
        Metric {
            field: metrics.get(base),
            kind: metrics.get(base + 1),
            operation: metrics.get(base + 2),
            source: metrics.get(base + 3),
        }
    }

    fn identity(&self) -> u64 {
        select(
            self.operation == MetricOperation::MINIMUM_WORD,
            u64::MAX,
            0u64,
        )
    }

    fn includes_kind(&self, kind: u32) -> bool {
        self.kind == NO_ACTOR
            || self.kind == kind
            || (self.kind == Good::COUNT as u32 + 1 && kind > 0)
    }

    fn needs_stock(&self) -> bool {
        match self.source {
            Source::PRICE_FIELD | Source::PRICE_SQUARE | Source::PRICED_FIRM => true,
            _ => false,
        }
    }

    fn needs_quote(&self) -> bool {
        self.needs_stock()
            || self.source == code_word::<Source>(Source::QuoteField)
            || self.source == code_word::<Source>(Source::QuoteSquare)
            || self.source == code_word::<Source>(Source::QuotedFirm)
    }

    fn value(
        &self,
        ledger: &TickLedger<'_>,
        actors: &ActorTable,
        control: &mut [u32],
        actor: u32,
        actor_kind: u32,
    ) -> u64 {
        let config = ledger.config;
        let mut amount = native(ledger.value_at(self.field, actor));
        match self.source {
            Source::CASH => {
                for coordinate in [
                    Field::Escrow as u32,
                    Field::PayrollReserve as u32,
                    Field::TaxTreasury as u32,
                    Field::ChargeTreasury as u32,
                    Field::RentPending as u32,
                    Field::DeliveryEscrow as u32,
                ] {
                    amount =
                        checked_sum(amount, native(ledger.value_at(coordinate, actor)), control);
                }
            }
            Source::INVENTORY => {
                if actor_kind == self.field {
                    amount = checked_sum(
                        amount,
                        native(ledger.value(Field::Pipeline, actor)),
                        control,
                    );
                }
            }
            Source::PRODUCED => {
                if actor_kind == self.field - PRODUCTION_FIELDS as u32 + 1 {
                    amount = checked_sum(
                        amount,
                        native(ledger.value(Field::Produced, actor)),
                        control,
                    );
                }
            }
            Source::QUOTED_FIRM | Source::PRICED_FIRM => amount = 1,
            Source::DISTRIBUTOR => {
                amount = u64::cast_from(
                    ledger
                        .code::<EnterpriseModel>(actor)
                        .is(EnterpriseModel::Distributor)
                        && ledger
                            .code::<EnterpriseState>(actor)
                            .is_not(EnterpriseState::Closed),
                )
            }
            Source::CLOSURE => {
                amount = u64::cast_from(
                    ledger
                        .code::<EnterpriseState>(actor)
                        .is(EnterpriseState::Closed),
                )
            }
            Source::QUOTE_SQUARE | Source::PRICE_SQUARE => {
                amount &= 0xffff_ffff;
                amount *= amount;
            }
            Source::LABOR => {
                let working = ledger.number(Field::Worker, actor) != NO_ACTOR
                    && ledger.number(Field::LivingMembers, actor) > 0;
                let subsistence = comptime!(config.economy == Economy::Industrial)
                    && ledger.number(Field::LandPlots, actor) > 0;
                let category = Code::<LaborCategory>::select(
                    working,
                    Code::<LaborCategory>::select(
                        subsistence,
                        Code::<LaborCategory>::of(LaborCategory::Subsistence),
                        Code::<LaborCategory>::of(LaborCategory::Workforce),
                    ),
                    Code::<LaborCategory>::of(LaborCategory::Inactive),
                )
                .bits();
                amount = u64::cast_from(category == self.field);
                if comptime!(config.cohorts == Feature::Enabled) {
                    let living = ledger.number(Field::LivingMembers, actor);
                    let workers = min(living, ledger.number(Field::EligibleWorkers, actor));
                    amount = u64::cast_from(select(
                        self.field == code_word::<LaborCategory>(LaborCategory::Inactive),
                        living - workers,
                        select(category == self.field, workers, 0),
                    ));
                }
            }
            Source::TRANSPORT_EMPLOYMENT => {
                let employer = ledger.number(Field::Employer, actor);
                amount *= u64::cast_from(
                    employer > 0
                        && employer <= config.actors
                        && actors
                            .kind(min(max(employer, 1), config.actors) - 1)
                            .produces(Good::Railway),
                );
            }
            Source::RURAL_EMPLOYED => {
                amount *= u64::cast_from(
                    comptime!(config.economy == Economy::Industrial)
                        && ledger.number(Field::LandPlots, actor) > 0,
                );
            }
            Source::ACTIVE_FIRM => {
                amount = u64::cast_from(
                    ledger
                        .code::<EnterpriseState>(actor)
                        .before(EnterpriseState::Closed),
                );
            }
            Source::BUSINESS_TYPE => {
                let category = select(
                    actor_kind == good_word(Good::Housing),
                    HOUSING_BUSINESS_TYPE,
                    ledger.code::<EnterpriseModel>(actor).bits(),
                );
                amount = u64::cast_from(
                    category == self.field
                        && ledger
                            .code::<EnterpriseState>(actor)
                            .before(EnterpriseState::Closed),
                );
            }
            Source::BUSINESS_STATE => {
                amount =
                    u64::cast_from(ledger.number(Field::EnterpriseStatus, actor) == self.field);
            }
            Source::HOMELESS => {
                amount = u64::cast_from(
                    ledger.number(Field::LivingMembers, actor) > 0
                        && ledger
                            .code::<HousingState>(actor)
                            .is(HousingState::Homeless),
                );
            }
            _ => (),
        }
        amount
    }
}

#[cube]
impl SummaryTiles {
    fn firm_index_offset(&self) -> u32 {
        SpatialSegments::new(
            self.config.spatial_side * self.config.spatial_side,
            self.config.actors,
        )
        .total(SpatialSegment::Firms)
    }

    fn members(&self, firms: u32) -> u32 {
        match comptime!(self.population) {
            MetricPopulation::Actors => self.config.actors,
            MetricPopulation::Firms => self.spatial.get(firms),
        }
    }

    fn member_actor(
        spatial: &Words,
        #[comptime] population: MetricPopulation,
        firms: u32,
        member: u32,
    ) -> u32 {
        match comptime!(population) {
            MetricPopulation::Actors => member,
            MetricPopulation::Firms => WordWindow::at(spatial, firms + 1).get(member),
        }
    }

    fn measure(&mut self, metric: u32, group: u32, members: &Members) -> u64 {
        let ledger = TickLedger::new(&self.state, &self.config);
        let actors = self.actors.clone();
        let definition = Metric::of(&self.metrics, metric);
        let mut total = definition.identity();
        let firms = self.firm_index_offset();
        let end = min((group + 1) * TILE_ACTORS as u32, self.members(firms));
        let mut member = group * TILE_ACTORS as u32 + members.unit;
        if definition.source == code_word::<Source>(Source::Field) {
            while member < end {
                let actor =
                    Self::member_actor(&self.spatial, comptime!(self.population), firms, member);
                let mut selected = true;
                if definition.kind != NO_ACTOR {
                    selected = definition.includes_kind(actors.kind(actor).bits());
                }
                if selected {
                    total = checked_sum(
                        total,
                        native(ledger.value_at(definition.field, actor)),
                        &mut self.control,
                    );
                }
                member += members.width;
            }
        }
        let priced = definition.needs_stock();
        let quoted = definition.needs_quote();
        while member < end {
            let actor =
                Self::member_actor(&self.spatial, comptime!(self.population), firms, member);
            let actor_kind = actors.kind(actor).bits();
            let mut selected = definition.includes_kind(actor_kind);
            if quoted && selected {
                selected = ledger.code::<EnterpriseState>(actor).is_trading();
            }
            if priced && selected {
                selected = pricing::stocked::<TickLedger>(&ledger, actor, actor_kind);
            }
            if selected {
                let value =
                    definition.value(&ledger, &actors, &mut self.control, actor, actor_kind);
                total = combine_metrics(total, value, definition.operation, &mut self.control);
            }
            if priced
                && ledger
                    .code::<EnterpriseModel>(actor)
                    .is_not(EnterpriseModel::Producer)
            {
                let trading = ledger.code::<EnterpriseState>(actor).is_trading();
                if trading {
                    let global = definition.kind > Good::COUNT as u32;
                    let first = select(global, 1, definition.kind);
                    let last = select(global, Good::COUNT as u32, definition.kind);
                    for good in first..last + 1 {
                        if good != actor_kind && !equal(ledger.value_at(good, actor), zero()) {
                            let quote = ledger.number_at(
                                pricing::retail_field(
                                    &self.config,
                                    good,
                                    comptime!(crate::domain::RetailAccount::Quote),
                                ),
                                actor,
                            );
                            if quote > 0 {
                                let price = u64::cast_from(quote);
                                let amount = match definition.source {
                                    Source::PRICED_FIRM => 1u64,
                                    Source::PRICE_SQUARE => price * price,
                                    _ => price,
                                };
                                total = combine_metrics(
                                    total,
                                    amount,
                                    definition.operation,
                                    &mut self.control,
                                );
                            }
                        }
                    }
                }
            }
            member += members.width;
        }
        match comptime!(self.reduction) {
            MetricReduction::Shared => {
                reduce_metric(total, definition.operation, &mut self.control, members)
            }
            MetricReduction::PlaneSum => reduce_actor_sum(total, &mut self.control, members),
        }
    }
}

#[cube]
fn sum_plane_word(word: u32) -> u64 {
    u64::cast_from(plane_sum(word & 0xffff)) + (u64::cast_from(plane_sum(word >> 16)) << 16)
}

#[cube]
fn reduce_actor_sum(value: u64, control: &mut [u32], members: &Members) -> u64 {
    let low = sum_plane_word(u32::cast_from(value));
    let high = sum_plane_word(u32::cast_from(value >> 32)) + (low >> 32);
    let mut subtotals = WorkgroupTree::planes::<u64>();
    if UNIT_POS_PLANE == 0 {
        if high > u32::MAX as u64 {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
        subtotals[PLANE_POS as usize] = (high << 32) | u64::cast_from(u32::cast_from(low));
    }
    sync_cube();
    let mut total = 0u64;
    if members.unit == 0 {
        for plane in 0..members.width / METRIC_PLANE_WIDTH {
            total = checked_sum(total, subtotals[plane as usize], control);
        }
    }
    total
}
