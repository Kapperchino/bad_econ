use super::*;
use bad_econ_compute::{
    parallel::{
        reduction::{Folded, checked_sum},
        workgroup::Reduction,
    },
    system::Group,
};
use bad_econ_core::table::Reading;
use bad_econ_core::{
    policy::{PolicyPlan, Quantity},
    table,
    table::{At, ColumnSpan, Extents, Key, KeyCount, Table},
    world::TableStore,
};
use bad_econ_domain::{
    Economy, HousingState, RetailAccount,
    codes::word_codes,
    enterprise::EnterpriseModel,
    labor::{Dispute, UnionStanding},
};
use bad_econ_world::tables::Cash;
use std::sync::Arc;

const HOUSING_BUSINESS_TYPE: u32 = 3;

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

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Source {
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
        Strikers = 19 => STRIKERS,
        Strikebreakers = 20 => STRIKEBREAKERS,
        Blacklisted = 21 => BLACKLISTED,
        Dispute = 22 => DISPUTE,
    }
}

const PARTS: u32 = 16;

pub struct Part;

impl Key for Part {
    const COUNT: KeyCount = KeyCount::Fixed(PARTS);
}

#[table]
pub struct Metric {
    field: u32,
    kind: u32,
    operation: Code<Reduction>,
    source: Code<Source>,
    parts: Indexed<Part, Ticks>,
    total: Ticks,
}

struct MetricDefinition {
    field: u32,
    scope: MetricScope,
    operation: Reduction,
    source: Source,
}

impl MetricDefinition {
    fn of(metric: u32) -> Self {
        use SummaryLayout as S;
        let goods = Good::COUNT as u32;
        let measured = |source, field, scope, operation| Self {
            source,
            field,
            scope,
            operation,
        };
        let sum = |source, field, scope| measured(source, field, scope, Reduction::Sum);
        let field = |coordinate: Field, scope| sum(Source::Field, coordinate as u32, scope);
        let account =
            |account: GoodAccount, offset| account.first_column() as u32 + metric - offset;
        match metric {
            S::CASH => sum(Source::Cash, 0, MetricScope::Everyone),
            S::PAYROLL_RESERVES => field(Field::PayrollReserve, MetricScope::Everyone),
            S::INCOME_TAX => field(Field::TaxTreasury, MetricScope::Everyone),
            S::EMPLOYEE_CHARGES => field(Field::ChargeTreasury, MetricScope::Everyone),
            S::PUBLIC_FUNDS => field(Field::PublicFunds, MetricScope::Everyone),
            S::PUBLIC_REVENUE => field(Field::PublicRevenue, MetricScope::Everyone),
            S::PUBLIC_BENEFITS => field(Field::PoorRelief, MetricScope::Everyone),
            S::PUBLIC_WAGES => field(Field::PublicWages, MetricScope::Everyone),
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
                MetricScope::Households,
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
                    S::MINIMUM_WAGE | S::MINIMUM_PRICE => Reduction::Minimum,
                    _ => Reduction::Maximum,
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
                    S::FIRMS_BY_GOOD => quote(Field::Price, Source::QuotedFirm, Reduction::Sum),
                    S::WAGE_MINIMA => quote(Field::Wage, Source::QuoteField, Reduction::Minimum),
                    S::WAGE_MAXIMA => quote(Field::Wage, Source::QuoteField, Reduction::Maximum),
                    S::WAGE_TOTALS => quote(Field::Wage, Source::QuoteField, Reduction::Sum),
                    S::WAGE_SQUARES => quote(Field::Wage, Source::QuoteSquare, Reduction::Sum),
                    S::PRICE_MINIMA => quote(Field::Price, Source::PriceField, Reduction::Minimum),
                    S::PRICE_MAXIMA => quote(Field::Price, Source::PriceField, Reduction::Maximum),
                    S::PRICE_TOTALS => quote(Field::Price, Source::PriceField, Reduction::Sum),
                    S::PRICE_SQUARES => quote(Field::Price, Source::PriceSquare, Reduction::Sum),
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
            S::MEDICAL_OFFICERS => field(Field::MedicalOfficers, MetricScope::Households),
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
            S::PRICE_COUNTS..S::UNION_MEMBERS => sum(
                Source::PricedFirm,
                0,
                MetricScope::Output(metric - S::PRICE_COUNTS + 1),
            ),
            S::UNION_MEMBERS => field(Field::UnionMembers, MetricScope::Firms),
            S::STRIKERS => sum(
                Source::Strikers,
                Field::UnionMembers as u32,
                MetricScope::Firms,
            ),
            S::STRIKEBREAKERS => sum(
                Source::Strikebreakers,
                Field::Employed as u32,
                MetricScope::Households,
            ),
            S::BLACKLISTED => sum(
                Source::Blacklisted,
                Field::EligibleWorkers as u32,
                MetricScope::Households,
            ),
            S::STRIKE_FUNDS => field(Field::StrikeFund, MetricScope::Firms),
            S::DISPUTES.. => sum(Source::Dispute, metric - S::DISPUTES, MetricScope::Firms),
        }
    }
}

pub(super) fn metric_table(device: &Device) -> TableStore {
    TableStore::filled::<Metric, MetricMirror, _>(
        device,
        (0..SummaryLayout::METRICS).map(|row| MetricDefinition::of(row as u32)),
        |metrics, row, definition| {
            metrics.set_field(row, definition.field);
            metrics.set_kind(row, definition.scope.word());
            metrics.set_operation(row, definition.operation.into());
            metrics.set_source(row, definition.source.into());
        },
    )
}

fn conserved_columns<Q: Quantity>() -> Arc<[ColumnSpan]> {
    let schema = Actor::schema();
    let layout = schema.layout(&Extents::assumed());
    PolicyPlan::of([&schema]).conserved[Q::NAME]
        .held
        .iter()
        .map(|&column| layout.span(column))
        .collect()
}

#[cube]
fn held_total(ledger: &Ledger<'_>, control: &mut [u32], actor: u32) -> u64 {
    let columns = comptime!(conserved_columns::<Cash>());
    let mut total = 0u64;
    #[unroll]
    for index in 0..comptime!(columns.len()) {
        let span = comptime!(columns[index]);
        for key in 0..comptime!(span.keys()) {
            total = checked_sum(
                total,
                native(ledger.value_at(
                    LedgerField::indexed(
                        ledger.config,
                        comptime!(span.start / span.words) + key,
                        comptime!(span.column),
                    ),
                    actor,
                )),
                control,
            );
        }
    }
    total
}

#[system(over = Metric, per = Part, lanes = Workgroup)]
pub(super) fn measure_parts(
    mut metric: MetricRow,
    part: At<Part>,
    books: Books,
    mut control: Control,
    group: Group,
) {
    let EconomyView { ledger, profiles } = EconomyView::of(&books);
    let measure = Measure::of(&metric);
    let actors_measured = measure.part(&books.config, part.index());
    let mut lane = Folded::none(measure.operation);
    for actor in group.split(actors_measured.first, actors_measured.end) {
        let kind = profiles.at(Ref::new(actor)).kind().bits();
        if measure.includes(&ledger, actor, kind) {
            lane.add(measure.value(&ledger, profiles, &mut control.words, actor, kind));
        }
        if measure.needs_stock() && kind > 0 && resells(&ledger, actor) {
            measure.add_resale(&ledger, actor, kind, &mut lane);
        }
    }
    let measured = group.folded(&lane).record(&mut control.words);
    if group.leader() {
        metric.set_parts(part, measured);
    }
}

#[system(over = Metric)]
pub(super) fn total_metrics(mut metric: MetricRow, mut control: Control) {
    let operation = metric.operation();
    let mut parts = Folded::none(operation);
    for part in 0..PARTS {
        parts.add(native(metric.parts(At::<Part>::new(part))));
    }
    let total = parts.checked().record(&mut control.words);
    let unmeasured = operation.is(Reduction::Minimum) && native(total) == u64::MAX;
    metric.set_total(select(unmeasured, zero(), total));
}

#[derive(CubeType, Clone, Copy)]
struct Stretch {
    first: u32,
    end: u32,
}

#[derive(CubeType, Clone, Copy)]
struct Measure {
    field: u32,
    kind: u32,
    operation: Code<Reduction>,
    source: Code<Source>,
}

#[cube]
fn resells(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseModel>(firm)
        .is_not(EnterpriseModel::Producer)
        && ledger.code::<EnterpriseState>(firm).is_trading()
}

#[cube]
impl Measure {
    fn of(metric: &MetricRow) -> Measure {
        Measure {
            field: metric.field(),
            kind: metric.kind(),
            operation: metric.operation(),
            source: metric.source(),
        }
    }

    fn part(&self, config: &EconomyConfig, part: u32) -> Stretch {
        let everyone = self.kind == NO_ACTOR || self.kind == comptime!(ActorKind::HOUSEHOLD_WORD);
        let first = select(everyone, 0u32, config.first_firm);
        let length = ceildiv(config.actors - first, PARTS);
        let start = min(first + part * length, config.actors);
        Stretch {
            first: start,
            end: min(start + length, config.actors),
        }
    }

    fn includes(&self, ledger: &Ledger<'_>, actor: u32, kind: u32) -> bool {
        let mut included = self.includes_kind(kind);
        if self.needs_quote() && included {
            included = ledger.code::<EnterpriseState>(actor).is_trading();
        }
        if self.needs_stock() && included {
            included = pricing::stocked(ledger, actor, kind);
        }
        included
    }

    fn includes_kind(&self, kind: u32) -> bool {
        self.kind == NO_ACTOR
            || self.kind == kind
            || (self.kind == comptime!(MetricScope::FIRMS_WORD) && kind > 0)
    }

    fn needs_stock(&self) -> bool {
        match self.source.bits() {
            Source::PRICE_FIELD | Source::PRICE_SQUARE | Source::PRICED_FIRM => true,
            _ => false,
        }
    }

    fn needs_quote(&self) -> bool {
        self.needs_stock()
            || self.source.is(Source::QuoteField)
            || self.source.is(Source::QuoteSquare)
            || self.source.is(Source::QuotedFirm)
    }

    fn add_resale(&self, ledger: &Ledger<'_>, firm: u32, kind: u32, lane: &mut Folded) {
        let everything = self.kind == comptime!(MetricScope::FIRMS_WORD);
        let first = select(everything, 1, self.kind);
        let last = select(everything, comptime!(Good::COUNT as u32), self.kind);
        for good in first..last + 1 {
            let stock = ledger.good_value(GoodAccount::Inventory, good, firm);
            if good != kind && !equal(stock, zero()) {
                let quote = ledger.number_at(
                    LedgerField::retail(ledger.config, good, comptime!(RetailAccount::Quote)),
                    firm,
                );
                if quote > 0 {
                    let price = u64::cast_from(quote);
                    lane.add(match self.source.bits() {
                        Source::PRICED_FIRM => 1u64,
                        Source::PRICE_SQUARE => price * price,
                        _ => price,
                    });
                }
            }
        }
    }

    fn value(
        &self,
        ledger: &Ledger<'_>,
        profiles: &Profiles<Reading>,
        control: &mut [u32],
        actor: u32,
        actor_kind: u32,
    ) -> u64 {
        let config = ledger.config;
        let mut amount = native(ledger.value_at(LedgerField::any(config, self.field), actor));
        match self.source.bits() {
            Source::CASH => amount = held_total(ledger, control, actor),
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
                if comptime!(config.household_members == HouseholdMembers::Multiple) {
                    let living = ledger.number(Field::LivingMembers, actor);
                    let workers = min(
                        living,
                        ledger.number(Field::EligibleWorkers, actor)
                            + ledger.number(Field::MedicalOfficers, actor),
                    );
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
                        && profiles
                            .at(Ref::new(min(max(employer, 1), config.actors) - 1))
                            .kind()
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
            Source::STRIKERS => {
                amount *= u64::cast_from(ledger.code::<Dispute>(actor).is(Dispute::Strike));
            }
            Source::STRIKEBREAKERS => {
                let employer = ledger.number(Field::Employer, actor);
                amount *= u64::cast_from(
                    employer > 0
                        && employer != ledger.number(Field::Job, actor)
                        && ledger
                            .code::<Dispute>(assigned_row(employer))
                            .is(Dispute::Strike),
                );
            }
            Source::BLACKLISTED => {
                amount = max(amount, 1)
                    * u64::cast_from(
                        ledger
                            .code::<UnionStanding>(actor)
                            .is(UnionStanding::Blacklisted),
                    );
            }
            Source::DISPUTE => {
                amount = u64::cast_from(ledger.code::<Dispute>(actor).bits() == self.field);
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
