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
    ColumnIndex, Economy, HousingState,
    codes::word_codes,
    enterprise::EnterpriseModel,
    labor::{Dispute, UnionStanding},
};
use bad_econ_world::{
    stock::each_good,
    tables::{ActorView, Actors, Cash, FirmView, Firms, LedgerCell},
};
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
    ordinal: u32,
    subject: u32,
    kind: u32,
    operation: Code<Reduction>,
    source: Code<Source>,
    parts: Indexed<Part, Ticks>,
    total: Ticks,
}

struct MetricDefinition {
    column: ColumnIndex,
    subject: u32,
    scope: MetricScope,
    operation: Reduction,
    source: Source,
}

impl MetricDefinition {
    fn of(metric: u32) -> Self {
        use SummaryLayout as S;
        let goods = Good::COUNT as u32;
        let measured = |source, column: Field, scope, operation| Self {
            source,
            column: column.into(),
            subject: 0,
            scope,
            operation,
        };
        let sum = |source, column, scope| measured(source, column, scope, Reduction::Sum);
        let field = |column, scope| sum(Source::Field, column, scope);
        let count = |source, subject, scope| Self {
            subject,
            ..sum(source, Field::Cash, scope)
        };
        let account = |source, account: GoodAccount, good: u32, scope| Self {
            column: account.column(Good::ALL[good as usize]).into(),
            subject: good + 1,
            ..sum(source, Field::Cash, scope)
        };
        let wage = |operation| {
            measured(
                Source::QuoteField,
                Field::Wage,
                MetricScope::Firms,
                operation,
            )
        };
        let price = |operation| {
            measured(
                Source::PriceField,
                Field::Price,
                MetricScope::Firms,
                operation,
            )
        };
        match metric {
            S::CASH => sum(Source::Cash, Field::Cash, MetricScope::Everyone),
            S::PAYROLL_RESERVES => field(Field::PayrollReserve, MetricScope::Everyone),
            S::INCOME_TAX => field(Field::TaxTreasury, MetricScope::Everyone),
            S::EMPLOYEE_CHARGES => field(Field::ChargeTreasury, MetricScope::Everyone),
            S::PUBLIC_FUNDS => field(Field::PublicFunds, MetricScope::Everyone),
            S::PUBLIC_REVENUE => field(Field::PublicRevenue, MetricScope::Everyone),
            S::PUBLIC_BENEFITS => field(Field::PoorRelief, MetricScope::Everyone),
            S::PUBLIC_WAGES => field(Field::PublicWages, MetricScope::Everyone),
            S::RENT_COLLECTED => field(Field::RentTreasury, MetricScope::Everyone),
            S::RENT_ARREARS => field(Field::RentArrears, MetricScope::Everyone),
            S::HOMELESS_HOUSEHOLDS => count(Source::Homeless, 0, MetricScope::Households),
            S::EMPLOYED => field(Field::Employed, MetricScope::Households),
            S::SHORTAGES => field(Field::Shortage, MetricScope::Households),
            S::INVENTORIES..S::TRANSIT => account(
                Source::Inventory,
                GoodAccount::Inventory,
                metric - S::INVENTORIES,
                MetricScope::Everyone,
            ),
            S::TRANSIT..S::PRODUCED => account(
                Source::Field,
                GoodAccount::Transit,
                metric - S::TRANSIT,
                MetricScope::Everyone,
            ),
            S::PRODUCED..S::USED => account(
                Source::Produced,
                GoodAccount::HouseholdOutput,
                metric - S::PRODUCED,
                MetricScope::Everyone,
            ),
            S::USED..S::CONSUMED => account(
                Source::Field,
                GoodAccount::Used,
                metric - S::USED,
                MetricScope::Everyone,
            ),
            S::CONSUMED => field(Field::Consumed, MetricScope::Households),
            S::HOUSEHOLD_PRODUCTION..S::DISTRIBUTORS => account(
                Source::Field,
                GoodAccount::HouseholdOutput,
                metric - S::HOUSEHOLD_PRODUCTION,
                MetricScope::Households,
            ),
            S::DISTRIBUTORS => count(Source::Distributor, 0, MetricScope::Firms),
            S::CLOSURES => count(Source::Closure, 0, MetricScope::Firms),
            S::CONSUMPTION..S::MINIMUM_WAGE => account(
                Source::Field,
                GoodAccount::Consumption,
                metric - S::CONSUMPTION,
                MetricScope::Everyone,
            ),
            S::MINIMUM_WAGE => wage(Reduction::Minimum),
            S::MAXIMUM_WAGE => wage(Reduction::Maximum),
            S::MINIMUM_PRICE => price(Reduction::Minimum),
            S::MAXIMUM_PRICE => price(Reduction::Maximum),
            S::FIRMS_BY_GOOD..S::WORKFORCE => {
                let index = (metric - S::FIRMS_BY_GOOD) % goods;
                let quote = |column, source, operation| {
                    measured(source, column, MetricScope::Output(index + 1), operation)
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
            S::WORKFORCE | S::SUBSISTENCE | S::INACTIVE => count(
                Source::Labor,
                metric - S::WORKFORCE,
                MetricScope::Households,
            ),
            S::RURAL_EMPLOYED => sum(
                Source::RuralEmployed,
                Field::Employed,
                MetricScope::Households,
            ),
            S::TRANSPORT_WORKERS => sum(
                Source::TransportEmployment,
                Field::Employed,
                MetricScope::Households,
            ),
            S::MEDICAL_OFFICERS => field(Field::MedicalOfficers, MetricScope::Households),
            S::CARTAGE_MINUTES => field(Field::CartageMinutes, MetricScope::Everyone),
            S::CARTAGE_RECEIPTS => field(Field::CartageIncome, MetricScope::Everyone),
            S::AWAITING_PICKUP => field(Field::RoadFreight, MetricScope::Everyone),
            S::HOUSEHOLD_CASH => field(Field::Cash, MetricScope::Households),
            S::ACTIVE_BY_GOOD..S::BUSINESS_TYPES => count(
                Source::ActiveFirm,
                0,
                MetricScope::Output(metric - S::ACTIVE_BY_GOOD + 1),
            ),
            S::BUSINESS_TYPES..S::BUSINESS_STATES => count(
                Source::BusinessType,
                metric - S::BUSINESS_TYPES,
                MetricScope::Firms,
            ),
            S::BUSINESS_STATES..S::FIRM_CASH => count(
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
            S::PRICE_COUNTS..S::UNION_MEMBERS => count(
                Source::PricedFirm,
                0,
                MetricScope::Output(metric - S::PRICE_COUNTS + 1),
            ),
            S::UNION_MEMBERS => field(Field::UnionMembers, MetricScope::Firms),
            S::STRIKERS => sum(Source::Strikers, Field::UnionMembers, MetricScope::Firms),
            S::STRIKEBREAKERS => sum(
                Source::Strikebreakers,
                Field::Employed,
                MetricScope::Households,
            ),
            S::BLACKLISTED => sum(
                Source::Blacklisted,
                Field::EligibleWorkers,
                MetricScope::Households,
            ),
            S::STRIKE_FUNDS => field(Field::StrikeFund, MetricScope::Firms),
            S::DISPUTES.. => count(Source::Dispute, metric - S::DISPUTES, MetricScope::Firms),
        }
    }
}

pub(super) fn metric_table(device: &Device) -> TableStore {
    TableStore::filled::<Metric, MetricMirror, _>(
        device,
        (0..SummaryLayout::METRICS).map(|row| MetricDefinition::of(row as u32)),
        |metrics, row, definition| {
            metrics.set_ordinal(row, LedgerCell::of(definition.column).ordinal());
            metrics.set_subject(row, definition.subject);
            metrics.set_kind(row, definition.scope.word());
            metrics.set_operation(row, definition.operation.into());
            metrics.set_source(row, definition.source.into());
        },
    )
}

fn conserved_columns<Q: Quantity>() -> Arc<[ColumnSpan]> {
    let schema = Actor::schema();
    let layout = schema.logical(&Extents::assumed());
    PolicyPlan::of([&schema]).conserved[Q::NAME]
        .held
        .iter()
        .map(|&column| layout.span(column))
        .collect()
}

#[cube]
fn held_total(actor: &ActorView, control: &mut [u32]) -> u64 {
    let columns = comptime!(conserved_columns::<Cash>());
    let mut total = 0u64;
    #[unroll]
    for index in 0..comptime!(columns.len()) {
        let span = comptime!(columns[index]);
        for key in 0..comptime!(span.keys()) {
            total = checked_sum(
                total,
                native(actor.column::<Ticks>(comptime!(span.column), key)),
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
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    group: Group,
) {
    let measure = Measure::of(&metric);
    let actors_measured = measure.part(&config, part.index());
    let mut lane = Folded::none(measure.operation);
    for row in group.split(actors_measured.first, actors_measured.end) {
        let at = Ref::<Actor>::new(row);
        let measured = Measured {
            actor: actors.at(at),
            retail: firms.of(at),
            kind: profiles.at(Ref::beside(at)).kind().bits(),
        };
        if measure.includes(&measured) {
            lane.add(measure.value(&config, &profiles, &actors, &measured, &mut control.words));
        }
        if measure.needs_stock() && measured.kind > 0 && resells(&measured.actor) {
            measure.add_resale(&measured, &mut lane);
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
    ordinal: u32,
    subject: u32,
    kind: u32,
    operation: Code<Reduction>,
    source: Code<Source>,
}

#[derive(CubeType)]
struct Measured {
    actor: ActorView,
    retail: FirmView,
    kind: u32,
}

#[cube]
fn resells(firm: &ActorView) -> bool {
    firm.code::<EnterpriseModel>()
        .is_not(EnterpriseModel::Producer)
        && firm.code::<EnterpriseState>().is_trading()
}

#[cube]
impl Measure {
    fn of(metric: &MetricRow) -> Measure {
        Measure {
            ordinal: metric.ordinal(),
            subject: metric.subject(),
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

    fn includes(&self, measured: &Measured) -> bool {
        let mut included = self.includes_kind(measured.kind);
        if self.needs_quote() && included {
            included = measured.actor.code::<EnterpriseState>().is_trading();
        }
        if self.needs_stock() && included {
            included = pricing::stocked(&measured.actor, measured.kind);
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

    fn add_resale(&self, measured: &Measured, lane: &mut Folded) {
        let everything = self.kind == comptime!(MetricScope::FIRMS_WORD);
        let first = select(everything, 1, self.kind);
        let last = select(everything, comptime!(Good::COUNT as u32), self.kind);
        for good in first..last + 1 {
            let stock = measured.actor.inventory(each_good(good));
            if good != measured.kind && !equal(stock, zero()) {
                let quote = measured
                    .retail
                    .retail_quote(each_good(good))
                    .extract(LOW_WORD);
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
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        measured: &Measured,
        control: &mut [u32],
    ) -> u64 {
        let actor = &measured.actor;
        let actor_kind = measured.kind;
        let firms = u64::cast_from(profiles.at(Ref::beside(actor.id())).firms());
        let mut amount = native(actor.by_index(self.ordinal));
        match self.source.bits() {
            Source::CASH => amount = held_total(actor, control),
            Source::INVENTORY => {
                if actor_kind == self.subject {
                    amount = checked_sum(amount, native(actor.pipeline()), control);
                }
            }
            Source::PRODUCED => {
                if actor_kind == self.subject {
                    amount = checked_sum(amount, native(actor.produced()), control);
                }
            }
            Source::QUOTED_FIRM | Source::PRICED_FIRM => amount = 1,
            Source::DISTRIBUTOR => {
                amount = firms
                    * u64::cast_from(
                        actor
                            .code::<EnterpriseModel>()
                            .is(EnterpriseModel::Distributor)
                            && actor
                                .code::<EnterpriseState>()
                                .is_not(EnterpriseState::Closed),
                    )
            }
            Source::CLOSURE => {
                amount = firms
                    * u64::cast_from(actor.code::<EnterpriseState>().is(EnterpriseState::Closed))
            }
            Source::QUOTE_SQUARE | Source::PRICE_SQUARE => {
                amount &= 0xffff_ffff;
                amount *= amount;
            }
            Source::LABOR => {
                let working = actor.worker().extract(LOW_WORD) != NO_ACTOR
                    && actor.living_members().extract(LOW_WORD) > 0;
                let subsistence = comptime!(config.economy == Economy::Industrial)
                    && actor.land_plots().extract(LOW_WORD) > 0;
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
                amount = u64::cast_from(category == self.subject);
                if comptime!(config.household_members == HouseholdMembers::Multiple) {
                    let living = actor.living_members().extract(LOW_WORD);
                    let workers = min(
                        living,
                        actor.eligible_workers().extract(LOW_WORD)
                            + actor.medical_officers().extract(LOW_WORD),
                    );
                    amount = u64::cast_from(select(
                        self.subject == code_word::<LaborCategory>(LaborCategory::Inactive),
                        living - workers,
                        select(category == self.subject, workers, 0),
                    ));
                }
            }
            Source::TRANSPORT_EMPLOYMENT => {
                let employer = actor.employer().extract(LOW_WORD);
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
                        && actor.land_plots().extract(LOW_WORD) > 0,
                );
            }
            Source::ACTIVE_FIRM => {
                amount = firms
                    * u64::cast_from(
                        actor
                            .code::<EnterpriseState>()
                            .before(EnterpriseState::Closed),
                    );
            }
            Source::BUSINESS_TYPE => {
                let category = select(
                    actor_kind == good_word(Good::Housing),
                    HOUSING_BUSINESS_TYPE,
                    actor.code::<EnterpriseModel>().bits(),
                );
                amount = firms
                    * u64::cast_from(
                        category == self.subject
                            && actor
                                .code::<EnterpriseState>()
                                .before(EnterpriseState::Closed),
                    );
            }
            Source::BUSINESS_STATE => {
                amount = firms
                    * u64::cast_from(actor.enterprise_status().extract(LOW_WORD) == self.subject);
            }
            Source::STRIKERS => {
                amount *= u64::cast_from(actor.code::<Dispute>().is(Dispute::Strike));
            }
            Source::STRIKEBREAKERS => {
                let employer = actor.employer().extract(LOW_WORD);
                amount *= u64::cast_from(
                    employer > 0
                        && employer != actor.job().extract(LOW_WORD)
                        && actors
                            .at(Ref::<Actor>::new(assigned_row(employer)))
                            .code::<Dispute>()
                            .is(Dispute::Strike),
                );
            }
            Source::BLACKLISTED => {
                amount = max(amount, 1)
                    * u64::cast_from(actor.code::<UnionStanding>().is(UnionStanding::Blacklisted));
            }
            Source::DISPUTE => {
                amount = u64::cast_from(actor.code::<Dispute>().bits() == self.subject);
            }
            Source::HOMELESS => {
                amount = u64::cast_from(
                    actor.living_members().extract(LOW_WORD) > 0
                        && actor.code::<HousingState>().is(HousingState::Homeless),
                );
            }
            _ => (),
        }
        amount
    }
}
