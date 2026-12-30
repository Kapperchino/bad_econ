use super::*;
use bad_econ_compute::{
    parallel::{reduction::Folded, workgroup::Reduction},
    system::Group,
};
use bad_econ_core::table::Reading;
use bad_econ_core::{
    policy::{PolicyPlan, Quantity},
    table,
    table::{At, Extents, Key, KeyCount, Strand, Table, TableName},
    world::TableStore,
};
use bad_econ_domain::{
    ColumnIndex, Economy, HousingState, codes::word_codes, enterprise::EnterpriseModel,
    labor::UnionStanding,
};
use bad_econ_world::{
    crews::{Berth, Roster, SEATS},
    stock::each_good,
    tables::{ActorView, Actors, Cash, Crew, FirmView, Firms, LedgerCell},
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
    Nobody,
    Households,
    Output(u32),
    Firms,
}

impl MetricScope {
    const FIRMS_WORD: u32 = Good::COUNT as u32 + 1;
    const NOBODY_WORD: u32 = Self::FIRMS_WORD + 1;

    fn word(self) -> u32 {
        match self {
            Self::Nobody => Self::NOBODY_WORD,
            Self::Households => ActorKind::HOUSEHOLD_WORD,
            Self::Output(good) => good,
            Self::Firms => Self::FIRMS_WORD,
        }
    }
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Source {
        Field = 0 => FIELD,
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
        Strikebreakers = 19 => STRIKEBREAKERS,
        Blacklisted = 20 => BLACKLISTED,
        Dispute = 21 => DISPUTE,
        Column = 22 => COLUMN,
    }
}

const MAX_PARTS: u32 = 256;

pub struct Part<const COUNT: u32 = MAX_PARTS>;

impl<const COUNT: u32> Key for Part<COUNT> {
    const COUNT: KeyCount = KeyCount::Fixed(COUNT);
}

#[table]
pub struct Metric {
    refresh: u32,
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
        let everywhere = |column| sum(Source::Column, column, MetricScope::Nobody);
        let count = |source, subject, scope| Self {
            subject,
            ..sum(source, Field::Cash, scope)
        };
        let account = |source, account: GoodAccount, good: u32, scope| Self {
            column: account.column(Good::ALL[good as usize]).into(),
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
            S::CASH => sum(Source::Cash, Field::Cash, MetricScope::Nobody),
            S::PAYROLL_RESERVES => everywhere(Field::PayrollReserve),
            S::INCOME_TAX => everywhere(Field::TaxTreasury),
            S::EMPLOYEE_CHARGES => everywhere(Field::ChargeTreasury),
            S::PUBLIC_FUNDS => everywhere(Field::PublicFunds),
            S::PUBLIC_REVENUE => everywhere(Field::PublicRevenue),
            S::PUBLIC_BENEFITS => everywhere(Field::PoorRelief),
            S::PUBLIC_WAGES => everywhere(Field::PublicWages),
            S::RENT_COLLECTED => everywhere(Field::RentTreasury),
            S::RENT_ARREARS => everywhere(Field::RentArrears),
            S::HOMELESS => count(Source::Homeless, 0, MetricScope::Households),
            S::EMPLOYED => field(Field::Employed, MetricScope::Households),
            S::SHORTAGES => field(Field::Shortage, MetricScope::Households),
            S::INVENTORIES..S::TRANSIT => account(
                Source::Inventory,
                GoodAccount::Inventory,
                metric - S::INVENTORIES,
                MetricScope::Output(metric - S::INVENTORIES + 1),
            ),
            S::TRANSIT..S::PRODUCED => account(
                Source::Column,
                GoodAccount::Transit,
                metric - S::TRANSIT,
                MetricScope::Nobody,
            ),
            S::PRODUCED..S::USED => account(
                Source::Produced,
                GoodAccount::HouseholdOutput,
                metric - S::PRODUCED,
                MetricScope::Output(metric - S::PRODUCED + 1),
            ),
            S::USED..S::CONSUMED => account(
                Source::Column,
                GoodAccount::Used,
                metric - S::USED,
                MetricScope::Nobody,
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
                Source::Column,
                GoodAccount::Consumption,
                metric - S::CONSUMPTION,
                MetricScope::Nobody,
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
            S::CARTAGE_MINUTES => everywhere(Field::CartageMinutes),
            S::CARTAGE_RECEIPTS => everywhere(Field::CartageIncome),
            S::AWAITING_PICKUP => everywhere(Field::RoadFreight),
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
            S::STRIKERS => sum(Source::Field, Field::StruckMembers, MetricScope::Firms),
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
            metrics.set_refresh(row, 1);
            metrics.set_ordinal(row, LedgerCell::of(definition.column).ordinal());
            metrics.set_subject(row, definition.subject);
            metrics.set_kind(row, definition.scope.word());
            metrics.set_operation(row, definition.operation.into());
            metrics.set_source(row, definition.source.into());
        },
    )
}

fn conserved_ordinals<Q: Quantity>() -> Arc<[u32]> {
    let schema = Actor::schema();
    let layout = schema.logical(&Extents::assumed());
    PolicyPlan::of([&schema]).conserved[Q::NAME]
        .held
        .iter()
        .flat_map(|&column| (0..layout.span(column).keys()).map(move |key| (column, key)))
        .map(|(column, key)| schema.index(column, key))
        .collect()
}

#[cube]
fn add_column(group: &Group, part: &Section, column: &Strand, lane: &mut Folded) {
    let cells = part.within(0u32, column.count());
    for cell in group.split(cells.first, cells.end) {
        lane.add(native(column.cell(cell)));
    }
}

#[cube]
fn add_households(
    group: &Group,
    part: &Section,
    column: &Strand,
    households: u32,
    lane: &mut Folded,
) {
    let rows = part.within(0u32, households);
    for row in group.split(rows.first, rows.end) {
        lane.add(native(column.of(row)));
    }
}

#[cube]
fn add_cash(group: &Group, part: &Section, actors: &Actors, lane: &mut Folded) {
    let ordinals = comptime!(conserved_ordinals::<Cash>());
    #[unroll]
    for at in 0..comptime!(ordinals.len()) {
        add_column(group, part, &actors.strand(comptime!(ordinals[at])), lane);
    }
}

pub(super) fn measure(audited: super::ledgers::Audited<'_>, measurement: Measurement) {
    let world = audited.into_world();
    use SummaryLayout as S;
    let column = |row| LedgerCell::of(MetricDefinition::of(row).column).column;
    let reusable = (S::PUBLIC_FUNDS..=S::PUBLIC_WAGES)
        .chain(S::TRANSIT..S::PRODUCED)
        .chain(S::USED..S::CONSUMED)
        .chain(S::CONSUMPTION..S::MINIMUM_WAGE);
    let previous = world
        .table(Actor::NAME)
        .derived
        .replace_sums(reusable.clone().map(column).collect());
    let refresh = match measurement {
        Measurement::Report => vec![1u32; S::METRICS],
        Measurement::Balances => {
            let mut needed = vec![0u32; S::METRICS];
            needed[S::CASH as usize] = 1;
            needed[S::INVENTORIES as usize..S::TRANSIT as usize].fill(1);
            needed[S::PRODUCED as usize..S::USED as usize].fill(1);
            for row in reusable {
                needed[row as usize] = u32::from(!previous.contains(&column(row)));
            }
            needed
        }
    };
    let flags = world.table(Metric::NAME).column(metric::refresh::ID);
    world.device.write(&flags, &refresh);
    match world.config().actors {
        0..=65_536 => world
            .play()
            .run(measure_parts::<16>::default())
            .run(total_metrics::<16>::default()),
        _ => world
            .play()
            .run(measure_parts::<MAX_PARTS>::default())
            .run(total_metrics::<MAX_PARTS>::default()),
    };
}

#[system(over = Metric, per = Part<N>, lanes = Workgroup)]
fn measure_parts<const N: u32>(
    mut metric: MetricRow,
    part: At<Part<N>>,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    roster: Roster,
    firms: Firms,
    mut control: Control,
    group: Group,
) {
    let section = Section {
        index: part.index(),
        count: comptime!(N),
    };
    let measure = Measure::of(&metric);
    let column = actors.strand(measure.ordinal);
    let mut lane = Folded::none(measure.operation);
    let refresh = metric.refresh() != 0;
    if refresh {
        match measure.source.bits() {
            Source::COLUMN | Source::INVENTORY | Source::PRODUCED => {
                add_column(&group, &section, &column, &mut lane);
            }
            Source::CASH => add_cash(&group, &section, &actors, &mut lane),
            Source::FIELD => {
                let households = select(measure.counts_households(), config.first_firm, 0u32);
                add_households(&group, &section, &column, households, &mut lane);
            }
            _ => (),
        }
        let measured_rows = measure.rows(&config, &section);
        for row in group.split(measured_rows.first, measured_rows.end) {
            let at = Ref::<Actor>::new(row);
            let measured = Measured {
                actor: actors.at(at),
                retail: firms.of(at),
                kind: profiles.at(Ref::beside(at)).kind().bits(),
            };
            if measure.includes(&measured) {
                lane.add(measure.value(&config, &profiles, &actors, &roster, &measured, &column));
            }
            if measure.needs_stock() && measured.kind > 0 && resells(&measured.actor) {
                measure.add_resale(&measured, &mut lane);
            }
        }
    }
    let measured = group.folded(&lane).record(&mut control.words);
    if group.leader() && refresh {
        metric.set_parts(At::<Part>::new(part.index()), measured);
    }
}

#[system(over = Metric, lanes = Workgroup)]
fn total_metrics<const N: u32>(mut metric: MetricRow, mut control: Control, group: Group) {
    let operation = metric.operation();
    let mut parts = Folded::none(operation);
    for part in group.split(0u32, comptime!(N).runtime()) {
        parts.add(native(metric.parts(At::<Part>::new(part))));
    }
    let total = group.folded(&parts).record(&mut control.words);
    let unmeasured = operation.is(Reduction::Minimum) && native(total) == u64::MAX;
    if group.leader() {
        metric.set_total(select(unmeasured, zero(), total));
    }
}

#[derive(CubeType, Clone, Copy)]
struct Stretch {
    first: u32,
    end: u32,
}

#[derive(CubeType)]
struct Section {
    index: u32,
    #[cube(comptime)]
    count: u32,
}

#[cube]
impl Section {
    fn within(&self, first: u32, end: u32) -> Stretch {
        let length = ceildiv(end - first, comptime!(self.count));
        let start = min(first + self.index * length, end);
        Stretch {
            first: start,
            end: min(start + length, end),
        }
    }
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
fn railway_workers(
    roster: &Roster,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actor: &ActorView,
    employed: u64,
) -> u64 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(actor.id().row()));
            u64::cast_from(crew.railway())
        }
        ComptimeOption::None => {
            let employer = actor.employer().extract(LOW_WORD);
            employed
                * u64::cast_from(
                    employer > 0
                        && employer <= config.actors
                        && profiles
                            .at(Ref::new(min(max(employer, 1), config.actors) - 1))
                            .kind()
                            .produces(Good::Railway),
                )
        }
    }
}

#[cube]
fn strikebreakers(roster: &Roster, actors: &Actors, actor: &ActorView, employed: u64) -> u64 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(actor.id().row()));
            u64::cast_from(crew.crossing())
        }
        ComptimeOption::None => {
            let employer = actor.employer().extract(LOW_WORD);
            employed
                * u64::cast_from(
                    employer > 0
                        && employer != actor.job().extract(LOW_WORD)
                        && Workplace::of(&actors.at(Ref::<Actor>::new(assigned_row(employer))))
                            .struck(),
                )
        }
    }
}

#[cube]
fn blacklisted(roster: &Roster, actor: &ActorView, workers: u64) -> u64 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(actor.id().row()));
            let mut barred = 0u32;
            for seat in 0..comptime!(SEATS) {
                let berth = Berth::at(&crew, seat);
                let standing = Code::<UnionStanding>::load(berth.standing);
                barred += select(standing.is(UnionStanding::Blacklisted), berth.workers, 0u32);
            }
            u64::cast_from(barred)
        }
        ComptimeOption::None => {
            max(workers, 1)
                * u64::cast_from(actor.code::<UnionStanding>().is(UnionStanding::Blacklisted))
        }
    }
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

    fn rows(&self, config: &EconomyConfig, part: &Section) -> Stretch {
        let first = match self.kind {
            MetricScope::NOBODY_WORD => config.actors,
            ActorKind::HOUSEHOLD_WORD => {
                select(self.source.is(Source::Field), config.first_firm, 0u32)
            }
            _ => config.first_firm,
        };
        part.within(first, config.actors)
    }

    fn counts_households(&self) -> bool {
        self.kind == comptime!(ActorKind::HOUSEHOLD_WORD)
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
        self.kind == kind || (self.kind == comptime!(MetricScope::FIRMS_WORD) && kind > 0)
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
        roster: &Roster,
        measured: &Measured,
        column: &Strand,
    ) -> u64 {
        let actor = &measured.actor;
        let actor_kind = measured.kind;
        let firms = u64::cast_from(profiles.at(Ref::beside(actor.id())).firms());
        let mut amount = native(column.of(actor.id().row()));
        match self.source.bits() {
            Source::INVENTORY => amount = native(actor.pipeline()),
            Source::PRODUCED => amount = native(actor.produced()),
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
                amount = railway_workers(roster, config, profiles, actor, amount);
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
            Source::STRIKEBREAKERS => {
                amount = strikebreakers(roster, actors, actor, amount);
            }
            Source::BLACKLISTED => amount = blacklisted(roster, actor, amount),
            Source::DISPUTE => {
                amount = u64::cast_from(
                    Workplace::of(actor).disputing(self.subject, u32::cast_from(firms)),
                );
            }
            Source::HOMELESS => {
                let people = households::consumers(config, actor);
                let housed = min(people, actor.housing_available().extract(LOW_WORD));
                let renting = housed > 0 || actor.code::<HousingState>().is(HousingState::Homeless);
                amount = u64::cast_from(people - housed)
                    * u64::cast_from(renting && actor.living_members().extract(LOW_WORD) > 0);
            }
            _ => (),
        }
        amount
    }
}
