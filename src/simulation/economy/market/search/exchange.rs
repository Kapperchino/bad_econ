use super::{
    relationships::{self, Connection, Relationship},
    *,
};
use crate::domain::{
    CommercialAccount,
    commerce::{PORTFOLIO_SLOTS, listings::*},
    enterprise::{CommercialNetworks, EnterpriseState},
};
use crate::runtime::ProfileChannel;
use crate::simulation::Simulation;
use crate::simulation::capabilities::PlaneWidth;
use crate::simulation::economy::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::simulation::gpu::device::MAX_WORKGROUP_SIZE;
use crate::simulation::parallel::bits::{SetBits, pack_pair};
use crate::simulation::storage::codes::code_word;
use crate::simulation::system::{Partitioning, System, Tiling};

mod allocation;
pub(in crate::simulation::economy) mod congestion;
mod directory;
mod geography;
mod layout;
mod lists;
#[cfg(test)]
mod tests;
pub(in crate::simulation) use allocation::BrokerOrders;
pub(in crate::simulation) use directory::{BrokerDirectory, broker_map_words};
pub(super) use layout::PriceTable;
use layout::*;
use lists::*;

pub(in crate::simulation) fn words(
    networks: CommercialNetworks,
    firms: usize,
    households: usize,
) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        _ => PriceTable::exchange_words(firms, households),
    }
}

pub(in crate::simulation) fn applies(
    networks: CommercialNetworks,
    market: crate::domain::Market,
) -> bool {
    !networks.is_disabled()
        && matches!(market, crate::domain::Market::Input(good)
            if !matches!(good, Good::Construction | Good::Housing | Good::Railway))
}

#[cube]
fn counter(config: &EconomyConfig, #[comptime] word: Counter) -> usize {
    PriceTable::new(config).counter(word)
}

#[cube]
fn firm_field(config: &EconomyConfig, firm: u32, field: usize) -> usize {
    PriceTable::new(config).firm_field((firm - config.first_firm) as usize, field)
}

#[cube]
fn queue(config: &EconomyConfig) -> usize {
    PriceTable::new(config).queue()
}

#[cube]
fn request_mask(config: &EconomyConfig) -> usize {
    PriceTable::new(config).request_mask()
}

#[cube]
fn broker_slot(config: &EconomyConfig, tables: &MarketTables, actor: u32) -> u32 {
    tables.commercial().brokers[actor as usize - config.first_firm as usize]
}

#[cube]
fn broker_at(config: &EconomyConfig, tables: &MarketTables, slot: u32) -> u32 {
    tables.commercial().brokers[BrokerTable::new(config).directory() + slot as usize]
}

#[cube]
fn mark_active(config: &EconomyConfig, tables: &mut MarketTables, broker: u32, active: u32) {
    let field = broker_field(config, tables, broker, comptime!(BrokerField::Active));
    tables.commercial_mut().brokers[field] = active;
}

#[cube]
pub(super) fn active_mask(config: &EconomyConfig, tables: &MarketTables, word: u32) -> u32 {
    let table = BrokerTable::new(config);
    let mut mask = 0u32;
    #[unroll]
    for bit in 0..32u32 {
        let slot = min(word * 32 + bit, config.brokers - 1);
        let active =
            tables.commercial().brokers[table.row(slot) + comptime!(BrokerField::Active as usize)];
        mask |= u32::cast_from(word * 32 + bit < config.brokers && active != 0) << bit;
    }
    mask
}

#[cube]
fn broker_row(config: &EconomyConfig, tables: &MarketTables, actor: u32) -> usize {
    BrokerTable::new(config).row(broker_slot(config, tables, actor))
}

#[cube]
fn broker_field(
    config: &EconomyConfig,
    tables: &MarketTables,
    actor: u32,
    #[comptime] field: BrokerField,
) -> usize {
    broker_row(config, tables, actor) + comptime!(field as usize)
}

#[cube]
fn broker_value(
    config: &EconomyConfig,
    tables: &MarketTables,
    actor: u32,
    #[comptime] field: BrokerField,
) -> u32 {
    tables.commercial().brokers[broker_field(config, tables, actor, comptime!(field))]
}

#[derive(CubeType, Clone, Copy)]
struct CustomerZones {
    start: usize,
}

#[cube]
impl CustomerZones {
    fn of(row: usize) -> CustomerZones {
        CustomerZones {
            start: row + comptime!(BrokerRow::CUSTOMERS),
        }
    }

    fn zone(&self, zone: usize) -> usize {
        self.start + zone * comptime!(CustomerZone::WORDS)
    }
}

#[cube]
fn record_listings(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    broker: u32,
    dirty: bool,
    count: u32,
) {
    let local = broker_field(config, tables, broker, comptime!(BrokerField::LocalDirty));
    tables.commercial_mut().brokers[local] = u32::cast_from(dirty);
    let listings = broker_field(config, tables, broker, comptime!(BrokerField::Listings));
    tables.commercial_mut().brokers[listings] = (1u32 << count) - 1;
}

#[cube]
fn read(
    config: &EconomyConfig,
    tables: &MarketTables,
    firm: u32,
    #[comptime] column: Column,
) -> u32 {
    tables.price_table[firm_field(config, firm, comptime!(column as usize))]
}

#[cube]
fn write(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    firm: u32,
    value: u32,
    #[comptime] column: Column,
) {
    tables.price_table[firm_field(config, firm, comptime!(column as usize))] = value;
}

#[cube]
fn read_wide(
    config: &EconomyConfig,
    tables: &MarketTables,
    firm: u32,
    #[comptime] column: WideColumn,
) -> Ticks {
    ticks(
        read(config, tables, firm, comptime!(column.low())),
        read(config, tables, firm, comptime!(column.high())),
    )
}

#[cube]
fn write_wide(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    firm: u32,
    value: Ticks,
    #[comptime] column: WideColumn,
) {
    write(
        config,
        tables,
        firm,
        value.extract(LOW_WORD),
        comptime!(column.low()),
    );
    write(
        config,
        tables,
        firm,
        value.extract(HIGH_WORD),
        comptime!(column.high()),
    );
}

#[cube]
fn active_good(config: &EconomyConfig, tables: &MarketTables, good: u32) -> bool {
    tables.price_table[counter(config, comptime!(Counter::MarketGood))] == good
}

#[cube]
fn operating(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseState>(firm)
        .is(EnterpriseState::Operating)
}

#[cube]
pub(in crate::simulation::economy) fn capacity(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    let mut available = positive(
        ledger.value(Field::RetailOpen, firm),
        ledger.value(Field::Sales, firm),
    );
    if comptime!(matches!(
        ledger.config.commercial_networks,
        CommercialNetworks::Enabled
    )) {
        let units = ledger.value_at(
            relationships::field(ledger.config, comptime!(CommercialAccount::BrokerageUnits)),
            firm,
        );
        available = positive(available, units);
    }
    available
}

#[derive(CubeType)]
struct BrokerLabor {
    capacity: u32,
    prior_orders: u32,
    minutes: u32,
    output: u32,
}

#[cube]
impl BrokerLabor {
    fn load(config: &EconomyConfig, tables: &MarketTables, broker: u32) -> Self {
        BrokerLabor {
            capacity: broker_value(config, tables, broker, comptime!(BrokerField::Capacity)),
            prior_orders: broker_value(config, tables, broker, comptime!(BrokerField::PriorOrders)),
            minutes: max(
                broker_value(config, tables, broker, comptime!(BrokerField::LaborMinutes)),
                1,
            ),
            output: broker_value(config, tables, broker, comptime!(BrokerField::Output)),
        }
    }

    fn administration(&self, prior: u32, orders: u32) -> u64 {
        let minutes = u64::cast_from(self.minutes);
        let output = u64::cast_from(self.output);
        let setup = comptime!(relationships::DESK_MINUTES);
        let previous = u64::cast_from(prior);
        let total = previous + u64::cast_from(orders);
        let opening = select(previous > 0, previous + setup, 0u64);
        let closing = select(total > 0, total + setup, 0u64);
        (closing * output + minutes - 1) / minutes - (opening * output + minutes - 1) / minutes
    }

    fn prefers_service(&self, stock: Ticks, margin: u32, volume: Ticks, income: Ticks) -> bool {
        let overhead = self.administration(self.prior_orders, 1);
        let handling = native(volume) + overhead;
        let displaced = min(min(native(stock), u64::cast_from(self.capacity)), handling);
        lt(times(ticks(displaced as u32, 0), margin).value, income)
    }

    fn serves(
        &self,
        config: &EconomyConfig,
        stock: Ticks,
        margin: u32,
        volume: Ticks,
        income: Ticks,
    ) -> bool {
        comptime!(config.commercial_networks == CommercialNetworks::Information)
            || self.prefers_service(stock, margin, volume, income)
    }

    fn quote(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        broker: u32,
        day: u32,
        opening: u32,
    ) -> u32 {
        let quoted = match comptime!(config.commercial_networks) {
            CommercialNetworks::Information => u32::new(comptime!(i64::from(u32::MAX - 1))),
            _ => self.grant(0, 0, opening),
        };
        let desk_open = comptime!(config.commercial_networks == CommercialNetworks::Information)
            || relationships::open_desk(config, tables, broker, day);
        select(desk_open, quoted, 0)
    }

    fn grant(&self, before: u64, preceding: u32, wanted: u32) -> u32 {
        let budget = u64::cast_from(self.capacity);
        let overhead = self.administration(self.prior_orders, preceding + 1);
        let available = budget - min(budget, overhead);
        min(u64::cast_from(wanted), available - min(available, before)) as u32
    }
}

#[cube]
fn commission(ask: u32, amount: Ticks, rate: u32) -> Ticks {
    let gross = times(amount, ask);
    ratio_fixed(gross.value, rate, comptime!(POLICY_SCALE)).value
}

#[cube]
fn funded_quantity(ask: u32, rate: u32, budget: u32, cash: Ticks, total: Ticks) -> Ticks {
    let scale = comptime!(POLICY_SCALE as u64);
    let funds = native(cash);
    let unit = u64::cast_from(budget) * scale + u64::cast_from(ask) * u64::cast_from(rate);
    if budget > 0
        && rate <= comptime!(POLICY_SCALE)
        && unit <= u64::cast_from(u32::MAX) * scale
        && funds <= (u64::MAX - (scale - 1)) / scale
    {
        let available = funds * scale + (scale - 1);
        let full = unit <= u64::cast_from(u32::MAX)
            && total.extract(HIGH_WORD) == 0
            && u64::cast_from(total.extract(LOW_WORD)) * u64::cast_from(unit as u32) <= available;
        let units = if full {
            native(total)
        } else if unit > available {
            u64::new(0)
        } else if available <= u64::cast_from(u32::MAX) {
            u64::cast_from(available as u32 / unit as u32)
        } else {
            available / unit
        };
        let quantity = min(native(total), units);
        ticks(quantity as u32, (quantity >> 32) as u32)
    } else {
        let maximum_fee = (u64::cast_from(ask) * u64::cast_from(rate)
            + comptime!(POLICY_SCALE as u64 - 1))
            / comptime!(POLICY_SCALE as u64);
        let estimated = min(
            u64::cast_from(u32::MAX),
            u64::cast_from(budget) + maximum_fee,
        ) as u32;
        let bounded = minimum(total, divide(cash, max(estimated, 1)));
        let mut lower = native(bounded);
        let mut upper = native(minimum(total, divide(cash, max(budget, 1))));
        while lower < upper {
            let amount = lower + (upper - lower + 1) / 2;
            let count = ticks(amount as u32, (amount >> 32) as u32);
            let cost = times(count, budget);
            let sum = plus(cost.value, commission(ask, count, rate));
            let funded = cost.faults.is_empty() && sum.faults.is_empty() && !lt(cash, sum.value);
            lower = select(funded, amount, lower);
            upper = select(funded, upper, amount - 1);
        }
        ticks(lower as u32, (lower >> 32) as u32)
    }
}

#[cube]
fn unit_fee(fee: Ticks, amount: Ticks) -> u32 {
    let denominator = max(native(amount), 1u64);
    u32::cast_from(native(fee) / denominator)
}

#[cube]
pub(super) fn reset(input: &mut SearchTiles, members: &Members) {
    let slot = members.item;
    let config = &input.config;
    let tables = &mut input.tables;
    let firm = config.first_firm + slot;
    if slot < config.brokers {
        tables.commercial_mut().brokers
            [BrokerTable::new(config).row(slot) + comptime!(BrokerField::Active as usize)] = 0u32;
    }
    if slot == 0 {
        for field in comptime!([
            Counter::InitialOrders as usize,
            Counter::SellerRetries as usize,
            Counter::RetryRequests as usize,
            Counter::Retries as usize,
            Counter::Discoveries as usize
        ]) {
            tables.price_table[PriceTable::new(config).base() + field] = 0;
        }
        tables.price_table[PriceTable::new(config).requests()] = 0u32;
        clear_list(config, tables, comptime!(BrokerList::Published));
        clear_list(config, tables, comptime!(BrokerList::SellerRetries));
        tables.price_table[counter(config, comptime!(Counter::MarketGood))] =
            input.parameters.traded_good();
    }
    let good = input.parameters.traded_good();
    if slot < config.first_firm && congestion::household_good(good) {
        let economy = EconomyView::new(&input.state, &input.actors, config);
        congestion::refresh_household(tables, &economy, &input.parameters, slot);
    }
    if firm < config.actors {
        let economy = EconomyView::new(&input.state, &input.actors, config);
        congestion::refresh(tables, &economy, &input.parameters, firm);
        tables.price_table[firm_field(config, firm, comptime!(FirmRow::HELD))] = NO_ACTOR;
        write(config, tables, firm, no_actor(), comptime!(Column::Venue));
        write(config, tables, firm, no_actor(), comptime!(Column::Matched));
        write(
            config,
            tables,
            firm,
            no_actor(),
            comptime!(Column::DirectSeller),
        );
        write(
            config,
            tables,
            firm,
            u32::MAX,
            comptime!(Column::DirectScoreLow),
        );
        write(
            config,
            tables,
            firm,
            u32::MAX,
            comptime!(Column::DirectScoreHigh),
        );
        write(
            config,
            tables,
            firm,
            no_actor(),
            comptime!(Column::KnownVenue),
        );
        write(
            config,
            tables,
            firm,
            code_word::<DiscoveryPlan>(DiscoveryPlan::Unset),
            comptime!(Column::DiscoveryPlan),
        );
        write(config, tables, firm, 0, comptime!(Column::Shortfall));
        write(
            config,
            tables,
            firm,
            code_word::<BrokerSettlement>(BrokerSettlement::Pending),
            comptime!(Column::Settlement),
        );
        if input.parameters.matching_round == 0 {
            write(
                config,
                tables,
                firm,
                NO_ACTOR,
                comptime!(Column::FailedSeller),
            );
        }
        if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
            write(
                config,
                tables,
                firm,
                0,
                comptime!(Column::ListingsEvaluated),
            );
            write(
                config,
                tables,
                firm,
                code_word::<SettlementOutcome>(SettlementOutcome::Unsettled),
                comptime!(Column::Settled),
            );
            write(config, tables, firm, 0, comptime!(Column::SellerDecision));
            write(config, tables, firm, 0, comptime!(Column::Administration));
            write(config, tables, firm, 0, comptime!(Column::EarlyRelease));
            write(config, tables, firm, 0, comptime!(Column::FreshRelease));
            write(config, tables, firm, 0, comptime!(Column::HeldRelease));
        }
    }
}

const REFERRAL_DIVISOR: u32 = 4;
const PRESSURE_SCALE: u32 = 1000;
const KNOWN_VENUE_MINUTES: u32 = 15;
const NEW_VENUE_MINUTES: u32 = 60;
const SAVINGS_FLOOR_DIVISOR: u32 = 100;
const SHORTEST_EXPLORATION_DAYS: u32 = 2;
const LONGEST_EXPLORATION_DAYS: u32 = 30;

#[cube]
fn referral_fee(amount: Ticks) -> Ticks {
    divide_fixed(amount, comptime!(REFERRAL_DIVISOR))
}

#[cube]
fn net_of_referral(gross: Ticks) -> Ticks {
    minus(gross, referral_fee(gross))
}

#[derive(CubeType)]
struct ListingClasses {
    distributors: u32,
    factories: u32,
    farms: u32,
}

#[cube]
impl ListingClasses {
    fn none() -> ListingClasses {
        ListingClasses {
            distributors: 0u32,
            factories: 0u32,
            farms: 0u32,
        }
    }

    fn publish(
        &mut self,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        broker: u32,
        good: u32,
        row: usize,
        slot: u32,
    ) {
        let config = economy.ledger.config;
        let mut listing = Listing::at(config, tables, broker, good, slot);
        listing.resolve(tables, economy, good);
        listing.publish_terms(tables, row, slot);
        let seller = listing.seller;
        let output = economy.actors.kind(seller).output();
        self.distributors |= u32::cast_from(pricing::distributor(&economy.ledger, seller)) << slot;
        self.factories |=
            u32::cast_from(output > 0 && !pricing::merchant(&economy.ledger, seller)) << slot;
        if good == good_word(Good::Grain) {
            self.farms |= u32::cast_from(
                farming::FarmSite::new(seller, output).sells_direct(&economy.ledger),
            ) << slot;
        }
    }

    fn across_plane(&self) -> ListingClasses {
        ListingClasses {
            distributors: plane_sum(self.distributors),
            factories: plane_sum(self.factories),
            farms: plane_sum(self.farms),
        }
    }

    fn eligible(&self, all: u32) -> u32 {
        all | (self.distributors << code_word::<ListingClass>(ListingClass::Distributors))
            | ((self.distributors | self.factories)
                << code_word::<ListingClass>(ListingClass::Factories))
            | ((self.distributors | self.farms) << code_word::<ListingClass>(ListingClass::Farms))
    }
}

#[cube]
fn class_listings(eligible: u32, class: u32) -> u32 {
    (eligible >> class) & comptime!((1u32 << LISTINGS) - 1)
}

#[derive(CubeType)]
struct Referral {
    first: u32,
    second: u32,
    third: u32,
}

#[cube]
impl Referral {
    fn direct() -> Self {
        Referral {
            first: no_actor(),
            second: no_actor(),
            third: no_actor(),
        }
    }

    fn includes(&self, broker: u32) -> bool {
        self.first == broker || self.second == broker || self.third == broker
    }

    fn record(&self, config: &EconomyConfig, tables: &mut MarketTables, buyer: u32) {
        write(config, tables, buyer, self.first, comptime!(Column::Parent));
        write(
            config,
            tables,
            buyer,
            self.second,
            comptime!(Column::ParentSecond),
        );
        write(
            config,
            tables,
            buyer,
            self.third,
            comptime!(Column::ParentThird),
        );
    }

    fn of(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Self {
        Referral {
            first: read(config, tables, buyer, comptime!(Column::Parent)),
            second: read(config, tables, buyer, comptime!(Column::ParentSecond)),
            third: read(config, tables, buyer, comptime!(Column::ParentThird)),
        }
    }
}

#[derive(CubeType)]
struct ReferralShares {
    parents: Referral,
    first: Ticks,
    second: Ticks,
    third: Ticks,
    income: Ticks,
}

#[cube]
impl ReferralShares {
    fn of(config: &EconomyConfig, tables: &MarketTables, buyer: u32, gross: Ticks) -> Self {
        let parents = Referral::of(config, tables, buyer);
        let first = parents.first < config.actors;
        let second = first && parents.second < config.actors;
        let third = second && parents.third < config.actors;
        let access = select(first, referral_fee(gross), zero());
        let onward = select(second, referral_fee(access), zero());
        let last = select(third, referral_fee(onward), zero());
        ReferralShares {
            parents,
            first: minus(access, onward),
            second: minus(onward, last),
            third: last,
            income: minus(gross, access),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Propagation {
    First,
    Second,
    Third,
}

impl Propagation {
    const fn upstream(self) -> BrokerField {
        match self {
            Self::First => BrokerField::LocalDirty,
            Self::Second => BrokerField::FirstDirty,
            Self::Third => BrokerField::SecondDirty,
        }
    }

    const fn downstream(self) -> BrokerField {
        match self {
            Self::First => BrokerField::FirstDirty,
            Self::Second | Self::Third => BrokerField::SecondDirty,
        }
    }

    const fn output(self) -> u32 {
        match self {
            Self::First => 3 * DIRECT_LISTINGS as u32,
            Self::Second => LISTINGS as u32,
            Self::Third => DIRECT_LISTINGS as u32,
        }
    }

    const fn sources(self) -> u32 {
        match self {
            Self::First => DIRECT_LISTINGS as u32,
            Self::Second | Self::Third => LISTINGS as u32,
        }
    }

    const fn skipped(self) -> u32 {
        match self {
            Self::First => 0,
            Self::Second => 2 * DIRECT_LISTINGS as u32,
            Self::Third => DIRECT_LISTINGS as u32,
        }
    }
}

#[cube]
fn source_listing(member: u32, #[comptime] pass: Propagation) -> u32 {
    match comptime!(pass) {
        Propagation::First => member,
        _ => {
            member
                + select(
                    member >= comptime!(DIRECT_LISTINGS as u32),
                    comptime!(pass.skipped()),
                    0,
                )
        }
    }
}

#[derive(CubeType)]
struct RouteBook {
    start: usize,
    stride: usize,
}

#[cube]
impl RouteBook {
    fn new(config: &EconomyConfig, tables: &MarketTables, broker: u32, good: u32) -> Self {
        let table = BrokerTable::new(config);
        let start = table.route_book(broker_slot(config, tables, broker), good);
        RouteBook {
            start,
            stride: config.brokers as usize,
        }
    }

    fn at(&self, field: usize) -> usize {
        self.start + self.stride * field
    }

    fn track(&self, tables: &mut MarketTables, field: usize, value: u32) -> bool {
        changed(tables, self.at(field), value)
    }

    fn track_zone(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        from: usize,
        zone: usize,
    ) -> bool {
        let to = comptime!(RouteFields::ZONES) + zone * comptime!(ZoneDependency::WORDS);
        let buyer = tables.commercial().brokers[from + comptime!(CustomerZone::BUYER)];
        let mut zone_changed = false;
        for j in 0..CustomerZone::WORDS {
            let value = tables.commercial().brokers[from + j];
            let modified = self.track(tables, to + j, value);
            zone_changed |= modified;
        }
        if buyer < config.actors {
            let x = self.track(
                tables,
                to + comptime!(ZoneDependency::X),
                economy.actors.x(buyer),
            );
            let y = self.track(
                tables,
                to + comptime!(ZoneDependency::Y),
                economy.actors.y(buyer),
            );
            let model = self.track(
                tables,
                to + comptime!(ZoneDependency::MODEL),
                economy.ledger.number(Field::EnterpriseModel, buyer),
            );
            zone_changed |= x || y || model;
        }
        zone_changed
    }

    fn track_site(
        &self,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        slot: u32,
        seller: u32,
        ask: u32,
        stock: Ticks,
    ) -> bool {
        let site = comptime!(RouteFields::SITES) + comptime!(SiteDependency::WORDS) * slot as usize;
        let mut attributes = Array::<u32>::new(comptime!(SiteDependency::WORDS));
        attributes[comptime!(SiteDependency::X)] = economy.actors.x(seller);
        attributes[comptime!(SiteDependency::Y)] = economy.actors.y(seller);
        attributes[comptime!(SiteDependency::ASK)] = ask;
        attributes[comptime!(SiteDependency::STOCK)] = stock.extract(LOW_WORD);
        attributes[comptime!(SiteDependency::STOCK + 1)] = stock.extract(HIGH_WORD);
        attributes[comptime!(SiteDependency::MODEL)] =
            economy.ledger.number(Field::EnterpriseModel, seller);
        let mut terms_changed = false;
        for i in 0..comptime!(SiteDependency::WORDS) {
            let modified = self.track(tables, site + i, attributes[i]);
            terms_changed |= modified;
        }
        terms_changed
    }

    fn track_vacancy(&self, tables: &mut MarketTables, slot: u32) -> bool {
        self.track(tables, slot as usize * comptime!(Route::WORDS), NO_ACTOR)
    }

    fn track_partner_vacancy(&self, tables: &mut MarketTables, partner: usize) -> bool {
        self.track(
            tables,
            comptime!(RouteFields::PARTNERS) + partner * comptime!(PartnerDependency::WORDS),
            0,
        )
    }

    fn track_upstream(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        partner: usize,
        #[comptime] field: BrokerField,
        dirty: &mut bool,
    ) {
        let member = tables.commercial().brokers[self
            .at(comptime!(RouteFields::PARTNERS) + comptime!(PartnerDependency::WORDS) * partner)];
        if member > config.first_firm
            && member <= config.actors
            && broker_slot(config, tables, member - 1) < config.brokers
        {
            *dirty |= broker_value(config, tables, member - 1, field) != 0;
        }
    }

    fn vacate(&self, tables: &mut MarketTables, slot: u32) {
        tables.commercial_mut().brokers[self.at(slot as usize * comptime!(Route::WORDS))] =
            NO_ACTOR;
    }

    fn publish(&self, tables: &mut MarketTables, published: u32) {
        tables.commercial_mut().brokers[self.at(comptime!(RouteFields::PUBLISHED))] = published;
    }

    fn published(&self, tables: &MarketTables) -> u32 {
        tables.commercial().brokers[self.at(comptime!(RouteFields::PUBLISHED))]
    }

    fn track_partner(
        &self,
        tables: &mut MarketTables,
        partner: usize,
        relation: &Relationship,
        code: u32,
    ) -> bool {
        let record =
            comptime!(RouteFields::PARTNERS) + partner * comptime!(PartnerDependency::WORDS);
        let peer = self.track(
            tables,
            record,
            select(relation.code == code, relation.peer + 1, 0),
        );
        let low = self.track(
            tables,
            record + comptime!(PartnerDependency::VOLUME),
            relation.volume.extract(LOW_WORD),
        );
        let high = self.track(
            tables,
            record + comptime!(PartnerDependency::VOLUME + 1),
            relation.volume.extract(HIGH_WORD),
        );
        peer || low || high
    }
}

#[cube]
fn clear_customers(tables: &mut MarketTables, record: usize) {
    let customers = &mut tables.commercial_mut().brokers;
    customers[record] = 0;
    customers[record + comptime!(CustomerZone::DEMAND + 1)] = 0;
    customers[record + comptime!(CustomerZone::BUYER)] = no_actor();
}

#[cube]
fn changed(tables: &mut MarketTables, at: usize, value: u32) -> bool {
    let differs = tables.commercial().brokers[at] != value;
    if differs {
        tables.commercial_mut().brokers[at] = value;
    }
    differs
}

#[cube]
fn recent_volume(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
    good: u32,
    day: u32,
    volume: Ticks,
) -> Ticks {
    ratio_fixed(
        volume,
        relationships::fulfillment_age(config, tables, buyer, seller, good, day),
        comptime!(crate::domain::commerce::RECOVERY_DAYS),
    )
    .value
}

#[cube]
fn proven_volume(
    config: &EconomyConfig,
    tables: &MarketTables,
    broker: u32,
    seller: u32,
    good: u32,
    day: u32,
    volume: Ticks,
) -> u32 {
    min(
        native(congestion::expected(
            recent_volume(config, tables, broker, seller, good, day, volume),
            congestion::risk(config, tables, broker, seller),
        )),
        u64::cast_from(u32::MAX),
    ) as u32
}

#[derive(CubeType)]
struct Listing {
    seller: u32,
    referral: Referral,
    ask: u32,
    stock: Ticks,
    proven: u32,
}

#[cube]
impl Listing {
    fn at(
        config: &EconomyConfig,
        tables: &MarketTables,
        broker: u32,
        good: u32,
        slot: u32,
    ) -> Self {
        let book = RouteBook::new(config, tables, broker, good);
        let start = slot as usize * comptime!(Route::WORDS);
        Listing {
            seller: tables.commercial().brokers[book.at(start)],
            referral: Referral {
                first: tables.commercial().brokers[book.at(start + comptime!(Route::REFERRAL))],
                second: tables.commercial().brokers
                    [book.at(start + comptime!(Route::REFERRAL + 1))],
                third: tables.commercial().brokers[book.at(start + comptime!(Route::REFERRAL + 2))],
            },
            ask: 0,
            proven: tables.commercial().brokers[book.at(start + comptime!(Route::PROVEN))],
            stock: zero(),
        }
    }

    fn store(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        broker: u32,
        good: u32,
        slot: u32,
    ) {
        let book = RouteBook::new(config, tables, broker, good);
        let start = slot as usize * comptime!(Route::WORDS);
        tables.commercial_mut().brokers[book.at(start)] = self.seller;
        tables.commercial_mut().brokers[book.at(start + comptime!(Route::PROVEN))] = self.proven;
        tables.commercial_mut().brokers[book.at(start + comptime!(Route::REFERRAL))] =
            self.referral.first;
        tables.commercial_mut().brokers[book.at(start + comptime!(Route::REFERRAL + 1))] =
            self.referral.second;
        tables.commercial_mut().brokers[book.at(start + comptime!(Route::REFERRAL + 2))] =
            self.referral.third;
    }

    fn route(seller: u32, referral: Referral, proven: u32) -> Self {
        Listing {
            seller,
            referral,
            ask: 0,
            stock: zero(),
            proven,
        }
    }

    fn direct(seller: u32, ask: u32, stock: Ticks, proven: u32) -> Self {
        Listing {
            seller,
            referral: Referral::direct(),
            ask,
            stock,
            proven,
        }
    }

    fn refresh_direct(
        &self,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        book: &RouteBook,
        broker: u32,
        good: u32,
        slot: u32,
        cold: bool,
        dirty: &mut bool,
    ) {
        let config = economy.ledger.config;
        let old = Listing::at(config, tables, broker, good, slot);
        let terms_changed =
            book.track_site(tables, economy, slot, self.seller, self.ask, self.stock);
        if cold || old.seller != self.seller || old.proven != self.proven || terms_changed {
            self.store(config, tables, broker, good, slot);
            *dirty = true;
        }
    }

    fn adopt_route(&mut self, other: &Listing) {
        self.seller = other.seller;
        self.referral.first = other.referral.first;
        self.referral.second = other.referral.second;
        self.referral.third = other.referral.third;
        self.proven = other.proven;
    }

    fn forwardable(&self, config: &EconomyConfig, broker: u32) -> bool {
        self.seller < config.actors && self.seller != broker && !self.referral.includes(broker)
    }

    fn forward(&mut self, partner: u32, volume: Ticks) {
        self.referral.third = self.referral.second;
        self.referral.second = self.referral.first;
        self.referral.first = partner;
        self.proven = min(
            self.proven,
            min(native(volume), u64::cast_from(u32::MAX)) as u32,
        );
    }

    fn resolve(&mut self, tables: &MarketTables, economy: &EconomyView<'_>, good: u32) {
        let supply = congestion::supply(tables, economy, self.seller, good);
        self.ask = supply.quote;
        self.stock = select(supply.offered, supply.available, zero());
    }

    fn publish_terms(&self, tables: &mut MarketTables, row: usize, slot: u32) {
        let at =
            row + comptime!(BrokerRow::QUOTES) + slot as usize * comptime!(ListingQuote::WORDS);
        let terms = &mut tables.commercial_mut().brokers;
        terms[at + comptime!(ListingQuote::ASK)] = self.ask;
        store_tick_pair(terms, at, comptime!(ListingQuote::STOCK), self.stock);
    }

    fn quoted(tables: &MarketTables, book: &RouteBook, row: usize, slot: u32) -> Self {
        let at =
            row + comptime!(BrokerRow::QUOTES) + slot as usize * comptime!(ListingQuote::WORDS);
        let terms = &tables.commercial().brokers;
        Listing {
            seller: terms[book.at(slot as usize * comptime!(Route::WORDS))],
            ask: terms[at + comptime!(ListingQuote::ASK)],
            stock: load_tick_pair(terms, at, comptime!(ListingQuote::STOCK)),
            referral: Referral::direct(),
            proven: 0,
        }
    }

    fn precedes(&self, cost: u64, other: &Listing, other_cost: u64) -> bool {
        let route = pack_pair(self.referral.first, self.referral.second);
        let alternative = pack_pair(other.referral.first, other.referral.second);
        let earlier = route < alternative
            || (route == alternative && self.referral.third < other.referral.third);
        let preferred = self.seller < other.seller || (self.seller == other.seller && earlier);
        cost < other_cost || (cost == other_cost && preferred)
    }

    fn compete<H: HeldListings>(&self, tables: &mut MarketTables, held: &mut H, cost: u64) {
        let count = held.count();
        let mut worst = 0u32;
        let mut same = u32::new(comptime!(DIRECT_LISTINGS as i64));
        for prior in 0..count {
            let previous = held.listing(tables, prior);
            if previous.seller == self.seller {
                same = prior;
            }
            let weakest = held.listing(tables, worst);
            if weakest.precedes(held.rank(worst), &previous, held.rank(prior)) {
                worst = prior;
            }
        }
        let limit = comptime!(DIRECT_LISTINGS as u32);
        let dest = select(same < limit, same, select(count < limit, count, worst));
        let mut replace = dest == count;
        if dest < count {
            let previous = held.listing(tables, dest);
            replace = self.precedes(cost, &previous, held.rank(dest));
        }
        if replace {
            held.hold(tables, dest, self, cost);
        }
    }

    fn forwarding_cost(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        broker: u32,
        spare: Ticks,
        income: Ticks,
    ) -> u64 {
        let config = economy.ledger.config;
        let zones = CustomerZones::of(broker_row(config, tables, broker));
        let mut costs = Array::<u64>::new(comptime!(CUSTOMER_ZONES));
        let mut weights = Array::<u64>::new(comptime!(CUSTOMER_ZONES));
        let mut demand = 0u64;
        let mut greatest = 0u64;
        for zone in 0..comptime!(CUSTOMER_ZONES) {
            let at = zones.zone(zone);
            let weight = native(load_tick_pair(
                &tables.commercial().brokers,
                at,
                comptime!(CustomerZone::DEMAND),
            ));
            let mut cost = 0u64;
            if weight > 0 {
                let buyer = tables.commercial().brokers[at + comptime!(CustomerZone::BUYER)];
                cost = self.delivery_cost(economy, buyer);
            }
            weights[zone] = weight;
            costs[zone] = cost;
            demand += weight;
            greatest = max(greatest, cost);
        }
        let delivery = if demand > 0 {
            let bits = (64 - demand.leading_zeros()) + (64 - greatest.leading_zeros());
            let shift = u64::cast_from(max(bits, 64) - 64);
            let mut weighted = 0u64;
            for zone in 0..comptime!(CUSTOMER_ZONES) {
                weighted += weights[zone] * (costs[zone] >> shift);
            }
            (weighted / demand) << shift
        } else {
            self.delivery_cost(economy, broker)
        };
        let target = max(native(spare), 1);
        let reliable = min(min(native(self.stock), target), u64::cast_from(self.proven));
        let risk = u64::cast_from(self.ask) * (target - reliable) / target;
        let delivered = u64::cast_from(self.ask) + delivery;
        let earnings = native(income) / target;
        delivered + risk - min(earnings, delivered)
    }

    fn delivery_cost(&self, economy: &EconomyView<'_>, destination: u32) -> u64 {
        let config = economy.ledger.config;
        let freight = cartage::TransportQuote::new(
            economy,
            &railway::DeliveryRequest {
                buyer: destination,
                seller: self.seller,
                trip: economy.actors.distance(destination, self.seller),
                buyer_access: BuyerLocation::new(&economy.actors, config, destination).access,
            },
        );
        u64::cast_from(freight.payment.buyer_rate)
            + u64::cast_from(freight.payment.seller_rate)
            + u64::cast_from(freight.route.days) * u64::cast_from(config.delivery_penalty)
    }

    fn candidate(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        trip: u32,
        total: Ticks,
        rate: u32,
    ) -> Candidate {
        let request = buyer.request(self.seller, trip);
        let mut offer = Candidate::empty();
        if candidates::input_counterparty(
            tables,
            economy,
            parameters,
            buyer.id,
            self.seller,
            self.ask,
            trip,
        ) {
            let shipment = cartage::TransportQuote::new(
                economy,
                &railway::DeliveryRequest {
                    buyer: buyer.id,
                    seller: self.seller,
                    trip,
                    buyer_access: buyer.access,
                },
            );
            let budget = shipment.budget_price(self.ask);
            let amount =
                funded_quantity(self.ask, rate, budget, buyer.demand.purchasing_power, total);
            let fee = if rate <= comptime!(POLICY_SCALE) {
                select(
                    equal(amount, zero()),
                    0,
                    divide_fixed(times32(self.ask, rate), comptime!(POLICY_SCALE))
                        .extract(LOW_WORD),
                )
            } else {
                unit_fee(commission(self.ask, amount, rate), amount)
            };
            let supply = index::Supply {
                quote: self.ask,
                available: amount,
                offered: !equal(amount, zero()),
                producer: true,
            };
            let mut price = candidates::OfferPrice::delivered(self.ask, &shipment, fee);
            price.budget = budget;
            offer.replace(request.with_broker_price(
                tables,
                economy,
                control,
                parameters,
                &supply,
                &price,
                buyer.input_target,
            ));
        }
        offer
    }
}

#[cube]
pub(super) fn record_slots(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    key: u32,
) -> u32 {
    if read(config, tables, buyer, comptime!(Column::TopologyDirty)) == 0 {
        topology(config, tables, buyer, key)
    } else {
        max_word()
    }
}

#[cube]
pub(super) fn invalidate_topology(config: &EconomyConfig, tables: &mut MarketTables, actor: u32) {
    write(config, tables, actor, 1, comptime!(Column::TopologyDirty));
}

#[cube]
fn refresh_topology(config: &EconomyConfig, tables: &mut MarketTables, broker: u32) {
    use crate::domain::commerce::{PORTFOLIO_HEADER, RELATIONSHIP_WORDS};
    let dirty = firm_field(config, broker, comptime!(Column::TopologyDirty as usize));
    if tables.price_table[dirty] != 0 {
        tables.price_table[dirty] = 0;
        let masks = firm_field(config, broker, comptime!(FirmRow::TOPOLOGY));
        let mut topology = Array::<u32>::new(comptime!(MASKS));
        for key in 0..comptime!(MASKS) {
            topology[key] = 0;
        }
        let start = relationships::portfolio(config, broker) + comptime!(PORTFOLIO_HEADER);
        for slot in 0..comptime!(PORTFOLIO_SLOTS) {
            let key = tables.commercial().portfolios[start + slot * comptime!(RELATIONSHIP_WORDS)];
            if key > 0 && key <= comptime!(MASKS as u32) {
                topology[key as usize - 1] |= 1u32 << slot as u32;
            }
        }
        for key in 0..comptime!(MASKS) {
            tables.price_table[masks + key * comptime!(FIRM_LANES)] = topology[key];
        }
    }
}

#[cube]
fn topology(config: &EconomyConfig, tables: &MarketTables, broker: u32, code: u32) -> u32 {
    tables.price_table[firm_field(
        config,
        broker,
        comptime!(FirmRow::TOPOLOGY) + code as usize - 1,
    )]
}

pub(in crate::simulation) fn restore_topology(simulation: &Simulation) {
    let count = (simulation.economy.config.actors - simulation.economy.config.first_firm) as usize;
    if count > 0 {
        InvalidatePortfolios::launch_tiled(
            &simulation.device,
            Tiling::whole(ITEMS, count, simulation.device.workgroup),
            |_| TopologyInputLaunch {
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.commercial_tables(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct TopologyInput {
    config: EconomySettings,
    tables: MarketTables,
}

struct InvalidatePortfolios;

#[cube]
impl Kernel for InvalidatePortfolios {
    type Input = TopologyInput;

    fn execute(mut input: TopologyInput, space: &Partitioning) {
        let config = EconomyConfig::of(input.config);
        let tables = &mut input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                if slot < config.actors - config.first_firm {
                    let actor = config.first_firm + slot;
                    invalidate_topology(&config, tables, actor);
                    if broker_slot(&config, tables, actor) < config.brokers {
                        for good in 1u32..comptime!(Good::COUNT as u32 + 1) {
                            let owner = RouteBook::new(&config, tables, actor, good)
                                .at(comptime!(RouteFields::OWNER));
                            tables.commercial_mut().brokers[owner] = 0;
                        }
                    }
                }
            }
        }
    }
}

#[derive(CubeType)]
struct DeskInputs {
    settled: u32,
    minutes: u32,
    output: u32,
    capacity: u32,
}

#[cube]
impl DeskInputs {
    fn load(tables: &MarketTables, ledger: &Ledger<'_>, broker: u32) -> Self {
        let config = ledger.config;
        DeskInputs {
            settled: tables.commercial().portfolios[relationships::portfolio(config, broker) + 2],
            minutes: ledger.number(Field::BasicLaborMinutes, broker),
            output: ledger.number(Field::BasicOutputTicks, broker),
            capacity: minimum(capacity(ledger, broker), ticks(u32::MAX - 1, 0)).extract(LOW_WORD),
        }
    }

    fn record(&self, tables: &mut MarketTables, row: usize) {
        let brokers = &mut tables.commercial_mut().brokers;
        brokers[row + comptime!(BrokerField::SettledBefore as usize)] = self.settled;
        brokers[row + comptime!(BrokerField::PriorOrders as usize)] = self.settled;
        brokers[row + comptime!(BrokerField::LaborMinutes as usize)] = self.minutes;
        brokers[row + comptime!(BrokerField::Output as usize)] = self.output;
        brokers[row + comptime!(BrokerField::Capacity as usize)] = self.capacity;
    }
}

#[derive(CubeType)]
struct ListingTerms {
    broker: u32,
    good: u32,
    rate: u32,
    spare: Ticks,
    own: index::Supply,
    margin: u32,
    labor: BrokerLabor,
}

#[cube]
impl ListingTerms {
    fn new(
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        broker: u32,
        good: u32,
        spare: Ticks,
        labor: BrokerLabor,
    ) -> Self {
        let config = economy.ledger.config;
        let rate = relationships::commission_rate(config, tables, broker);
        let own = congestion::supply(tables, economy, broker, good);
        let cost = economy.ledger.number_at(
            pricing::cost_field(config, economy.actors.kind(broker).output(), good),
            broker,
        );
        let basis = select(cost > 0, cost, tables.opening_price(good - 1));
        let margin = own.quote - min(own.quote, basis);
        ListingTerms {
            broker,
            good,
            rate,
            spare,
            own,
            margin,
            labor,
        }
    }

    fn words(&self, economy: &EconomyView<'_>, day: u32, quoted: u32) -> Array<u32> {
        let config = economy.ledger.config;
        let freight_epoch = select(config.railway.has_routes(), day + 1, 0);
        let mut values = Array::<u32>::new(comptime!(BROKER_TERMS));
        values[0usize] = quoted;
        values[1usize] = self.margin;
        values[2usize] = self.own.available.extract(LOW_WORD);
        values[3usize] = self.own.available.extract(HIGH_WORD);
        values[4usize] = self.rate;
        values[5usize] = self.labor.administration(self.labor.prior_orders, 1) as u32;
        values[6usize] = economy.actors.x(self.broker);
        values[7usize] = economy.actors.y(self.broker);
        values[8usize] = freight_epoch;
        values[9usize] = config.shipment_speed;
        values
    }

    fn accepts(&self, config: &EconomyConfig, supply: &index::Supply) -> bool {
        let volume = minimum(self.spare, supply.available);
        let revenue = commission(supply.quote, volume, self.rate);
        supply.offered
            && self
                .labor
                .serves(config, self.own.available, self.margin, volume, revenue)
    }

    fn forward<F: ForwardedListings>(
        &self,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        listings: &mut F,
        listing: &mut Listing,
        relation: &Relationship,
    ) {
        let config = economy.ledger.config;
        if listing.forwardable(config, self.broker) {
            listing.resolve(tables, economy, self.good);
            let duplicate = listings.lists_directly(tables, listing.seller);
            let volume = minimum(listing.stock, self.spare);
            let gross = commission(listing.ask, volume, self.rate);
            let income = net_of_referral(gross);
            if !duplicate
                && self
                    .labor
                    .serves(config, self.own.available, self.margin, volume, income)
            {
                listing.forward(relation.peer, relation.volume);
                let rank =
                    listing.forwarding_cost(tables, economy, self.broker, self.spare, income);
                listings.accept(tables, listing, rank);
            }
        }
    }
}

#[cube]
fn forwarding_partner(
    config: &EconomyConfig,
    tables: &MarketTables,
    relation: &Relationship,
    code: u32,
) -> bool {
    relation.code == code
        && relation.peer >= config.first_firm
        && relation.peer < config.actors
        && broker_slot(config, tables, relation.peer) < config.brokers
}

#[cube]
trait ForwardedListings: CubeType {
    fn lists_directly(&self, tables: &MarketTables, seller: u32) -> bool;
    fn accept(&mut self, tables: &mut MarketTables, listing: &mut Listing, rank: u64);
}

#[cube]
trait HeldListings: CubeType {
    fn count(&self) -> u32;
    fn listing(&self, tables: &MarketTables, slot: u32) -> Listing;
    fn rank(&self, slot: u32) -> u64;
    fn hold(&mut self, tables: &mut MarketTables, slot: u32, listing: &Listing, rank: u64);
}

#[derive(CubeType)]
struct BookListings<'a> {
    config: &'a EconomyConfig,
    broker: u32,
    good: u32,
    #[cube(comptime)]
    output: u32,
    ranks: Array<u64>,
    count: u32,
}

#[cube]
impl<'a> BookListings<'a> {
    fn new(config: &'a EconomyConfig, broker: u32, good: u32, #[comptime] output: u32) -> Self {
        BookListings::<'a> {
            config,
            broker,
            good,
            output,
            ranks: Array::<u64>::new(comptime!(DIRECT_LISTINGS)),
            count: 0u32,
        }
    }
}

#[cube]
impl<'a> ForwardedListings for BookListings<'a> {
    fn lists_directly(&self, tables: &MarketTables, seller: u32) -> bool {
        let mut duplicate = false;
        for prior in 0..comptime!(DIRECT_LISTINGS as u32) {
            duplicate |=
                Listing::at(self.config, tables, self.broker, self.good, prior).seller == seller;
        }
        duplicate
    }

    fn accept(&mut self, tables: &mut MarketTables, listing: &mut Listing, rank: u64) {
        listing.compete::<BookListings<'a>>(tables, self, rank);
    }
}

#[cube]
impl<'a> HeldListings for BookListings<'a> {
    fn count(&self) -> u32 {
        self.count
    }

    fn listing(&self, tables: &MarketTables, slot: u32) -> Listing {
        Listing::at(
            self.config,
            tables,
            self.broker,
            self.good,
            self.output + slot,
        )
    }

    fn rank(&self, slot: u32) -> u64 {
        self.ranks[slot as usize]
    }

    fn hold(&mut self, tables: &mut MarketTables, slot: u32, listing: &Listing, rank: u64) {
        listing.store(
            self.config,
            tables,
            self.broker,
            self.good,
            self.output + slot,
        );
        self.ranks[slot as usize] = rank;
        self.count += u32::cast_from(slot == self.count);
    }
}

#[derive(CubeType)]
struct LaneListings {
    sellers: Array<u32>,
    firsts: Array<u32>,
    seconds: Array<u32>,
    thirds: Array<u32>,
    provens: Array<u32>,
    ranks: Array<u64>,
    count: u32,
}

#[cube]
impl LaneListings {
    fn new() -> Self {
        LaneListings {
            sellers: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            firsts: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            seconds: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            thirds: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            provens: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            ranks: Array::<u64>::new(comptime!(DIRECT_LISTINGS)),
            count: 0u32,
        }
    }

    fn route(&self, slot: u32, proven: u32) -> Listing {
        Listing::route(
            self.sellers[slot as usize],
            Referral {
                first: self.firsts[slot as usize],
                second: self.seconds[slot as usize],
                third: self.thirds[slot as usize],
            },
            proven,
        )
    }
}

#[cube]
impl HeldListings for LaneListings {
    fn count(&self) -> u32 {
        self.count
    }

    fn listing(&self, _tables: &MarketTables, slot: u32) -> Listing {
        self.route(slot, 0)
    }

    fn rank(&self, slot: u32) -> u64 {
        self.ranks[slot as usize]
    }

    fn hold(&mut self, _tables: &mut MarketTables, slot: u32, listing: &Listing, rank: u64) {
        self.sellers[slot as usize] = listing.seller;
        self.firsts[slot as usize] = listing.referral.first;
        self.seconds[slot as usize] = listing.referral.second;
        self.thirds[slot as usize] = listing.referral.third;
        self.provens[slot as usize] = listing.proven;
        self.ranks[slot as usize] = rank;
        self.count += u32::cast_from(slot == self.count);
    }
}

#[derive(CubeType)]
struct LaneOffer<'a> {
    direct: &'a Array<u32>,
    accepted: bool,
    rank: u64,
}

#[cube]
impl<'a> LaneOffer<'a> {
    fn new(direct: &'a Array<u32>) -> Self {
        LaneOffer::<'a> {
            direct,
            accepted: false,
            rank: 0u64,
        }
    }
}

#[cube]
impl<'a> ForwardedListings for LaneOffer<'a> {
    fn lists_directly(&self, _tables: &MarketTables, seller: u32) -> bool {
        let mut duplicate = false;
        for prior in 0..comptime!(DIRECT_LISTINGS) {
            duplicate |= self.direct[prior] == seller;
        }
        duplicate
    }

    fn accept(&mut self, _tables: &mut MarketTables, _listing: &mut Listing, rank: u64) {
        self.rank = rank;
        self.accepted = true;
    }
}

#[cube]
pub(super) fn list(input: &mut SearchTiles, members: &Members) {
    let config = &input.config;
    let tables = &mut input.tables;
    let slot = members.item;
    if slot < config.brokers {
        let broker = broker_at(config, tables, slot);
        refresh_topology(config, tables, broker);
        for field in 0..comptime!(BrokerField::COUNT) {
            let at = broker_row(config, tables, broker) + field;
            tables.commercial_mut().brokers[at] = 0;
        }
        if input.parameters.matching_round == 0 {
            for zone in 0..comptime!(CUSTOMER_ZONES * CUSTOMER_SHARDS) {
                let zones = CustomerZones::of(broker_row(config, tables, broker));
                clear_customers(tables, zones.zone(zone));
            }
        }
        let good = input.parameters.traded_good();
        let book = RouteBook::new(config, tables, broker, good);
        let cold = book.track(tables, comptime!(RouteFields::OWNER), broker + 1);
        let mut dirty = cold;
        let mut count = 0u32;
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let ledger = &economy.ledger;
        if pricing::distributor(ledger, broker) && operating(ledger, broker) {
            let row = broker_row(config, tables, broker);
            let desk = DeskInputs::load(tables, ledger, broker);
            desk.record(tables, row);
            let labor = BrokerLabor::load(config, tables, broker);
            let quoted = labor.quote(config, tables, broker, input.parameters.day, desk.capacity);
            tables.commercial_mut().brokers[row + comptime!(BrokerField::QuotedUnits as usize)] =
                quoted;
            let spare = ticks(quoted, 0);
            if !equal(spare, zero()) {
                let terms = ListingTerms::new(tables, &economy, broker, good, spare, labor);
                let words = terms.words(&economy, input.parameters.day, quoted);
                for i in 0..BROKER_TERMS {
                    let modified = book.track(tables, comptime!(RouteFields::TERMS) + i, words[i]);
                    dirty |= modified;
                }
                let mut suppliers = SetBits::new(topology(config, tables, broker, good));
                while suppliers.any() {
                    let relationship = Relationship::at(
                        config,
                        tables,
                        broker,
                        input.parameters.day,
                        suppliers.next(),
                        good,
                    );
                    let seller = relationship.peer;
                    if relationship.code == good
                        && count < comptime!(DIRECT_LISTINGS as u32)
                        && (seller < config.first_firm || operating(ledger, seller))
                    {
                        let supply = congestion::supply(tables, &economy, seller, good);
                        if terms.accepts(config, &supply) {
                            let next = Listing::direct(
                                seller,
                                supply.quote,
                                supply.available,
                                proven_volume(
                                    config,
                                    tables,
                                    broker,
                                    seller,
                                    good,
                                    input.parameters.day,
                                    relationship.volume,
                                ),
                            );
                            next.refresh_direct(
                                tables, &economy, &book, broker, good, count, cold, &mut dirty,
                            );
                            count += 1;
                        }
                    }
                }
            }
        }
        for slot in count..comptime!(DIRECT_LISTINGS as u32) {
            let removed = book.track_vacancy(tables, slot);
            dirty |= removed;
        }
        let enabled = broker_value(config, tables, broker, comptime!(BrokerField::QuotedUnits)) > 0;
        let toggled = book.track(
            tables,
            comptime!(RouteFields::ENABLED),
            u32::cast_from(enabled),
        );
        dirty |= toggled;
        let code = relationships::code(good, comptime!(Connection::Broker));
        let mut partners = topology(config, tables, broker, code);
        let mut member = 0usize;
        while partners != 0 && member < PARTNER_CAP {
            let index = partners.trailing_zeros();
            partners &= partners - 1;
            let relation =
                Relationship::at(config, tables, broker, input.parameters.day, index, good);
            dirty |= book.track_partner(tables, member, &relation, code);
            member += 1;
        }
        dirty |= partners != 0;
        for i in member..PARTNER_CAP {
            let removed = book.track_partner_vacancy(tables, i);
            dirty |= removed;
        }
        record_listings(config, tables, broker, dirty, count);
    }
}

#[cube]
pub(super) fn list_plane(input: &mut SearchTiles, members: &Members) {
    let config = &input.config;
    let tables = &mut input.tables;
    let slot = members.item / comptime!(PORTFOLIO_SLOTS as u32);
    let lane = UNIT_POS_PLANE;
    if slot < config.brokers {
        let broker = broker_at(config, tables, slot);
        if lane == 0 {
            refresh_topology(config, tables, broker);
        }
        let row = broker_row(config, tables, broker);
        if lane < comptime!(BrokerField::COUNT as u32) {
            tables.commercial_mut().brokers[row + lane as usize] = 0u32;
        }
        if input.parameters.matching_round == 0
            && lane < comptime!((CUSTOMER_ZONES * CUSTOMER_SHARDS) as u32)
        {
            clear_customers(tables, CustomerZones::of(row).zone(lane as usize));
        }
        sync_plane_storage();
        let good = input.parameters.traded_good();
        let book = RouteBook::new(config, tables, broker, good);
        let mut first = false;
        if lane == 0 {
            first = book.track(tables, comptime!(RouteFields::OWNER), broker + 1);
        }
        let cold = plane_any(first);
        let mut dirty = cold;
        let mut count = 0u32;
        let mut quoted_units = 0u32;
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let ledger = &economy.ledger;
        if pricing::distributor(ledger, broker) && operating(ledger, broker) {
            let desk = DeskInputs::load(tables, ledger, broker);
            if lane == 0 {
                desk.record(tables, row);
            }
            let labor = BrokerLabor {
                capacity: desk.capacity,
                prior_orders: desk.settled,
                minutes: max(desk.minutes, 1),
                output: desk.output,
            };
            let quoted = labor.quote(config, tables, broker, input.parameters.day, desk.capacity);
            if lane == 0 {
                tables.commercial_mut().brokers
                    [row + comptime!(BrokerField::QuotedUnits as usize)] = quoted;
            }
            quoted_units = quoted;
            let spare = ticks(quoted, 0);
            if !equal(spare, zero()) {
                let terms = ListingTerms::new(tables, &economy, broker, good, spare, labor);
                let words = terms.words(&economy, input.parameters.day, quoted);
                if lane < BROKER_TERM_LANES {
                    let modified = book.track(
                        tables,
                        comptime!(RouteFields::TERMS) + lane as usize,
                        words[lane as usize],
                    );
                    dirty |= modified;
                }
                let mask = topology(config, tables, broker, good);
                let mut eligible = false;
                let mut seller = no_actor();
                let mut ask = 0u32;
                let mut stock = zero();
                let mut volume = zero();
                if (mask >> lane) & 1 != 0 {
                    let relationship =
                        Relationship::at(config, tables, broker, input.parameters.day, lane, good);
                    seller = relationship.peer;
                    volume = relationship.volume;
                    if relationship.code == good
                        && (seller < config.first_firm || operating(ledger, seller))
                    {
                        let supply = congestion::supply(tables, &economy, seller, good);
                        ask = supply.quote;
                        stock = supply.available;
                        eligible = terms.accepts(config, &supply);
                    }
                }
                let rank = plane_exclusive_sum(u32::cast_from(eligible));
                count = min(
                    plane_sum(u32::cast_from(eligible)),
                    comptime!(DIRECT_LISTINGS as u32),
                );
                if eligible && rank < comptime!(DIRECT_LISTINGS as u32) {
                    let next = Listing::direct(
                        seller,
                        ask,
                        stock,
                        proven_volume(
                            config,
                            tables,
                            broker,
                            seller,
                            good,
                            input.parameters.day,
                            volume,
                        ),
                    );
                    next.refresh_direct(
                        tables, &economy, &book, broker, good, rank, cold, &mut dirty,
                    );
                }
            }
        }
        if lane >= count && lane < comptime!(DIRECT_LISTINGS as u32) {
            let removed = book.track_vacancy(tables, lane);
            dirty |= removed;
        }
        if lane == 0 {
            let toggled = book.track(
                tables,
                comptime!(RouteFields::ENABLED),
                u32::cast_from(quoted_units > 0),
            );
            dirty |= toggled;
        }
        let code = relationships::code(good, comptime!(Connection::Broker));
        let partners = topology(config, tables, broker, code);
        let member = (partners & ((1u32 << lane) - 1)).count_ones();
        if (partners >> lane) & 1 != 0 && member < PARTNER_LANES {
            let relation =
                Relationship::at(config, tables, broker, input.parameters.day, lane, good);
            dirty |= book.track_partner(tables, member as usize, &relation, code);
        }
        let members = min(partners.count_ones(), PARTNER_LANES);
        dirty |= partners.count_ones() > PARTNER_LANES;
        if lane >= members && lane < PARTNER_LANES {
            let removed = book.track_partner_vacancy(tables, lane as usize);
            dirty |= removed;
        }
        let rebuilt = plane_any(dirty);
        if lane == 0 {
            record_listings(config, tables, broker, rebuilt, count);
        }
    }
}

pub(in crate::simulation) fn locate_customers(
    simulation: &Simulation,
    parameters: &EconomyParameters,
) {
    use crate::simulation::gpu::tensor::word_slice;
    use geography::{
        FoldCustomers, FoldCustomersInputLaunch, LOCATE_LANES, LocateCustomers, LocateInputLaunch,
        tally_groups, tally_words,
    };
    let device = &simulation.device;
    let config = &simulation.economy.config;
    let keys = config.broker_directory.actors.len() * CUSTOMER_ZONES;
    let journal = &simulation.market.work.journal;
    let groups = tally_groups(journal.meta.num_elements(), keys);
    let words = tally_words(keys, groups);
    let tallies = match journal.meta.num_elements() >= words {
        true => word_slice(journal, 0, words),
        false => device.empty(words),
    };
    LocateCustomers::launch_tiled(
        device,
        Tiling::whole(ITEMS, groups * LOCATE_LANES as usize, LOCATE_LANES),
        |_| LocateInputLaunch {
            actors: simulation.economy.actors.buffer_arg(),
            config: config.launch(),
            tables: config.commercial_tables(),
            searches: simulation.market.searches.requests.buffer_arg(),
            control: simulation.economy.control.buffer_arg(),
            tallies: tallies.buffer_arg(),
            keys: keys as u32,
            groups: groups as u32,
            parameters: parameters.launch(),
        },
    );
    FoldCustomers::launch_tiled(device, Tiling::whole(ITEMS, keys, device.workgroup), |_| {
        FoldCustomersInputLaunch {
            config: config.launch(),
            tables: config.commercial_tables(),
            control: simulation.economy.control.buffer_arg(),
            tallies: tallies.buffer_arg(),
            keys: keys as u32,
            groups: groups as u32,
            parameters: parameters.launch(),
        }
    });
}

#[cube]
fn count_rebuild(config: &EconomyConfig, tables: &mut MarketTables, broker: u32) {
    let at = broker_field(
        config,
        tables,
        broker,
        comptime!(BrokerField::RebuiltPasses),
    );
    tables.commercial_mut().brokers[at] = tables.commercial().brokers[at] + 1;
}

#[cube]
fn publish_listings(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    broker: u32,
    published: u32,
) -> u32 {
    let at = broker_field(config, tables, broker, comptime!(BrokerField::Listings));
    let listings = tables.commercial().brokers[at] | published;
    tables.commercial_mut().brokers[at] = listings;
    listings
}

#[cube]
pub(super) fn share(input: &mut SearchTiles, #[comptime] pass: Propagation, members: &Members) {
    let config = &input.config;
    let tables = &mut input.tables;
    let index = members.item;
    if index < config.brokers {
        let broker = broker_at(config, tables, index);
        let good = input.parameters.traded_good();
        let code = relationships::code(good, comptime!(Connection::Broker));
        let partners = topology(config, tables, broker, code);
        let available = broker_value(config, tables, broker, comptime!(BrokerField::QuotedUnits));
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let book = RouteBook::new(config, tables, broker, good);
        let mut dirty =
            broker_value(config, tables, broker, comptime!(BrokerField::LocalDirty)) != 0;
        if comptime!(pass == Propagation::First)
            && input.parameters.matching_round == 0
            && partners != 0
            && available > 0
        {
            geography::merge(
                config,
                tables,
                &input.searches,
                broker,
                good,
                input.parameters.day,
            );
            for i in 0..comptime!(CUSTOMER_ZONES) {
                let from = CustomerZones::of(broker_row(config, tables, broker)).zone(i);
                let modified = book.track_zone(config, tables, &economy, from, i);
                dirty |= modified;
            }
        }
        if comptime!(pass != Propagation::First) {
            dirty |= broker_value(config, tables, broker, comptime!(BrokerField::FirstDirty)) != 0;
        }
        for i in 0..PARTNER_CAP {
            book.track_upstream(config, tables, i, comptime!(pass.upstream()), &mut dirty);
        }
        if comptime!(pass != Propagation::Third) {
            let downstream = broker_field(config, tables, broker, comptime!(pass.downstream()));
            tables.commercial_mut().brokers[downstream] = u32::cast_from(dirty);
        }
        let output = comptime!(pass.output());
        if dirty {
            if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
                count_rebuild(config, tables, broker);
            }
            for i in 0..comptime!(DIRECT_LISTINGS as u32) {
                book.vacate(tables, output + i);
            }
            if comptime!(pass == Propagation::Third) {
                book.publish(tables, 0);
            }
        }
        if partners != 0 && available > 0 && dirty {
            let labor = BrokerLabor::load(config, tables, broker);
            let terms =
                ListingTerms::new(tables, &economy, broker, good, ticks(available, 0), labor);
            let mut held = BookListings::new(config, broker, good, output);
            let mut peers = SetBits::new(partners);
            while peers.any() {
                let relation = Relationship::at(
                    config,
                    tables,
                    broker,
                    input.parameters.day,
                    peers.next(),
                    good,
                );
                if forwarding_partner(config, tables, &relation, code) {
                    for member in 0..comptime!(pass.sources()) {
                        let mut listing = Listing::at(
                            config,
                            tables,
                            relation.peer,
                            good,
                            source_listing(member, comptime!(pass)),
                        );
                        terms.forward::<BookListings<'_>>(
                            tables,
                            &economy,
                            &mut held,
                            &mut listing,
                            &relation,
                        );
                    }
                }
            }
            if comptime!(pass == Propagation::Third) {
                book.publish(tables, ((1u32 << held.count) - 1) << output);
            }
        }
        if comptime!(pass == Propagation::Third) {
            let published = book.published(tables);
            publish_listings(config, tables, broker, published);
            let row = broker_row(config, tables, broker);
            let all = broker_value(config, tables, broker, comptime!(BrokerField::Listings));
            let mut listings = SetBits::new(all);
            mark_active(config, tables, broker, u32::cast_from(all != 0));
            let mut classes = ListingClasses::none();
            while listings.any() {
                classes.publish(tables, &economy, broker, good, row, listings.next());
            }
            tables.commercial_mut().brokers
                [row + comptime!(BrokerField::EligibleListings as usize)] = classes.eligible(all);
        }
    }
}

#[cube]
pub(super) fn share_plane(
    input: &mut SearchTiles,
    #[comptime] pass: Propagation,
    members: &Members,
) {
    let config = &input.config;
    let tables = &mut input.tables;
    let index = members.item / comptime!(PORTFOLIO_SLOTS as u32);
    let lane = UNIT_POS_PLANE;
    if index < config.brokers {
        let broker = broker_at(config, tables, index);
        let good = input.parameters.traded_good();
        let code = relationships::code(good, comptime!(Connection::Broker));
        let partners = topology(config, tables, broker, code);
        let available = broker_value(config, tables, broker, comptime!(BrokerField::QuotedUnits));
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let book = RouteBook::new(config, tables, broker, good);
        let mut dirty =
            broker_value(config, tables, broker, comptime!(BrokerField::LocalDirty)) != 0;
        if comptime!(pass == Propagation::First)
            && input.parameters.matching_round == 0
            && partners != 0
            && available > 0
        {
            if lane < comptime!(CUSTOMER_ZONES as u32) {
                geography::merge_zone(
                    config,
                    tables,
                    &input.searches,
                    broker,
                    good,
                    input.parameters.day,
                    lane,
                );
                let from =
                    CustomerZones::of(broker_row(config, tables, broker)).zone(lane as usize);
                let modified = book.track_zone(config, tables, &economy, from, lane as usize);
                dirty |= modified;
            }
            sync_plane_storage();
        }
        if comptime!(pass != Propagation::First) {
            dirty |= broker_value(config, tables, broker, comptime!(BrokerField::FirstDirty)) != 0;
        }
        if lane < PARTNER_LANES {
            book.track_upstream(
                config,
                tables,
                lane as usize,
                comptime!(pass.upstream()),
                &mut dirty,
            );
        }
        let dirty = plane_any(dirty);
        if comptime!(pass != Propagation::Third) && lane == 0 {
            let downstream = broker_field(config, tables, broker, comptime!(pass.downstream()));
            tables.commercial_mut().brokers[downstream] = u32::cast_from(dirty);
        }
        let output = comptime!(pass.output());
        if dirty {
            if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled)
                && lane == 0
            {
                count_rebuild(config, tables, broker);
            }
            if lane < comptime!(DIRECT_LISTINGS as u32) {
                book.vacate(tables, output + lane);
            }
            if comptime!(pass == Propagation::Third) && lane == 0 {
                book.publish(tables, 0);
            }
        }
        if partners != 0 && available > 0 && dirty {
            let labor = BrokerLabor::load(config, tables, broker);
            let terms =
                ListingTerms::new(tables, &economy, broker, good, ticks(available, 0), labor);
            let members = comptime!(pass.sources());
            let mut own_sellers = Array::<u32>::new(comptime!(DIRECT_LISTINGS));
            for prior in 0..comptime!(DIRECT_LISTINGS as u32) {
                own_sellers[prior as usize] =
                    Listing::at(config, tables, broker, good, prior).seller;
            }
            let mut held = LaneListings::new();
            let total = partners.count_ones() * members;
            let mut batch = 0u32;
            while batch < total {
                let candidate = batch + lane;
                let mut offer = LaneOffer::new(&own_sellers);
                let mut listing = Listing::route(NO_ACTOR, Referral::direct(), 0);
                if candidate < total {
                    let mut remaining = partners;
                    for _ in 0..candidate / members {
                        remaining &= remaining - 1;
                    }
                    let relation = Relationship::at(
                        config,
                        tables,
                        broker,
                        input.parameters.day,
                        remaining.trailing_zeros(),
                        good,
                    );
                    if forwarding_partner(config, tables, &relation, code) {
                        listing.adopt_route(&Listing::at(
                            config,
                            tables,
                            relation.peer,
                            good,
                            source_listing(candidate % members, comptime!(pass)),
                        ));
                        terms.forward::<LaneOffer<'_>>(
                            tables,
                            &economy,
                            &mut offer,
                            &mut listing,
                            &relation,
                        );
                    }
                }
                let flags = u32::cast_from(offer.accepted);
                for source in 0..comptime!(PORTFOLIO_SLOTS as u32) {
                    if plane_shuffle(flags, source) != 0 {
                        let candidate = Listing::route(
                            plane_shuffle(listing.seller, source),
                            Referral {
                                first: plane_shuffle(listing.referral.first, source),
                                second: plane_shuffle(listing.referral.second, source),
                                third: plane_shuffle(listing.referral.third, source),
                            },
                            plane_shuffle(listing.proven, source),
                        );
                        let cost =
                            (u64::cast_from(plane_shuffle((offer.rank >> 32) as u32, source))
                                << 32)
                                | u64::cast_from(plane_shuffle(offer.rank as u32, source));
                        candidate.compete::<LaneListings>(tables, &mut held, cost);
                    }
                }
                batch += comptime!(PORTFOLIO_SLOTS as u32);
            }
            if lane < held.count {
                held.route(lane, held.provens[lane as usize]).store(
                    config,
                    tables,
                    broker,
                    good,
                    output + lane,
                );
            }
            if comptime!(pass == Propagation::Third) && lane == 0 {
                book.publish(tables, ((1u32 << held.count) - 1) << output);
            }
        }
        if comptime!(pass == Propagation::Third) {
            let mut all = 0u32;
            if lane == 0 {
                let published = book.published(tables);
                all = publish_listings(config, tables, broker, published);
                mark_active(config, tables, broker, u32::cast_from(all != 0));
            }
            let all = plane_broadcast(all, 0u32);
            sync_plane_storage();
            let row = broker_row(config, tables, broker);
            let mut classes = ListingClasses::none();
            if (all >> lane) & 1 != 0 {
                classes.publish(tables, &economy, broker, good, row, lane);
            }
            let totals = classes.across_plane();
            if lane == 0 {
                tables.commercial_mut().brokers
                    [row + comptime!(BrokerField::EligibleListings as usize)] =
                    totals.eligible(all);
            }
        }
    }
}

#[cube]
fn listing_class(
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    buyer: u32,
    #[comptime] metrics: configuration::Feature,
) -> u32 {
    let config = economy.ledger.config;
    let mut class = code_word::<ListingClass>(ListingClass::All);
    if comptime!(config.separate_stores == Feature::Enabled && metrics == Feature::Disabled)
        && !economy.actors.kind(buyer).is_household()
    {
        if pricing::shop(&economy.ledger, buyer) {
            let large = economy.actors.capacity(buyer)
                >= comptime!(crate::domain::enterprise::EnterpriseModel::FACTORY_PURCHASE_CAPACITY);
            class = select(
                large,
                code_word::<ListingClass>(ListingClass::Factories),
                code_word::<ListingClass>(ListingClass::Distributors),
            );
        } else if !pricing::distributor(&economy.ledger, buyer) {
            let grain = parameters.traded_good() == good_word(Good::Grain);
            let mill = economy.actors.kind(buyer).produces(Good::Flour);
            class = select(
                grain,
                select(
                    mill,
                    code_word::<ListingClass>(ListingClass::Farms),
                    code_word::<ListingClass>(ListingClass::Distributors),
                ),
                code_word::<ListingClass>(ListingClass::Factories),
            );
        } else if comptime!(parameters.market == MarketFlag::Input(InputMarket::Grain)) {
            let sender = market::farm_offers::sender(config, buyer, parameters.settlement_rotation);
            class = select(
                sender == NO_ACTOR,
                code_word::<ListingClass>(ListingClass::Distributors),
                class,
            );
        }
    }
    class
}

#[derive(CubeType)]
struct RequestChoice {
    venue: u32,
    seller: u32,
    slot: u32,
    ask: u32,
    amount: Ticks,
    score: Ticks,
    evaluated: u32,
}

#[cube]
impl RequestChoice {
    fn empty() -> Self {
        RequestChoice {
            venue: no_actor(),
            seller: NO_ACTOR,
            slot: 0,
            ask: 0,
            amount: zero(),
            score: ticks(u32::MAX, u32::MAX),
            evaluated: 0,
        }
    }

    fn visit(
        &mut self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        broker: u32,
        #[comptime] metrics: configuration::Feature,
    ) {
        let config = economy.ledger.config;
        if broker != buyer.id && broker_slot(config, tables, broker) < config.brokers {
            let class = listing_class(economy, parameters, buyer.id, comptime!(metrics));
            let eligible = broker_value(
                config,
                tables,
                broker,
                comptime!(BrokerField::EligibleListings),
            );
            self.visit_listings(
                tables,
                economy,
                control,
                parameters,
                buyer,
                broker,
                class_listings(eligible, class),
                comptime!(metrics),
            );
        }
    }

    fn visit_listings(
        &mut self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        broker: u32,
        mask: u32,
        #[comptime] metrics: configuration::Feature,
    ) {
        let config = economy.ledger.config;
        if mask != 0 {
            let row = broker_row(config, tables, broker);
            let rate = relationships::commission_rate(config, tables, broker);
            let capacity =
                tables.commercial().brokers[row + comptime!(BrokerField::QuotedUnits as usize)];
            let wanted = minimum(buyer.demand.wanted, ticks(capacity, 0));
            let mut listings = SetBits::new(mask);
            let book = RouteBook::new(config, tables, broker, parameters.traded_good());
            while listings.any() {
                let slot = listings.next();
                let listing = Listing::quoted(tables, &book, row, slot);
                let trip = economy.actors.distance(buyer.id, listing.seller);
                let maximum = minimum(wanted, listing.stock);
                let shortage = positive(buyer.input_target, maximum);
                let floor = ticks(listing.ask, shortage.extract(LOW_WORD));
                let competitive =
                    buyer.input_target.extract(HIGH_WORD) > 0 || !lt(self.score, floor);
                if listing.seller != buyer.id && trip <= config.search_radius && competitive {
                    if comptime!(metrics == configuration::Feature::Enabled) {
                        self.evaluated += 1;
                    }
                    let offer = listing.candidate(
                        tables, economy, control, parameters, buyer, trip, maximum, rate,
                    );
                    let tied = equal(offer.score, self.score);
                    if offer.eligible
                        && (lt(offer.score, self.score)
                            || (tied
                                && (broker < self.venue
                                    || (broker == self.venue && listing.seller < self.seller))))
                    {
                        self.venue = broker;
                        self.seller = listing.seller;
                        self.slot = slot;
                        self.ask = listing.ask;
                        self.amount = offer.quantity;
                        self.score = offer.score;
                    }
                }
            }
        }
    }
}

#[cube]
fn remember(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    good: u32,
    buyer: &MatchingBuyer,
    choice: &RequestChoice,
) {
    let id = buyer.id;
    write(config, tables, id, choice.venue, comptime!(Column::Venue));
    write(config, tables, id, choice.seller, comptime!(Column::Seller));
    let listing = Listing::at(config, tables, choice.venue, good, choice.slot);
    listing.referral.record(config, tables, id);
    let risk = congestion::risk(config, tables, id, choice.seller);
    write(config, tables, id, risk, comptime!(Column::Risk));
    write(config, tables, id, choice.ask, comptime!(Column::Ask));
    write(
        config,
        tables,
        id,
        listing.proven,
        comptime!(Column::Proven),
    );
    write(
        config,
        tables,
        id,
        choice.amount.extract(LOW_WORD),
        comptime!(Column::RequestQuantity),
    );
    write_wide(
        config,
        tables,
        id,
        choice.amount,
        comptime!(WideColumn::Quantity),
    );
    write(
        config,
        tables,
        id,
        choice.score.extract(LOW_WORD),
        comptime!(Column::UnitScore),
    );
    write_wide(
        config,
        tables,
        id,
        buyer.input_target,
        comptime!(WideColumn::PriceTarget),
    );
}

#[cube]
fn quoted_score(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Ticks {
    let mut score = ticks(u32::MAX, u32::MAX);
    let amount = read(config, tables, buyer, comptime!(Column::QuantityLow));
    if read(config, tables, buyer, comptime!(Column::Venue)) < config.actors && amount > 0 {
        let target = read_wide(config, tables, buyer, comptime!(WideColumn::PriceTarget));
        score = ticks(
            read(config, tables, buyer, comptime!(Column::UnitScore)),
            positive(
                target,
                congestion::expected(
                    ticks(amount, 0),
                    read(config, tables, buyer, comptime!(Column::Risk)),
                ),
            )
            .extract(LOW_WORD),
        );
    }
    score
}

#[cube]
fn apply(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    broker: u32,
    accepted: u32,
) {
    let amount = ticks(accepted, 0);
    let ask = read(config, tables, buyer, comptime!(Column::Ask));
    let rate = relationships::commission_rate(config, tables, broker);
    write(config, tables, buyer, rate, comptime!(Column::Rate));
    let gross = commission(ask, amount, rate);
    let requested = ticks(
        read(config, tables, buyer, comptime!(Column::RequestQuantity)),
        0,
    );
    let previous = unit_fee(commission(ask, requested, rate), requested);
    let unit = read(config, tables, buyer, comptime!(Column::UnitScore));
    write(
        config,
        tables,
        buyer,
        unit - min(unit, previous) + unit_fee(gross, amount),
        comptime!(Column::UnitScore),
    );
    write_wide(config, tables, buyer, gross, comptime!(WideColumn::Charge));
    write_wide(
        config,
        tables,
        buyer,
        amount,
        comptime!(WideColumn::Quantity),
    );
}

#[cube]
fn buyer(
    economy: &EconomyView<'_>,
    searches: &Words,
    parameters: &EconomyParameters,
    id: u32,
) -> MatchingBuyer {
    let config = economy.ledger.config;
    let demand = BuyerDemand::load(searches, config.actors, id);
    let input_target = candidates::input_target(economy, parameters, id, demand.wanted);
    MatchingBuyer {
        id,
        demand,
        input_target,
        access: BuyerLocation::new(&economy.actors, config, id).access,
        maximum_delivery_cost: zero(),
    }
}

#[cube]
fn request_slots(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    actor: u32,
    good: u32,
    #[comptime] stage: SearchStage,
    #[comptime] metrics: configuration::Feature,
    members: &Members,
) -> u32 {
    let plane = comptime!(stage == SearchStage::RequestBrokerPlane);
    let mut suppliers = 0u32;
    let mut brokers = 0u32;
    if !plane || members.unit == 0 {
        refresh_topology(config, tables, actor);
        suppliers = topology(config, tables, actor, good);
        brokers = topology(
            config,
            tables,
            actor,
            relationships::code(good, comptime!(Connection::Broker)),
        );
    }
    match comptime!(stage) {
        SearchStage::ScanBrokerRelationships => max_word(),
        SearchStage::RequestBrokerPlane => match comptime!(metrics) {
            configuration::Feature::Disabled => {
                plane_broadcast(suppliers | brokers, 0u32) & (1u32 << members.unit)
            }
            configuration::Feature::Enabled => {
                (plane_broadcast(suppliers, 0u32) & (1u32 << members.unit)) | brokers
            }
        },
        _ => suppliers | brokers,
    }
}

#[cube]
fn plane_choice(choice: &RequestChoice) -> RequestChoice {
    let high = choice.score.extract(HIGH_WORD);
    let low = choice.score.extract(LOW_WORD);
    let best_high = plane_min(high);
    let best_low = plane_min(select(high == best_high, low, u32::MAX));
    let tied = high == best_high && low == best_low;
    let venue = plane_min(select(tied, choice.venue, u32::MAX));
    let same_venue = tied && choice.venue == venue;
    let seller = plane_min(select(same_venue, choice.seller, u32::MAX));
    let lane = plane_min(select(
        same_venue && choice.seller == seller,
        UNIT_POS_PLANE,
        u32::MAX,
    ));
    RequestChoice {
        venue: plane_shuffle(choice.venue, lane),
        seller: plane_shuffle(choice.seller, lane),
        slot: plane_shuffle(choice.slot, lane),
        ask: plane_shuffle(choice.ask, lane),
        amount: ticks(
            plane_shuffle(choice.amount.extract(LOW_WORD), lane),
            plane_shuffle(choice.amount.extract(HIGH_WORD), lane),
        ),
        score: ticks(best_low, best_high),
        evaluated: choice.evaluated,
    }
}

#[derive(CubeType)]
struct DirectWinner {
    lane: u32,
    score: Ticks,
}

#[cube]
impl DirectWinner {
    fn select(choice: &RequestChoice, #[comptime] stage: SearchStage, members: &Members) -> Self {
        match comptime!(stage) {
            SearchStage::RequestBrokerPlane => {
                let high = choice.score.extract(HIGH_WORD);
                let low = choice.score.extract(LOW_WORD);
                let best_high = plane_min(high);
                let best_low = plane_min(select(high == best_high, low, u32::MAX));
                let tied = high == best_high && low == best_low;
                let seller = plane_min(select(tied, choice.seller, u32::MAX));
                let lane = plane_min(select(
                    tied && choice.seller == seller,
                    members.unit,
                    u32::MAX,
                ));
                DirectWinner {
                    lane,
                    score: ticks(best_low, best_high),
                }
            }
            _ => DirectWinner {
                lane: members.unit,
                score: choice.score,
            },
        }
    }
}

#[cube]
pub(super) fn request(input: &mut SearchTiles, members: &Members) {
    let plane = comptime!(input.program.stage == SearchStage::RequestBrokerPlane);
    let slot = if plane { members.group } else { members.item };
    let count = input.control[SEARCHES_WORD];
    if slot < count {
        let actor = queued_buyer(
            &input.searches,
            input.config.actors,
            slot,
            JobQueue::Searches,
        );
        if actor >= input.config.first_firm && actor < input.config.actors {
            request_listings(input, actor, members);
        }
        if comptime!(plane) {
            sync_storage();
        }
        if !plane || members.unit == 0 {
            plan_discovery(input, slot, actor);
        }
    }
}

#[cube]
fn request_listings(input: &mut SearchTiles, actor: u32, members: &Members) {
    let request_stage = comptime!(input.program.stage);
    let request_metrics = comptime!(input.program.commercial_metrics);
    let plane = comptime!(request_stage == SearchStage::RequestBrokerPlane);
    let config = &input.config;
    let tables = &mut input.tables;
    let control: &mut [u32] = &mut input.control;
    let request_parameters = &input.parameters;
    let searches = &input.searches;
    let state = &input.state;
    let actor_table = &input.actors;
    let economy = EconomyView::new(state, actor_table, config);
    let good = request_parameters.traded_good();
    let buyer = buyer(&economy, searches, request_parameters, actor);
    let mut best = RequestChoice::empty();
    let mut direct = RequestChoice::empty();
    let mut reliable = false;
    let mut slots = SetBits::new(request_slots(
        config,
        tables,
        actor,
        good,
        comptime!(request_stage),
        comptime!(request_metrics),
        members,
    ));
    while slots.any() {
        let index = slots.next();
        let relation = Relationship::at(config, tables, actor, request_parameters.day, index, good);
        let peer = relation.peer;
        if relation.code == good && (peer < config.first_firm || operating(&economy.ledger, peer)) {
            let supply = congestion::supply(tables, &economy, peer, good);
            let offer = buyer
                .request(peer, economy.actors.distance(actor, peer))
                .with_supply(tables, &economy, control, request_parameters, &supply);
            if offer.eligible
                && (lt(offer.score, direct.score)
                    || (equal(offer.score, direct.score) && peer < direct.seller))
            {
                direct.seller = peer;
                direct.amount = offer.quantity;
                direct.score = offer.score;
                reliable = !lt(
                    congestion::expected(
                        offer.quantity,
                        congestion::risk(config, tables, actor, peer),
                    ),
                    buyer.demand.wanted,
                ) && !lt(
                    recent_volume(
                        config,
                        tables,
                        actor,
                        peer,
                        good,
                        request_parameters.day,
                        relation.volume,
                    ),
                    buyer.demand.wanted,
                );
            }
        }
        if relation.code == relationships::code(good, comptime!(Connection::Broker))
            && peer >= config.first_firm
        {
            best.visit(
                tables,
                &economy,
                control,
                request_parameters,
                &buyer,
                peer,
                comptime!(request_metrics),
            );
        }
    }
    if comptime!(plane && request_metrics == configuration::Feature::Disabled) {
        let chosen = plane_choice(&best);
        best.venue = chosen.venue;
        best.seller = chosen.seller;
        best.slot = chosen.slot;
        best.ask = chosen.ask;
        best.amount = chosen.amount;
        best.score = chosen.score;
    }
    let winner = DirectWinner::select(&direct, comptime!(request_stage), members);
    if members.unit == winner.lane && direct.seller != NO_ACTOR {
        write(
            config,
            tables,
            actor,
            direct.seller,
            comptime!(Column::DirectSeller),
        );
        write_wide(
            config,
            tables,
            actor,
            direct.amount,
            comptime!(WideColumn::DirectQuantity),
        );
        write_wide(
            config,
            tables,
            actor,
            direct.score,
            comptime!(WideColumn::DirectScore),
        );
        write(
            config,
            tables,
            actor,
            u32::cast_from(reliable),
            comptime!(Column::DirectReliable),
        );
    }
    if comptime!(request_metrics == configuration::Feature::Enabled)
        && (!plane || members.unit == 0)
    {
        write(
            config,
            tables,
            actor,
            best.evaluated,
            comptime!(Column::ListingsEvaluated),
        );
    }
    if best.venue < config.actors && lt(best.score, winner.score) {
        remember(
            config,
            tables,
            request_parameters.traded_good(),
            &buyer,
            &best,
        );
        write(
            config,
            tables,
            actor,
            best.venue,
            comptime!(Column::KnownVenue),
        );
    }
}

#[cube]
fn reliable_quote(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    wanted: Ticks,
) -> bool {
    let predicted = congestion::expected(
        read_wide(config, tables, buyer, comptime!(WideColumn::Quantity)),
        read(config, tables, buyer, comptime!(Column::Risk)),
    );
    let proven = ticks(read(config, tables, buyer, comptime!(Column::Proven)), 0);
    !lt(minimum(predicted, proven), wanted)
}

#[cube]
fn discovery_plan(input: &mut SearchTiles, actor: u32) -> u32 {
    let config = &input.config;
    let tables = &mut input.tables;
    let economy = EconomyView::new(&input.state, &input.actors, config);
    let buyer = buyer(&economy, &input.searches, &input.parameters, actor);
    let direct = read_wide(config, tables, actor, comptime!(WideColumn::DirectScore));
    let offer = quoted_score(config, tables, actor);
    let known = lt(offer, direct);
    let chosen = minimum(offer, direct);
    let mut amount = zero();
    let mut reliable = false;
    if known {
        amount = read_wide(config, tables, actor, comptime!(WideColumn::Quantity));
        reliable = reliable_quote(config, tables, actor, buyer.demand.wanted);
    } else if read(config, tables, actor, comptime!(Column::DirectSeller)) < config.actors {
        amount = read_wide(config, tables, actor, comptime!(WideColumn::DirectQuantity));
        reliable = read(config, tables, actor, comptime!(Column::DirectReliable)) == 1;
    }
    let mut plan = code_word::<DiscoveryPlan>(DiscoveryPlan::Fill);
    if reliable && !lt(amount, buyer.demand.wanted) && input.parameters.matching_round == 0 {
        let venue = select(
            known,
            read(config, tables, actor, comptime!(Column::Venue)),
            no_actor(),
        );
        plan = select(
            explore(
                &economy,
                &input.parameters,
                &buyer,
                chosen.extract(LOW_WORD),
                venue,
            ),
            code_word::<DiscoveryPlan>(DiscoveryPlan::Compare),
            code_word::<DiscoveryPlan>(DiscoveryPlan::Skip),
        );
    }
    write(
        config,
        tables,
        actor,
        plan,
        comptime!(Column::DiscoveryPlan),
    );
    select(
        plan != code_word::<DiscoveryPlan>(DiscoveryPlan::Skip),
        actor,
        NO_ACTOR,
    )
}

#[cube]
fn plan_discovery(input: &mut SearchTiles, slot: u32, actor: u32) {
    let mut discovered = no_actor();
    if actor >= input.config.first_firm && actor < input.config.actors {
        discovered = discovery_plan(input, actor);
    }
    let config = &input.config;
    if comptime!(
        config.commercial_networks != CommercialNetworks::Relationships
            || input.program.commercial_metrics == configuration::Feature::Enabled
    ) {
        input.tables.price_table[PriceTable::new(config).discoveries() + slot as usize] =
            discovered;
    }
}

#[cube]
pub(super) fn enqueue(input: &mut SearchTiles, members: &Members) {
    if comptime!(matches!(
        input.config.commercial_networks,
        CommercialNetworks::Enabled | CommercialNetworks::Information
    )) {
        directory::index(input, members);
    }
    let config = &input.config;
    let tables = &mut input.tables;
    if comptime!(
        config.commercial_networks != CommercialNetworks::Relationships
            || input.program.commercial_metrics == configuration::Feature::Enabled
    ) {
        let count = input.control[SEARCHES_WORD];
        let entries = PriceTable::new(config).discoveries();
        let span = members.width * comptime!(QUEUE_RUN);
        let chunk = max(members.group, 1) - 1;
        let start = chunk * span;
        if members.group > 0 && start < max(count, 1) {
            let end = min(start + span, count);
            let listed = discovered_before(tables, entries, start, input.parameters.scan, members);
            let first = start + members.unit * comptime!(QUEUE_RUN);
            let mut own = 0u32;
            #[unroll]
            for offset in 0..QUEUE_RUN {
                let slot = first + offset;
                own += u32::cast_from(
                    slot < end
                        && tables.price_table[entries + min(slot, max(end, 1) - 1) as usize]
                            != NO_ACTOR,
                );
            }
            let prefix = parallel::scan_prefix(own, comptime!(input.parameters.scan), members);
            let mut at = listed + prefix.inclusive - own;
            #[unroll]
            for offset in 0..QUEUE_RUN {
                let slot = first + offset;
                let actor = tables.price_table[entries + min(slot, max(end, 1) - 1) as usize];
                if comptime!(config.commercial_networks != CommercialNetworks::Relationships)
                    && slot < end
                    && actor != NO_ACTOR
                {
                    tables.price_table[queue(config) + at as usize] = actor;
                }
                at += u32::cast_from(slot < end && actor != NO_ACTOR);
            }
            if members.unit == 0 && chunk == max(ceildiv(count, span), 1) - 1 {
                tables.price_table[counter(config, comptime!(Counter::Discoveries))] =
                    listed + prefix.total;
            }
        }
    }
}

#[cube]
fn discovered_before(
    tables: &MarketTables,
    entries: usize,
    start: u32,
    #[comptime] scan: parallel::ScanMode,
    members: &Members,
) -> u32 {
    let mut found = 0u32;
    let mut base = members.unit * comptime!(QUEUE_RUN);
    while base < start {
        #[unroll]
        for offset in 0..QUEUE_RUN {
            let slot = base + offset;
            found += u32::cast_from(
                slot < start
                    && tables.price_table[entries + min(slot, start - 1) as usize] != NO_ACTOR,
            );
        }
        base += members.width * comptime!(QUEUE_RUN);
    }
    parallel::scan_prefix(found, scan, members).total
}

#[cube]
pub(super) fn queued(config: &EconomyConfig, tables: &MarketTables, slot: u32) -> u32 {
    tables.price_table[queue(config) + slot as usize]
}

#[cube]
pub(super) fn retries(config: &EconomyConfig, tables: &MarketTables) -> u32 {
    tables.price_table[counter(config, comptime!(Counter::Retries))]
}

#[cube]
pub(super) fn discoveries(config: &EconomyConfig, tables: &MarketTables) -> u32 {
    tables.price_table[counter(config, comptime!(Counter::Discoveries))]
}

#[cube]
pub(super) fn discover(input: &mut SearchTiles, members: &Members) {
    let slot = members.group;
    let count = match comptime!(input.program.stage) {
        SearchStage::DiscoverRetryBrokers => retries(&input.config, &input.tables),
        _ => discoveries(&input.config, &input.tables),
    };
    let actor = queued(&input.config, &input.tables, min(slot, max(count, 1) - 1));
    if slot < count {
        discover_buyer(input, actor, members);
    }
}

#[cube]
fn discover_buyer(input: &mut SearchTiles, actor: u32, members: &Members) {
    let config = &input.config;
    let tables = &mut input.tables;
    let retry = comptime!(input.program.stage == SearchStage::DiscoverRetryBrokers);
    let economy = EconomyView::new(&input.state, &input.actors, config);
    let buyer = buyer(&economy, &input.searches, &input.parameters, actor);
    let region = observation::histogram_region(&economy.actors, config, actor);
    let incumbent = if retry {
        minimum(
            fallback_score(config, tables, actor),
            held_score(config, tables, actor),
        )
    } else {
        minimum(
            read_wide(config, tables, actor, comptime!(WideColumn::DirectScore)),
            quoted_score(config, tables, actor),
        )
    };
    let mut best = RequestChoice::empty();
    best.score = incumbent;
    let side = comptime!(crate::domain::wholesale::SIDE as u32);
    let x = region % side;
    let y = region / side;
    let known = read(config, tables, actor, comptime!(Column::KnownVenue));
    let held = tables.price_table[firm_field(config, actor, comptime!(FirmRow::HELD))];
    if retry {
        let good = input.parameters.traded_good();
        let code = relationships::code(good, comptime!(Connection::Broker));
        let mut peers = SetBits::new(topology(config, tables, actor, code));
        while peers.any() {
            let index = peers.next();
            let member = Relationship::at(config, tables, actor, input.parameters.day, index, good);
            if member.code == code
                && member.peer >= config.first_firm
                && member.peer != held
                && broker_slot(config, tables, member.peer) % 32 == members.unit
            {
                best.visit(
                    tables,
                    &economy,
                    &mut input.control,
                    &input.parameters,
                    &buyer,
                    member.peer,
                    comptime!(input.program.commercial_metrics),
                );
            }
        }
    }
    if comptime!(input.program.stage == SearchStage::ScanRegionalBrokers) {
        let mut index = members.unit;
        while index < config.brokers {
            let broker = broker_at(config, tables, index);
            let cell = observation::histogram_region(&economy.actors, config, broker);
            let bx = cell % side;
            let by = cell / side;
            if broker != known && max(x, bx) - min(x, bx) <= 1 && max(y, by) - min(y, by) <= 1 {
                best.visit(
                    tables,
                    &economy,
                    &mut input.control,
                    &input.parameters,
                    &buyer,
                    broker,
                    comptime!(input.program.commercial_metrics),
                );
            }
            index += members.width;
        }
    } else {
        let class = listing_class(
            &economy,
            &input.parameters,
            actor,
            comptime!(input.program.commercial_metrics),
        );
        for row_y in max(y, 1) - 1..min(y + 2, side) {
            let first = (row_y * side + max(x, 1) - 1) as usize;
            let past = (row_y * side + min(x + 2, side)) as usize;
            let offsets = BrokerTable::new(config).region_offsets();
            let start = tables.commercial().brokers[offsets + first];
            let end = tables.commercial().brokers[offsets + past];
            let mut entry = start + members.unit;
            while entry < end {
                let broker = tables.commercial().brokers
                    [BrokerTable::new(config).members() + entry as usize];
                let available = !retry
                    || broker_value(config, tables, broker, comptime!(BrokerField::QuotedUnits))
                        > 0;
                let eligible =
                    tables.commercial().brokers[BrokerTable::new(config).masks() + entry as usize];
                let mask = class_listings(eligible, class);
                if available && broker != actor && broker != known && (!retry || broker != held) {
                    best.visit_listings(
                        tables,
                        &economy,
                        &mut input.control,
                        &input.parameters,
                        &buyer,
                        broker,
                        mask,
                        comptime!(input.program.commercial_metrics),
                    );
                }
                entry += members.width;
            }
        }
    }
    if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
        let inspected = parallel::reduce::<u32>(best.evaluated, comptime!(Reduction::Sum), members);
        if members.unit == 0 {
            let evaluated = read(config, tables, actor, comptime!(Column::ListingsEvaluated));
            write(
                config,
                tables,
                actor,
                evaluated + inspected,
                comptime!(Column::ListingsEvaluated),
            );
        }
    }
    let score = native(best.score);
    let winner = if comptime!(input.parameters.scan == parallel::ScanMode::Plane)
        && members.width <= PLANE_DIM
    {
        let shortfall = best.score.extract(HIGH_WORD);
        let lowest_shortfall = plane_min(shortfall);
        let price = best.score.extract(LOW_WORD);
        let lowest_price = plane_min(select(shortfall == lowest_shortfall, price, u32::MAX));
        let tied = shortfall == lowest_shortfall && price == lowest_price;
        let venue = plane_min(select(tied, best.venue, u32::MAX));
        let same_venue = tied && best.venue == venue;
        let seller = plane_min(select(same_venue, best.seller, u32::MAX));
        same_venue && best.seller == seller
    } else {
        let lowest = parallel::reduce::<u64>(score, comptime!(Reduction::Minimum), members);
        let route = pack_pair(best.venue, best.seller);
        let preferred = parallel::reduce::<u64>(
            select(score == lowest, route, u64::MAX),
            comptime!(Reduction::Minimum),
            members,
        );
        score == lowest && route == preferred
    };
    if winner && best.venue < config.actors && lt(best.score, incumbent) {
        remember(
            config,
            tables,
            input.parameters.traded_good(),
            &buyer,
            &best,
        );
    }
    sync_cube();
}

#[derive(CubeType)]
pub(super) struct CommercialMatch {
    pub(super) broker: u32,
    pub(super) score: Ticks,
    pub(super) complete: bool,
    pub(super) compare_market: bool,
}

#[cube]
fn explore(
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    buyer: &MatchingBuyer,
    price: u32,
    venue: u32,
) -> bool {
    let config = economy.ledger.config;
    let benchmark = wholesale::reference_price(economy, buyer.id, parameters.traded_good(), price);
    let savings = max(
        max(price, benchmark) - benchmark,
        max(price / SAVINGS_FLOOR_DIVISOR, 1),
    );
    let wage = economy.ledger.number(Field::Wage, buyer.id);
    let cost = max(
        select(wage > 0, wage, config.starting_wage)
            * select(
                venue < config.actors,
                KNOWN_VENUE_MINUTES,
                NEW_VENUE_MINUTES,
            ),
        1,
    );
    let volume = minimum(buyer.demand.wanted, ticks(u32::MAX / savings, 0)).extract(LOW_WORD);
    let benefit = max(volume * savings, 1);
    let interval = min(
        LONGEST_EXPLORATION_DAYS,
        max(SHORTEST_EXPLORATION_DAYS, ceildiv(cost, benefit) + 1),
    );
    (parameters.day + buyer.id) % interval == 0
}

#[cube]
pub(super) fn consider(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    buyer: &MatchingBuyer,
    selection: &mut ranking::MatchSelection,
) -> CommercialMatch {
    let config = economy.ledger.config;
    let good = parameters.traded_good();
    let mut commercial = CommercialMatch {
        broker: no_actor(),
        score: ticks(u32::MAX, u32::MAX),
        complete: false,
        compare_market: false,
    };
    if buyer.id >= config.first_firm && active_good(config, tables, good) {
        let direct = read(config, tables, buyer.id, comptime!(Column::DirectSeller));
        if direct < config.actors {
            let score = read_wide(config, tables, buyer.id, comptime!(WideColumn::DirectScore));
            if selection.proposal.peer == NO_ACTOR || lt(score, selection.score) {
                selection.proposal.peer = direct;
                selection.proposal.quantity = read_wide(
                    config,
                    tables,
                    buyer.id,
                    comptime!(WideColumn::DirectQuantity),
                );
                selection.proposal.trip = economy.actors.distance(buyer.id, direct);
                selection.score = score;
            }
        }
        let venue = read(config, tables, buyer.id, comptime!(Column::Venue));
        if venue < config.actors {
            let amount = read_wide(config, tables, buyer.id, comptime!(WideColumn::Quantity));
            if !equal(amount, zero()) {
                let unit = read(config, tables, buyer.id, comptime!(Column::UnitScore));
                let score = supply_score(
                    economy,
                    parameters,
                    buyer.id,
                    buyer.demand.wanted,
                    congestion::expected(
                        amount,
                        read(config, tables, buyer.id, comptime!(Column::Risk)),
                    ),
                    ticks(unit, 0),
                );
                if selection.proposal.peer == NO_ACTOR || lt(score, selection.score) {
                    commercial.score = score;
                    commercial.broker = venue;
                }
            }
        }
        let plan = Code::<DiscoveryPlan>::load(read(
            config,
            tables,
            buyer.id,
            comptime!(Column::DiscoveryPlan),
        ));
        let assured = reliable_quote(config, tables, buyer.id, buyer.demand.wanted);
        let complete_broker = commercial.broker < config.actors
            && assured
            && plan.is(DiscoveryPlan::Fill)
            && !explore(
                economy,
                parameters,
                buyer,
                commercial.score.extract(LOW_WORD),
                commercial.broker,
            );
        let expected_fill = if commercial.broker < config.actors {
            assured
        } else {
            !lt(
                congestion::expected(
                    selection.proposal.quantity,
                    congestion::risk(config, tables, buyer.id, selection.proposal.peer),
                ),
                buyer.demand.wanted,
            )
        };
        commercial.complete = (plan.is(DiscoveryPlan::Skip) || complete_broker) && expected_fill;
        commercial.compare_market = (commercial.broker < config.actors && !assured)
            || plan.is(DiscoveryPlan::Compare)
            || plan.is(DiscoveryPlan::Retry);
    }
    commercial
}

#[cube]
pub(super) fn introduction(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    actors: &ActorTable,
    buyer: u32,
    broker: u32,
) -> MarketProposal {
    write(config, tables, buyer, broker, comptime!(Column::Matched));
    let seller = read(config, tables, buyer, comptime!(Column::Seller));
    MarketProposal {
        peer: seller,
        quantity: read_wide(config, tables, buyer, comptime!(WideColumn::Quantity)),
        trip: actors.distance(buyer, seller),
    }
}

#[cube]
pub(super) fn mark(config: &EconomyConfig, tables: &mut MarketTables, buyer: u32, broker: u32) {
    write(config, tables, buyer, broker, comptime!(Column::Matched));
}

#[cube]
pub(super) fn list_request(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    parameters: &EconomyParameters,
    job: u32,
    jobs: u32,
    buyer: u32,
) {
    if comptime!(
        config.commercial_networks == CommercialNetworks::Enabled
            && matches!(
                parameters.market,
                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
            )
    ) {
        tables.price_table[queue(config) + job as usize] = buyer;
        if job == 0 {
            tables.price_table[counter(config, comptime!(Counter::InitialOrders))] = jobs;
        }
    }
}

#[derive(CubeType)]
struct RequestedWork {
    units: Ticks,
    fee: Ticks,
}

#[cube]
impl RequestedWork {
    fn of(config: &EconomyConfig, tables: &MarketTables, buyer: u32, broker: u32) -> Self {
        let units = read_wide(config, tables, buyer, comptime!(WideColumn::Quantity));
        let gross = commission(
            read(config, tables, buyer, comptime!(Column::Ask)),
            units,
            relationships::commission_rate(config, tables, broker),
        );
        let fee = select(
            read(config, tables, buyer, comptime!(Column::Parent)) < config.actors,
            net_of_referral(gross),
            gross,
        );
        RequestedWork {
            units,
            fee: congestion::expected(fee, read(config, tables, buyer, comptime!(Column::Risk))),
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn charge(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
    good: u32,
    #[comptime] market: MarketFlag,
) -> Ticks {
    let mut fee = zero();
    if comptime!(
        matches!(config.commercial_networks, CommercialNetworks::Enabled)
            && matches!(
                market,
                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
            )
    ) && buyer >= config.first_firm
        && active_good(config, tables, good)
        && read(config, tables, buyer, comptime!(Column::Matched)) < config.actors
        && seller == read(config, tables, buyer, comptime!(Column::Seller))
    {
        fee = read_wide(config, tables, buyer, comptime!(WideColumn::Charge));
    }
    fee
}

#[cube]
pub(in crate::simulation::economy) fn commercial_input(
    config: &EconomyConfig,
    tables: &MarketTables,
    parameters: &EconomyParameters,
    buyer: u32,
) -> bool {
    let mut active = false;
    if comptime!(
        !config.commercial_networks.is_disabled()
            && parameters.discovery.indexed()
            && matches!(
                parameters.market,
                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
            )
    ) && buyer >= config.first_firm
    {
        active = active_good(config, tables, parameters.traded_good());
    }
    active
}

#[cube]
pub(in crate::simulation::economy) fn exhausted(
    config: &EconomyConfig,
    tables: &MarketTables,
    parameters: &EconomyParameters,
    buyer: u32,
    seller: u32,
) -> bool {
    let mut unavailable = false;
    if parameters.matching_round > 0 && commercial_input(config, tables, parameters, buyer) {
        unavailable = read(config, tables, buyer, comptime!(Column::FailedSeller)) == seller;
    }
    unavailable
}

#[cube]
pub(in crate::simulation::economy) fn seller_shortfall(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    seller: u32,
    missing: Ticks,
) {
    write(
        config,
        tables,
        buyer,
        seller,
        comptime!(Column::FailedSeller),
    );
    write(config, tables, buyer, 1, comptime!(Column::Shortfall));
    write_wide(
        config,
        tables,
        buyer,
        missing,
        comptime!(WideColumn::Shortfall),
    );
}

#[cube]
pub(in crate::simulation::economy) fn filled_quantity(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    seller: u32,
    requested: Ticks,
) -> Ticks {
    let mut filled = requested;
    let missing = unfilled_units(config, tables, buyer, seller);
    if !equal(missing, zero()) {
        filled = positive(requested, missing);
        if read(config, tables, buyer, comptime!(Column::Matched)) < config.actors {
            let fee = commission(
                read(config, tables, buyer, comptime!(Column::Ask)),
                filled,
                read(config, tables, buyer, comptime!(Column::Rate)),
            );
            write_wide(config, tables, buyer, fee, comptime!(WideColumn::Charge));
            write_wide(
                config,
                tables,
                buyer,
                filled,
                comptime!(WideColumn::Quantity),
            );
        }
    }
    filled
}

#[cube]
pub(in crate::simulation::economy) fn unfilled_units(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
) -> Ticks {
    let mut missing = zero();
    if read(config, tables, buyer, comptime!(Column::Shortfall)) > 0
        && read(config, tables, buyer, comptime!(Column::FailedSeller)) == seller
    {
        missing = read_wide(config, tables, buyer, comptime!(WideColumn::Shortfall));
    }
    missing
}

#[cube]
pub(in crate::simulation::economy) fn seller_decision(
    tables: &mut MarketTables,
    ledger: &Ledger<'_>,
    buyer: u32,
    seller: u32,
    stock: Ticks,
    available: Ticks,
    sales: Ticks,
    quantity: Ticks,
    funds: Ticks,
    net_freight_rate: u32,
) {
    let config = ledger.config;
    if buyer >= config.first_firm
        && read(config, tables, buyer, comptime!(Column::Matched)) < config.actors
        && seller == read(config, tables, buyer, comptime!(Column::Seller))
    {
        let mut reasons = code_word::<SellerConstraint>(SellerConstraint::Inventory)
            * u32::cast_from(lt(stock, quantity))
            + code_word::<SellerConstraint>(SellerConstraint::FreightFunds)
                * u32::cast_from(
                    net_freight_rate > 0 && lt(divide(funds, max(net_freight_rate, 1)), quantity),
                );
        if pricing::merchant(ledger, seller) {
            let open = ledger.value(Field::RetailOpen, seller);
            let admin = ticks(
                read(config, tables, seller, comptime!(Column::Administration)),
                0,
            );
            let without_brokers = positive(plus(open, admin).value, sales);
            let with_brokers = positive(
                positive(open, sales),
                ledger.value_at(
                    relationships::field(config, comptime!(CommercialAccount::BrokerageUnits)),
                    seller,
                ),
            );
            reasons += code_word::<SellerConstraint>(SellerConstraint::Handling)
                * u32::cast_from(lt(without_brokers, quantity));
            reasons += code_word::<SellerConstraint>(SellerConstraint::Brokerage)
                * u32::cast_from(lt(with_brokers, minimum(quantity, without_brokers)));
        } else {
            reasons += code_word::<SellerConstraint>(SellerConstraint::ProtectedStock)
                * u32::cast_from(lt(available, minimum(stock, quantity)));
        }
        write(
            config,
            tables,
            buyer,
            SELLER_DECIDED + reasons,
            comptime!(Column::SellerDecision),
        );
        write(
            config,
            tables,
            buyer,
            quantity.extract(LOW_WORD),
            comptime!(Column::AuthorizedUnits),
        );
    }
}

#[derive(CubeType)]
struct PublishedHoldings {
    brokers: Shared<[u32]>,
    units: Shared<[u32]>,
    broker: u32,
    held: Reservations,
}

#[cube]
impl PublishedHoldings {
    fn new(broker: u32) -> Self {
        PublishedHoldings {
            brokers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            units: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            broker,
            held: Reservations::none(),
        }
    }
}

#[cube]
impl BatchVisitor for PublishedHoldings {
    fn load(&mut self, config: &EconomyConfig, tables: &MarketTables, slot: u32, entry: u32) {
        self.brokers[slot as usize] = read(config, tables, entry, comptime!(Column::Matched));
        self.units[slot as usize] = read(config, tables, entry, comptime!(Column::QuantityLow));
    }

    fn consume(
        &mut self,
        _config: &EconomyConfig,
        _tables: &mut MarketTables,
        count: u32,
        _members: &Members,
    ) {
        for index in 0..count {
            self.held.add(
                &Holding {
                    broker: self.brokers[index as usize],
                    units: self.units[index as usize],
                },
                self.broker,
            );
        }
    }
}

#[cube]
pub(super) fn reserve(input: &mut SearchTiles, members: &Members) {
    let config = &input.config;
    let tables = &mut input.tables;
    let broker = lane_broker(config, tables, members.item);
    let mut holdings = PublishedHoldings::new(broker);
    let published = BlockList::open(config, tables, comptime!(BrokerList::Published));
    visit_blocks::<PublishedHoldings>(
        config,
        tables,
        &published,
        &mut holdings,
        comptime!(LIST_BATCH),
        comptime!(input.parameters.scan),
        members,
    );
    if broker < config.actors {
        let units = holdings.held.units;
        let orders = holdings.held.orders;
        let row = broker_row(config, tables, broker);
        tables.commercial_mut().brokers[row + comptime!(BrokerField::Reserved as usize)] = units;
        tables.commercial_mut().brokers[row + comptime!(BrokerField::ReservedOrders as usize)] =
            orders;
        let used = ticks(units, 0);
        if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
            let admin_labor = BrokerLabor::load(config, tables, broker);
            let settled = broker_value(
                config,
                tables,
                broker,
                comptime!(BrokerField::SettledBefore),
            );
            write(
                config,
                tables,
                broker,
                admin_labor.administration(0, settled + orders) as u32,
                comptime!(Column::Administration),
            );
        }
        if !equal(used, zero()) {
            let mut ledger = Ledger::new(&input.state, config);
            let labor = BrokerLabor::load(config, tables, broker);
            let prior = broker_value(
                config,
                tables,
                broker,
                comptime!(BrokerField::SettledBefore),
            );
            let admin = labor.administration(prior, orders) as u32;
            let open = ledger.value(Field::RetailOpen, broker);
            ledger.set(Field::RetailOpen, broker, minus(open, ticks(admin, 0)));
            ledger.increase_at(
                &mut input.control,
                relationships::field(config, comptime!(CommercialAccount::BrokerageUnits)),
                broker,
                used,
            );
        }
    }
}

#[cube]
pub(super) fn save_fallback(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    score: Ticks,
) {
    write_wide(
        config,
        tables,
        buyer,
        score,
        comptime!(WideColumn::Fallback),
    );
}

#[cube]
pub(super) fn fallback_score(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Ticks {
    read_wide(config, tables, buyer, comptime!(WideColumn::Fallback))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeldOffer {
    Save,
    Restore,
}

#[cube]
fn transfer_offer(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    #[comptime] action: HeldOffer,
) {
    for field in 0..comptime!(OFFER_WORDS) {
        let live = firm_field(config, buyer, comptime!(Column::Venue as usize) + field);
        let held = firm_field(config, buyer, comptime!(FirmRow::HELD) + field);
        match comptime!(action) {
            HeldOffer::Save => tables.price_table[held] = tables.price_table[live],
            HeldOffer::Restore => tables.price_table[live] = tables.price_table[held],
        };
    }
}

#[cube]
fn held_value(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    #[comptime] field: Column,
) -> u32 {
    tables.price_table[firm_field(
        config,
        buyer,
        comptime!(FirmRow::HELD + field as usize - Column::Venue as usize),
    )]
}

#[cube]
fn held_score(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Ticks {
    let mut score = ticks(u32::MAX, u32::MAX);
    if held_value(config, tables, buyer, comptime!(Column::Venue)) < config.actors {
        let amount = held_value(config, tables, buyer, comptime!(Column::QuantityLow));
        let target = read_wide(config, tables, buyer, comptime!(WideColumn::PriceTarget));
        score = ticks(
            held_value(config, tables, buyer, comptime!(Column::UnitScore)),
            positive(
                target,
                congestion::expected(
                    ticks(amount, 0),
                    held_value(config, tables, buyer, comptime!(Column::Risk)),
                ),
            )
            .extract(LOW_WORD),
        );
    }
    score
}

#[cube]
pub(super) fn queue_shortfalls(input: &mut SearchTiles, members: &Members) {
    let config = &input.config;
    let tables = &mut input.tables;
    let slot = members.item;
    let count = input.control[SEARCHES_WORD];
    if slot < count {
        let buyer = queued_buyer(&input.searches, config.actors, slot, JobQueue::Searches);
        if buyer >= config.first_firm {
            let broker = read(config, tables, buyer, comptime!(Column::Matched));
            let allocated = read(config, tables, buyer, comptime!(Column::QuantityLow));
            if broker < config.actors
                && allocated < read(config, tables, buyer, comptime!(Column::RequestQuantity))
            {
                if lt(
                    quoted_score(config, tables, buyer),
                    fallback_score(config, tables, buyer),
                ) {
                    transfer_offer(config, tables, buyer, comptime!(HeldOffer::Save));
                } else if comptime!(
                    input.program.commercial_metrics == configuration::Feature::Enabled
                ) {
                    write(
                        config,
                        tables,
                        buyer,
                        allocated,
                        comptime!(Column::EarlyRelease),
                    );
                }
                write(config, tables, buyer, NO_ACTOR, comptime!(Column::Matched));
                write(config, tables, buyer, NO_ACTOR, comptime!(Column::Venue));
                write(
                    config,
                    tables,
                    buyer,
                    code_word::<DiscoveryPlan>(DiscoveryPlan::Retry),
                    comptime!(Column::DiscoveryPlan),
                );
            }
        }
    }
}

#[derive(CubeType)]
struct Holding {
    broker: u32,
    units: u32,
}

#[cube]
impl Holding {
    fn live(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Self {
        Holding {
            broker: read(config, tables, buyer, comptime!(Column::Matched)),
            units: read(config, tables, buyer, comptime!(Column::QuantityLow)),
        }
    }

    fn kept(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Self {
        let live = Holding::live(config, tables, buyer);
        let kept = live.broker < config.actors;
        Holding {
            broker: select(
                kept,
                live.broker,
                held_value(config, tables, buyer, comptime!(Column::Venue)),
            ),
            units: select(
                kept,
                live.units,
                held_value(config, tables, buyer, comptime!(Column::QuantityLow)),
            ),
        }
    }
}

#[derive(CubeType)]
struct Reservations {
    units: u32,
    orders: u32,
}

#[cube]
impl Reservations {
    fn none() -> Self {
        Reservations {
            units: 0,
            orders: 0,
        }
    }

    fn add(&mut self, holding: &Holding, broker: u32) {
        let own = holding.broker == broker;
        self.units += select(own, holding.units, 0);
        self.orders += u32::cast_from(own && holding.units > 0);
    }
}

#[cube]
fn fold_requests(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    control: &mut [u32],
    broker: u32,
) {
    let row = broker_row(config, tables, broker);
    let overflow =
        tables.commercial().brokers[row + comptime!(BrokerField::RequestedOverflow as usize)];
    let units = Wide {
        value: native(load_tick_pair(
            &tables.commercial().brokers,
            row,
            comptime!(BrokerField::RequestedUnitsLow as usize),
        )),
        overflow,
    };
    let fees = Wide {
        value: native(load_tick_pair(
            &tables.commercial().brokers,
            row,
            comptime!(BrokerField::RequestedFeesLow as usize),
        )),
        overflow,
    };
    let requests =
        tables.commercial().brokers[row + comptime!(BrokerField::InitialRequests as usize)];
    post_requests(config, tables, control, broker, &units, &fees, requests);
}

#[cube]
fn post_requests(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    control: &mut [u32],
    broker: u32,
    units: &Wide,
    fees: &Wide,
    requests: u32,
) {
    let orders = ticks(requests, 0);
    let history = &mut tables.commercial_mut().portfolios;
    let at = relationships::portfolio(config, broker);
    let requested = units.onto(load_tick_pair(
        &*history,
        at,
        comptime!(crate::domain::commerce::REQUESTED_UNITS),
    ));
    let ordered = plus(
        load_tick_pair(
            &*history,
            at,
            comptime!(crate::domain::commerce::REQUESTED_ORDERS),
        ),
        orders,
    );
    let expected = fees.onto(load_tick_pair(
        &*history,
        at,
        comptime!(crate::domain::commerce::EXPECTED_FEES),
    ));
    store_tick_pair(
        history,
        at,
        comptime!(crate::domain::commerce::REQUESTED_UNITS),
        requested.value,
    );
    store_tick_pair(
        history,
        at,
        comptime!(crate::domain::commerce::REQUESTED_ORDERS),
        ordered.value,
    );
    store_tick_pair(
        history,
        at,
        comptime!(crate::domain::commerce::EXPECTED_FEES),
        expected.value,
    );
    requested.faults.record(control);
    ordered.faults.record(control);
    expected.faults.record(control);
}

#[cube]
fn retried(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> bool {
    Code::<DiscoveryPlan>::load(read(
        config,
        tables,
        buyer,
        comptime!(Column::DiscoveryPlan),
    ))
    .is(DiscoveryPlan::Retry)
}

#[cube]
fn lane_broker(config: &EconomyConfig, tables: &MarketTables, slot: u32) -> u32 {
    let mut broker = no_actor();
    if slot < config.brokers {
        broker = broker_at(config, tables, slot);
    }
    broker
}

#[derive(CubeType)]
struct RetryQueue {
    buyers: Shared<[u32]>,
    retried: Shared<[u32]>,
    queued: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl RetryQueue {
    fn new(#[comptime] scan: parallel::ScanMode) -> Self {
        RetryQueue {
            buyers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            retried: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            queued: 0,
            scan,
        }
    }
}

#[cube]
impl BatchVisitor for RetryQueue {
    fn load(&mut self, config: &EconomyConfig, tables: &MarketTables, slot: u32, entry: u32) {
        self.buyers[slot as usize] = entry;
        self.retried[slot as usize] = u32::cast_from(retried(config, tables, entry));
    }

    fn consume(
        &mut self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        count: u32,
        members: &Members,
    ) {
        let prefix = batch_prefix(
            &self.retried,
            count,
            comptime!(LIST_BATCH),
            comptime!(self.scan),
            members,
        );
        if members.group == 0 {
            let mut at = self.queued + prefix.base;
            for offset in 0..prefix.span {
                let slot = min(
                    members.unit * prefix.span + offset,
                    comptime!(LIST_BATCH) - 1,
                );
                if members.unit * prefix.span + offset < count && self.retried[slot as usize] == 1 {
                    tables.price_table[queue(config) + at as usize] = self.buyers[slot as usize];
                    at += 1;
                }
            }
        }
        self.queued += prefix.total;
    }
}

#[cube]
fn request_holdings(
    config: &EconomyConfig,
    tables: &MarketTables,
    slot: u32,
    broker: u32,
) -> Reservations {
    let requests = PriceTable::new(config).request_groups();
    let segment = requests.segment(tables, slot);
    let mut held = Reservations::none();
    for index in segment.start..segment.end {
        held.add(
            &Holding::kept(config, tables, requests.item(tables, index)),
            broker,
        );
    }
    held
}

#[cube]
pub(super) fn retry_capacity(input: &mut SearchTiles, members: &Members) {
    let config = &input.config;
    let tables = &mut input.tables;
    let broker = lane_broker(config, tables, members.item);
    let table = PriceTable::new(config);
    let mut retries = RetryQueue::new(comptime!(input.parameters.scan));
    let requests = tables.price_table[table.requests()];
    visit_queue::<RetryQueue>(
        config,
        tables,
        table.request_entries(),
        requests,
        &mut retries,
        comptime!(LIST_BATCH),
        members,
    );
    if members.item == 0 {
        tables.price_table[counter(config, comptime!(Counter::Retries))] = retries.queued;
    }
    if input.parameters.matching_round == 0 && broker < config.actors {
        fold_requests(config, tables, &mut input.control, broker);
    }
    if retries.queued > 0 && broker < config.actors {
        let held = request_holdings(config, tables, members.item, broker);
        let row = broker_row(config, tables, broker);
        let labor = BrokerLabor::load(config, tables, broker);
        let used = held.units + labor.administration(labor.prior_orders, held.orders) as u32;
        tables.commercial_mut().brokers[row + comptime!(BrokerField::PriorOrders as usize)] =
            labor.prior_orders + held.orders;
        tables.commercial_mut().brokers[row + comptime!(BrokerField::Capacity as usize)] =
            labor.capacity - used;
        let available = BrokerLabor::load(config, tables, broker);
        let quoted = available.grant(0, 0, available.capacity);
        tables.commercial_mut().brokers[row + comptime!(BrokerField::QuotedUnits as usize)] =
            quoted;
        if quoted == 0 {
            mark_active(config, tables, broker, 0);
        }
    }
}

#[cube]
pub(super) fn publish(input: &mut SearchTiles, members: &Members) {
    let slot = members.item;
    let count = input.control[SEARCHES_WORD];
    let mut purchased = max_word();
    let mut published = no_actor();
    let config = &input.config;
    let tables = &mut input.tables;
    if slot < count {
        let buyer = queued_buyer(&input.searches, config.actors, slot, JobQueue::Searches);
        if buyer >= config.first_firm
            && (read(config, tables, buyer, comptime!(Column::Matched)) < config.actors
                || Code::<DiscoveryPlan>::load(read(
                    config,
                    tables,
                    buyer,
                    comptime!(Column::DiscoveryPlan),
                ))
                .is(DiscoveryPlan::Retry))
        {
            let at = buyer * comptime!(ProposalLayout::WORDS as u32);
            let actors = input.actors.clone();
            let fresh = read(config, tables, buyer, comptime!(Column::Matched));
            let held = held_value(config, tables, buyer, comptime!(Column::Venue));
            let fallback = fallback_score(config, tables, buyer);
            let incumbent = held_score(config, tables, buyer);
            let mut chosen = no_actor();
            let mut restored = false;
            if fresh < config.actors
                && lt(
                    quoted_score(config, tables, buyer),
                    minimum(fallback, incumbent),
                )
            {
                chosen = fresh;
            } else {
                let amount = read_wide(config, tables, buyer, comptime!(WideColumn::Quantity))
                    .extract(LOW_WORD);
                if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled)
                    && fresh < config.actors
                {
                    write(
                        config,
                        tables,
                        buyer,
                        amount,
                        comptime!(Column::FreshRelease),
                    );
                }
                if held < config.actors && lt(incumbent, fallback) {
                    chosen = held;
                    restored = true;
                    transfer_offer(config, tables, buyer, comptime!(HeldOffer::Restore));
                }
            }
            if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled)
                && !restored
                && held < config.actors
            {
                let released = held_value(config, tables, buyer, comptime!(Column::QuantityLow));
                write(
                    config,
                    tables,
                    buyer,
                    released,
                    comptime!(Column::HeldRelease),
                );
            }
            write(config, tables, buyer, chosen, comptime!(Column::Matched));
            published = select(chosen < config.actors, buyer, NO_ACTOR);
            if chosen < config.actors {
                let seller = read(config, tables, buyer, comptime!(Column::Seller));
                MarketProposal {
                    peer: seller,
                    quantity: read_wide(config, tables, buyer, comptime!(WideColumn::Quantity)),
                    trip: actors.distance(buyer, seller),
                }
                .store(&mut input.proposals, buyer);
            }
            let seller = input
                .proposals
                .get(at + comptime!(ProposalLayout::ACTOR as u32));
            if seller != NO_ACTOR {
                let amount = ticks(
                    input
                        .proposals
                        .get(at + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                    input
                        .proposals
                        .get(at + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                );
                record_purchase(
                    config,
                    &actors,
                    &mut input.searches,
                    &mut input.successes,
                    &mut input.control,
                    &input.parameters,
                    buyer,
                    &railway::DeliveryRequest {
                        buyer,
                        seller,
                        trip: input
                            .proposals
                            .get(at + comptime!(ProposalLayout::DISTANCE as u32)),
                        buyer_access: BuyerLocation::new(&actors, config, buyer).access,
                    },
                    amount,
                    comptime!(input.program.collection),
                );
                purchased = buyer;
            }
        }
    }
    input.append_purchase(slot, count, purchased, members);
    append_block(
        &input.config,
        &mut input.tables,
        comptime!(BrokerList::Published),
        published,
        &ListBlock {
            index: members.group,
            capacity: members.width,
            blocks: ceildiv(count, members.width),
        },
        comptime!(input.parameters.scan),
        members,
    );
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum SellerRecovery {
    Scheduled,
    Collect,
}

impl SellerRecovery {
    pub(in crate::simulation) fn for_market(
        networks: CommercialNetworks,
        market: crate::domain::Market,
        rounds: usize,
    ) -> Self {
        match (networks, rounds) {
            (CommercialNetworks::Enabled, 1) if applies(networks, market) => Self::Collect,
            _ => Self::Scheduled,
        }
    }

    pub(in crate::simulation) fn prepare(
        self,
        simulation: &mut Simulation,
    ) -> anyhow::Result<usize> {
        let count = match self {
            Self::Collect => pending_seller_retries(simulation)?,
            Self::Scheduled => 0,
        };
        if count > 0 {
            schedule_seller_retries(simulation, count);
        }
        Ok(count)
    }
}

fn pending_seller_retries(simulation: &mut Simulation) -> anyhow::Result<usize> {
    let timer = simulation.stage_timer(ProfileChannel::Recovery);
    let config = &simulation.economy.config;
    let pending = simulation.device.read_range(
        &config.price_table,
        PriceTable::of(config).counter(Counter::SellerRetries),
        1,
    )?[0] as usize;
    if let Some(elapsed) = timer.elapsed() {
        eprintln!(
            "RECOVERY_READ day={} ns={}",
            simulation.clock.day + 1,
            elapsed.as_nanos()
        );
    }
    Ok(pending)
}

fn schedule_seller_retries(simulation: &Simulation, count: usize) {
    let config = &simulation.economy.config;
    let device = &simulation.device;
    PrepareSellerRetries::launch_tiled(
        device,
        Tiling::whole(ITEMS, config.actors as usize, device.workgroup),
        |_| PrepareSellerRetriesInputLaunch {
            config: config.launch(),
            tables: config.tables(),
            proposals: simulation.market.work.proposals.buffer_arg(),
            scratch: simulation.market.work.scratch.buffer_arg(),
            control: simulation.economy.control.buffer_arg(),
            retries: count as u32,
        },
    );
    orders::prepare_dispatch(
        &simulation.device,
        &simulation.economy.control,
        &simulation.market.searches.dispatches,
        config.actors as usize,
    );
}

pub(in crate::simulation) fn route_books(
    config: &configuration::Configuration,
    good: Good,
) -> std::ops::Range<usize> {
    BrokerTable::of(config).route_books(good)
}

struct InvalidateFirmTopology;

#[cube]
impl Kernel for InvalidateFirmTopology {
    type Input = TopologyInput;

    fn execute(mut input: TopologyInput, space: &Partitioning) {
        let config = EconomyConfig::of(input.config);
        let tables = &mut input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let firm = config.first_firm + members.item;
                if firm < config.actors {
                    invalidate_topology(&config, tables, firm);
                }
            }
        }
    }
}

pub(in crate::simulation) fn invalidate_topology_everywhere(simulation: &Simulation) {
    let count = (simulation.economy.config.actors - simulation.economy.config.first_firm) as usize;
    if count > 0 {
        InvalidateFirmTopology::launch_tiled(
            &simulation.device,
            Tiling::whole(ITEMS, count, simulation.device.workgroup),
            |_| TopologyInputLaunch {
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.tables(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct PrepareSellerRetriesInput {
    config: EconomySettings,
    tables: MarketTables,
    proposals: Box<[u32]>,
    scratch: Box<[u32]>,
    control: Box<[u32]>,
    retries: u32,
}

#[derive(CubeType)]
struct PrepareSellerRetriesTiles {
    config: EconomyConfig,
    tables: MarketTables,
    proposals: Words,
    scratch: Words,
    control: Box<[u32]>,
    retries: u32,
}

#[cube]
impl PrepareSellerRetriesTiles {
    fn of(input: PrepareSellerRetriesInput) -> PrepareSellerRetriesTiles {
        PrepareSellerRetriesTiles {
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            retries: input.retries,
        }
    }
}

struct PrepareSellerRetries;

#[cube]
impl Kernel for PrepareSellerRetries {
    type Input = PrepareSellerRetriesInput;

    fn execute(input: PrepareSellerRetriesInput, space: &Partitioning) {
        let mut input = PrepareSellerRetriesTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let source = input.tables.price_table
                    [counter(&input.config, comptime!(Counter::SellerSource))];
                let count = input.control[CONSTRUCTED_EVENTS_WORD];
                let slot = members.item;
                if slot < count {
                    let actor = input
                        .scratch
                        .get(SortedOrders::new(source, input.config.actors).buyer(slot) as u32);
                    input.proposals.set(
                        actor * comptime!(ProposalLayout::WORDS as u32)
                            + comptime!(ProposalLayout::ACTOR as u32),
                        NO_ACTOR,
                    );
                }
                if members.item == 0 {
                    input.control[orders::PREPARATION_ACTORS_WORD] = input.retries;
                }
            }
        }
    }
}

pub(in crate::simulation) fn finish(
    simulation: &Simulation,
    parameters: &EconomyParameters,
    metrics: configuration::Feature,
    recovery: SellerRecovery,
    profile: &crate::simulation::runtime::profiling::MarketProfile,
) {
    let device = &simulation.device;
    let lanes = match (device.capabilities.plane_width(), parameters.market) {
        (PlaneWidth::Fixed(32), MarketFlag::Input(InputMarket::Other)) => {
            pricing::SearchLanes::Plane
        }
        _ => pricing::SearchLanes::Single,
    };
    let lanes_per_order = match lanes {
        pricing::SearchLanes::Plane => pricing::SEARCH_PLANE as usize,
        pricing::SearchLanes::Single => 1,
    };
    let groups = (parameters.count as usize * lanes_per_order)
        .div_ceil(device.workgroup as usize)
        .max(1);
    let window = profile.start(device);
    CompleteOrders::launch_tiled(
        device,
        Tiling::whole(ITEMS, groups * device.workgroup as usize, device.workgroup),
        |_| CompleteOrdersInputLaunch {
            state: simulation.economy.state.buffer_arg(),
            actors: simulation.economy.actors.buffer_arg(),
            config: simulation.economy.config.launch(),
            tables: simulation.economy.config.commercial_tables(),
            proposals: simulation.market.work.proposals.buffer_arg(),
            scratch: simulation.market.work.scratch.buffer_arg(),
            control: simulation.economy.control.buffer_arg(),
            parameters: parameters.launch(),
            recovery,
            metrics,
            lanes,
        },
    );
    ObserveSellers::launch_tiled(
        device,
        Tiling::whole(ITEMS, parameters.count.max(1) as usize, device.workgroup).persistent(device),
        |_| ObserveSellersInputLaunch {
            config: simulation.economy.config.launch(),
            tables: simulation.economy.config.commercial_tables(),
            scratch: simulation.market.work.scratch.buffer_arg(),
            proposals: simulation.market.work.proposals.buffer_arg(),
            control: simulation.economy.control.buffer_arg(),
            parameters: parameters.launch(),
            recovery,
        },
    );
    profile.end(device, window, "BROKER", "SettleOrdersAndRelationships");
    let window = profile.start(device);
    post_commissions(simulation, parameters.scan, recovery);
    profile.end(device, window, "BROKER", "PostCommissionsAndRelease");
}

#[derive(CubeType, CubeLaunch)]
struct CompleteOrdersInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    proposals: Box<[u32]>,
    scratch: Box<[u32]>,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    metrics: configuration::Feature,
    #[cube(comptime)]
    lanes: pricing::SearchLanes,
}

#[derive(CubeType)]
struct CompleteOrdersTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    proposals: Words,
    scratch: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    metrics: configuration::Feature,
    #[cube(comptime)]
    lanes: pricing::SearchLanes,
}

#[cube]
impl CompleteOrdersTiles {
    fn of(input: CompleteOrdersInput) -> CompleteOrdersTiles {
        CompleteOrdersTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            parameters: input.parameters,
            recovery: comptime!(input.recovery),
            metrics: comptime!(input.metrics),
            lanes: comptime!(input.lanes),
        }
    }
}

struct CompleteOrders;

#[cube]
impl Kernel for CompleteOrders {
    type Input = CompleteOrdersInput;

    fn execute(input: CompleteOrdersInput, space: &Partitioning) {
        let mut input = CompleteOrdersTiles::of(input);
        let tables = &mut input.tables;
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if comptime!(input.recovery == SellerRecovery::Collect) && members.item == 0 {
                    tables.price_table[counter(&input.config, comptime!(Counter::SellerSource))] =
                        input.parameters.sort_source;
                }
                let width = comptime!(match input.lanes {
                    pricing::SearchLanes::Single => 1u32,
                    pricing::SearchLanes::Plane => pricing::SEARCH_PLANE,
                });
                let mut lead = true;
                if comptime!(input.lanes == pricing::SearchLanes::Plane) {
                    lead = UNIT_POS_PLANE == 0;
                }
                let slot = members.item / width;
                let count = input.control[CONSTRUCTED_EVENTS_WORD];
                let mut clear = KernelFaults::load(&input.control).is_empty();
                if comptime!(input.lanes == pricing::SearchLanes::Plane) {
                    clear = plane_all(clear);
                }
                if slot < count && clear {
                    let buyer = input
                        .scratch
                        .get(SortedOrders::of(&input.parameters).buyer(slot) as u32);
                    if buyer >= input.config.first_firm && buyer < input.config.actors {
                        let status = KernelEventStatus::load(
                            &input.scratch,
                            scratch_slot(ScratchRegion::Statuses, input.parameters.count, buyer),
                        );
                        let at = buyer * comptime!(ProposalLayout::WORDS as u32);
                        let seller = input
                            .proposals
                            .get(at + comptime!(ProposalLayout::ACTOR as u32));
                        if lead
                            && read(&input.config, tables, buyer, comptime!(Column::Shortfall)) != 0
                        {
                            let failed = read(
                                &input.config,
                                tables,
                                buyer,
                                comptime!(Column::FailedSeller),
                            );
                            relationships::missed(
                                &input.config,
                                tables,
                                buyer,
                                failed,
                                input.parameters.traded_good(),
                                input.parameters.day,
                            );
                        }
                        if status.contains(comptime!(EventStatus::Accepted)) {
                            let amount = ticks(
                                input
                                    .proposals
                                    .get(at + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                                input
                                    .proposals
                                    .get(at + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                            );
                            let good = input.parameters.traded_good();
                            let actor_table = input.actors.clone();
                            let terms = household_production::TradeFields::new(
                                &actor_table,
                                &input.config,
                                seller,
                                good,
                            );
                            let mut ledger = Ledger::new(&input.state, &input.config);
                            let ask = ledger.number_at(terms.price, seller);
                            let value = times(amount, ask).value;
                            Relationship::record(
                                &input.config,
                                tables,
                                buyer,
                                seller,
                                relationships::code(good, comptime!(Connection::Supplier)),
                                input.parameters.day,
                                amount,
                                value,
                                comptime!(input.lanes),
                            );
                            let broker =
                                read(&input.config, tables, buyer, comptime!(Column::Matched));
                            if comptime!(input.metrics == configuration::Feature::Enabled) && lead {
                                let known = select(
                                    broker < input.config.actors,
                                    broker
                                        == read(
                                            &input.config,
                                            tables,
                                            buyer,
                                            comptime!(Column::KnownVenue),
                                        ),
                                    seller
                                        == read(
                                            &input.config,
                                            tables,
                                            buyer,
                                            comptime!(Column::DirectSeller),
                                        ),
                                );
                                write(
                                    &input.config,
                                    tables,
                                    buyer,
                                    code_word::<SettlementOutcome>(SettlementOutcome::Discovered)
                                        + u32::cast_from(known),
                                    comptime!(Column::Settled),
                                );
                            }
                            let mut repeat = false;
                            if broker < input.config.actors {
                                repeat = relationships::record_broker(
                                    &input.config,
                                    tables,
                                    buyer,
                                    broker,
                                    good,
                                    input.parameters.day,
                                    amount,
                                    value,
                                    comptime!(input.lanes),
                                );
                            }
                            if comptime!(
                                input.config.commercial_networks == CommercialNetworks::Enabled
                            ) && broker < input.config.actors
                                && lead
                            {
                                write(
                                    &input.config,
                                    tables,
                                    buyer,
                                    select(
                                        repeat,
                                        code_word::<BrokerSettlement>(BrokerSettlement::Repeat),
                                        code_word::<BrokerSettlement>(BrokerSettlement::New),
                                    ),
                                    comptime!(Column::Settlement),
                                );
                                write_wide(
                                    &input.config,
                                    tables,
                                    buyer,
                                    value,
                                    comptime!(WideColumn::SettledValue),
                                );
                                let net = read_wide(
                                    &input.config,
                                    tables,
                                    buyer,
                                    comptime!(WideColumn::Charge),
                                );
                                let fee = unit_fee(net, amount);
                                if fee > 0 {
                                    for slot in 0..INPUT_SLOTS {
                                        if ledger.number_at(input_good_field(slot), buyer) == good {
                                            ledger.increase_at(
                                                &mut input.control,
                                                input_cost_field(slot),
                                                buyer,
                                                ticks(fee, 0),
                                            );
                                        }
                                    }
                                    if pricing::merchant(&ledger, buyer) {
                                        let field = pricing::cost_field(
                                            &input.config,
                                            input.actors.clone().kind(buyer).output(),
                                            good,
                                        );
                                        ledger.increase_at(
                                            &mut input.control,
                                            field,
                                            buyer,
                                            ticks(fee, 0),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

const OBSERVE_RUN: u32 = 8;

#[derive(CubeType, CubeLaunch)]
struct ObserveSellersInput {
    config: EconomySettings,
    tables: MarketTables,
    scratch: Box<[u32]>,
    proposals: Box<[u32]>,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
}

#[derive(CubeType)]
struct ObserveSellersTiles {
    config: EconomyConfig,
    tables: MarketTables,
    scratch: Words,
    proposals: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
}

#[cube]
impl ObserveSellersTiles {
    fn of(input: ObserveSellersInput) -> ObserveSellersTiles {
        ObserveSellersTiles {
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            scratch: Words::buffer(&input.scratch),
            proposals: Words::buffer(&input.proposals),
            control: input.control,
            parameters: input.parameters,
            recovery: comptime!(input.recovery),
        }
    }
}

#[cube]
fn seller_retry(input: &ObserveSellersTiles, slot: u32) -> u32 {
    let config = &input.config;
    let tables = &input.tables;
    let mut retry = no_actor();
    if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot) as u32);
        if buyer >= config.first_firm && buyer < config.actors {
            retry = select(
                read(config, tables, buyer, comptime!(Column::Shortfall)) != 0,
                buyer,
                NO_ACTOR,
            );
        }
    }
    retry
}

struct ObserveSellers;

#[cube]
impl Kernel for ObserveSellers {
    type Input = ObserveSellersInput;

    fn execute(input: ObserveSellersInput, space: &Partitioning) {
        let mut input = ObserveSellersTiles::of(input);
        input.parameters.refresh(&mut input.config);
        let work = comptime!(space.levels()[0].dimensions()[0]);
        let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
        let chunks = ceildiv(input.control[CONSTRUCTED_EVENTS_WORD], width);
        for group in active_walk(space, chunks) {
            for unit in &group {
                let members = Members::of(space, &unit);
                observe_sellers(&mut input, &members);
                if comptime!(input.recovery == SellerRecovery::Collect) {
                    let retry = seller_retry(&input, members.item);
                    append_block(
                        &input.config,
                        &mut input.tables,
                        comptime!(BrokerList::SellerRetries),
                        retry,
                        &ListBlock {
                            index: members.group,
                            capacity: members.width,
                            blocks: chunks,
                        },
                        comptime!(input.parameters.scan),
                        &members,
                    );
                }
            }
        }
    }
}

#[derive(CubeType)]
struct OrderFlow {
    seller: u32,
    requested: u64,
    shipped: u64,
}

#[cube]
fn order_seller(input: &mut ObserveSellersTiles, slot: u32) -> u32 {
    let mut seller = no_actor();
    if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot) as u32);
        seller = input.proposals.get(
            buyer * comptime!(ProposalLayout::WORDS as u32)
                + comptime!(ProposalLayout::ACTOR as u32),
        );
    }
    seller
}

#[cube]
fn order_flow(input: &mut ObserveSellersTiles, slot: u32) -> OrderFlow {
    let config = &input.config;
    let tables = &input.tables;
    let mut flow = OrderFlow {
        seller: no_actor(),
        requested: 0,
        shipped: 0,
    };
    if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot) as u32);
        let at = buyer * comptime!(ProposalLayout::WORDS as u32);
        flow.seller = input
            .proposals
            .get(at + comptime!(ProposalLayout::ACTOR as u32));
        if buyer >= config.first_firm
            && buyer < config.actors
            && flow.seller < config.actors
            && (flow.seller >= config.first_firm
                || congestion::household_good(input.parameters.traded_good()))
        {
            let status = KernelEventStatus::load(
                &input.scratch,
                scratch_slot(ScratchRegion::Statuses, input.parameters.count, buyer),
            );
            let shipped = select(
                status.contains(comptime!(EventStatus::Accepted)),
                ticks(
                    input
                        .proposals
                        .get(at + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                    input
                        .proposals
                        .get(at + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                ),
                zero(),
            );
            let requested = plus(shipped, unfilled_units(config, tables, buyer, flow.seller))
                .record(&mut input.control);
            flow.requested = native(requested);
            flow.shipped = native(shipped);
        }
    }
    flow
}

#[derive(CubeType)]
struct SellerFlow {
    requested: Wide,
    shipped: Wide,
}

#[cube]
impl SellerFlow {
    fn none() -> Self {
        SellerFlow {
            requested: Wide::zero(),
            shipped: Wide::zero(),
        }
    }

    fn add(&mut self, requested: u64, shipped: u64) {
        self.requested.add(requested);
        self.shipped.add(shipped);
    }

    fn merge(&mut self, other: &SellerFlow) {
        self.requested.merge(&other.requested);
        self.shipped.merge(&other.shipped);
    }

    fn total(&self, members: &Members) -> SellerFlow {
        SellerFlow {
            requested: self.requested.total(members),
            shipped: self.shipped.total(members),
        }
    }

    fn post(&self, input: &mut ObserveSellersTiles, seller: u32) {
        congestion::observe(
            &input.config,
            &mut input.tables,
            seller,
            input.parameters.traded_good(),
            input.parameters.day,
            &self.requested,
            &self.shipped,
            &mut input.control,
        );
    }
}

#[cube]
fn observe_sellers(input: &mut ObserveSellersTiles, members: &Members) {
    let count = input.control[CONSTRUCTED_EVENTS_WORD];
    let width = members.width;
    let start = members.group * width;
    if start < count {
        let mut sellers = Shared::<[u32]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let mut requested = Shared::<[u64]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let mut shipped = Shared::<[u64]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let lane = members.unit;
        let flow = order_flow(input, start + lane);
        sellers[lane as usize] = flow.seller;
        requested[lane as usize] = flow.requested;
        shipped[lane as usize] = flow.shipped;
        sync_cube();
        let before = select(start > 0, order_seller(input, max(start, 1) - 1), NO_ACTOR);
        let after = order_seller(input, start + width);
        let last = min(count - start, width) - 1;
        let tail = sellers[last as usize];
        let inherited = sellers[0] == before && tail == before;
        let continues = start + width < count && after == tail && !inherited;
        let previous = select(lane > 0, sellers[(max(lane, 1) - 1) as usize], before);
        let mut carry = SellerFlow::none();
        if lane <= last && flow.seller != previous {
            let mut run = SellerFlow::none();
            let mut index = lane;
            while index <= last && sellers[index as usize] == flow.seller {
                run.add(requested[index as usize], shipped[index as usize]);
                index += 1;
            }
            if continues && flow.seller == tail {
                carry.merge(&run);
            } else {
                run.post(input, flow.seller);
            }
        }
        if continues {
            let mut next = start + width;
            let mut going = true;
            while going {
                #[unroll]
                for run in 0..OBSERVE_RUN {
                    let slot = next + run * width + lane;
                    let flow = order_flow(input, slot);
                    if slot < count && flow.seller == tail {
                        carry.add(flow.requested, flow.shipped);
                    }
                }
                next += width * comptime!(OBSERVE_RUN);
                going = next < count && order_seller(input, next) == tail;
            }
            let total = carry.total(members);
            if lane == 0 {
                total.post(input, tail);
            }
        }
        sync_cube();
    }
}

#[derive(CubeType)]
struct Wide {
    value: u64,
    overflow: u32,
}

#[cube]
impl Wide {
    fn zero() -> Wide {
        Wide {
            value: 0,
            overflow: 0,
        }
    }

    fn add(&mut self, amount: u64) {
        let next = self.value + amount;
        self.overflow |= u32::cast_from(next < self.value);
        self.value = next;
    }

    fn merge(&mut self, other: &Wide) {
        self.add(other.value);
        self.overflow |= other.overflow;
    }

    fn total(&self, members: &Members) -> Wide {
        let mut tree = workgroup::WideSumTree::new(self.value, self.overflow, members);
        WorkgroupTree::reduce::<workgroup::WideSumTree>(&mut tree, members);
        let total = Wide {
            value: tree.values[0],
            overflow: tree.flags[0],
        };
        sync_cube();
        total
    }

    fn ticks(&self) -> Ticks {
        ticks(self.value as u32, (self.value >> 32) as u32)
    }

    fn onto(&self, base: Ticks) -> CheckedTicks {
        let mut sum = plus(base, self.ticks());
        if self.overflow != 0 {
            sum.faults.insert(KernelFaults::new(comptime!(
                FaultFlags::ARITHMETIC_OVERFLOW
            )));
        }
        sum
    }
}

#[derive(CubeType)]
struct BrokerSales {
    customers: u32,
    units: u32,
    repeat: u32,
    credit: Wide,
    turnover: Wide,
    referrals: Wide,
}

#[cube]
impl BrokerSales {
    fn none() -> Self {
        BrokerSales {
            customers: 0,
            units: 0,
            repeat: 0,
            credit: Wide::zero(),
            turnover: Wide::zero(),
            referrals: Wide::zero(),
        }
    }
}

#[cube]
fn broker_index(config: &EconomyConfig, tables: &MarketTables, actor: u32) -> u32 {
    let mut slot = no_actor();
    if actor >= config.first_firm && actor < config.actors {
        slot = broker_slot(config, tables, actor);
    }
    slot
}

#[derive(CubeType)]
struct SalesBatch {
    matched: Shared<[u32]>,
    units: Shared<[u32]>,
    repeat: Shared<[u32]>,
    first: Shared<[u32]>,
    second: Shared<[u32]>,
    third: Shared<[u32]>,
    income: Shared<[u64]>,
    value: Shared<[u64]>,
    referral: Shared<[u64]>,
    first_share: Shared<[u64]>,
    second_share: Shared<[u64]>,
    third_share: Shared<[u64]>,
    relevant: Shared<[u32]>,
    order: Shared<[u32]>,
    broker: u32,
    low: u32,
    high: u32,
    sales: BrokerSales,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl SalesBatch {
    fn new(broker: u32, low: u32, high: u32, #[comptime] scan: parallel::ScanMode) -> Self {
        SalesBatch {
            matched: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            units: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            repeat: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            first: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            second: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            third: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            income: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            value: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            referral: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            first_share: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            second_share: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            third_share: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            relevant: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            order: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            broker,
            low,
            high,
            sales: BrokerSales::none(),
            scan,
        }
    }

    fn covers(&self, config: &EconomyConfig, tables: &MarketTables, actor: u32) -> bool {
        let slot = broker_index(config, tables, actor);
        slot >= self.low && slot < self.high
    }
}

#[cube]
impl BatchVisitor for SalesBatch {
    fn load(&mut self, config: &EconomyConfig, tables: &MarketTables, slot: u32, entry: u32) {
        let at = slot as usize;
        let sale = Code::<BrokerSettlement>::load(read(
            config,
            tables,
            entry,
            comptime!(Column::Settlement),
        ));
        let settled = !sale.is(BrokerSettlement::Pending);
        let net = read_wide(config, tables, entry, comptime!(WideColumn::Charge));
        let shares = ReferralShares::of(config, tables, entry, net);
        let matched = select(
            settled,
            read(config, tables, entry, comptime!(Column::Matched)),
            NO_ACTOR,
        );
        let first = select(settled, shares.parents.first, NO_ACTOR);
        let second = select(settled, shares.parents.second, NO_ACTOR);
        let third = select(settled, shares.parents.third, NO_ACTOR);
        self.matched[at] = matched;
        self.units[at] =
            read_wide(config, tables, entry, comptime!(WideColumn::Quantity)).extract(LOW_WORD);
        self.repeat[at] = u32::cast_from(sale.is(BrokerSettlement::Repeat));
        self.first[at] = first;
        self.second[at] = second;
        self.third[at] = third;
        self.income[at] = native(shares.income);
        self.value[at] = native(read_wide(
            config,
            tables,
            entry,
            comptime!(WideColumn::SettledValue),
        ));
        self.referral[at] = native(minus(net, shares.income));
        self.first_share[at] = native(shares.first);
        self.second_share[at] = native(shares.second);
        self.third_share[at] = native(shares.third);
        self.relevant[at] = u32::cast_from(
            self.covers(config, tables, matched)
                || self.covers(config, tables, first)
                || self.covers(config, tables, second)
                || self.covers(config, tables, third),
        );
    }

    fn consume(
        &mut self,
        _config: &EconomyConfig,
        _tables: &mut MarketTables,
        count: u32,
        members: &Members,
    ) {
        let prefix = batch_prefix(
            &self.relevant,
            count,
            comptime!(SALES_BATCH),
            comptime!(self.scan),
            members,
        );
        let mut placed = prefix.base;
        for offset in 0..prefix.span {
            let slot = min(
                members.unit * prefix.span + offset,
                comptime!(SALES_BATCH) - 1,
            );
            if members.unit * prefix.span + offset < count && self.relevant[slot as usize] == 1 {
                self.order[placed as usize] = slot;
                placed += 1;
            }
        }
        sync_cube();
        let broker = self.broker;
        for index in 0..prefix.total {
            let at = self.order[index as usize] as usize;
            let own = self.matched[at] == broker;
            self.sales.customers += u32::cast_from(own);
            self.sales.units += select(own, self.units[at], 0);
            self.sales.repeat += u32::cast_from(own) * self.repeat[at];
            self.sales.credit.add(select(own, self.income[at], 0u64));
            self.sales
                .credit
                .add(select(self.first[at] == broker, self.first_share[at], 0u64));
            self.sales.credit.add(select(
                self.second[at] == broker,
                self.second_share[at],
                0u64,
            ));
            self.sales
                .credit
                .add(select(self.third[at] == broker, self.third_share[at], 0u64));
            self.sales.turnover.add(select(own, self.value[at], 0u64));
            self.sales
                .referrals
                .add(select(own, self.referral[at], 0u64));
        }
    }
}

#[derive(CubeType)]
struct SellerRetryBatch {
    buyers: Shared<[u32]>,
    searches: Words,
    position: u32,
}

#[cube]
impl SellerRetryBatch {
    fn new(searches: Words) -> Self {
        SellerRetryBatch {
            buyers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            searches,
            position: 0,
        }
    }
}

#[cube]
impl BatchVisitor for SellerRetryBatch {
    fn load(&mut self, _config: &EconomyConfig, _tables: &MarketTables, slot: u32, entry: u32) {
        self.buyers[slot as usize] = entry;
    }

    fn consume(
        &mut self,
        config: &EconomyConfig,
        _tables: &mut MarketTables,
        count: u32,
        members: &Members,
    ) {
        let mut slot = members.unit;
        while slot < count {
            ColumnsMut::<SearchColumn>::new(&mut self.searches, config.actors).set(
                SearchColumn::Prepared,
                self.position + slot,
                self.buyers[slot as usize],
            );
            slot += members.width;
        }
        self.position += count;
    }
}

#[derive(CubeType, CubeLaunch)]
struct PostCommissionsInput {
    state: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    control: Box<[u32]>,
    searches: Box<[u32]>,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[derive(CubeType)]
struct PostCommissionsTiles {
    state: Words,
    config: EconomyConfig,
    tables: MarketTables,
    control: Box<[u32]>,
    searches: Words,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl PostCommissionsTiles {
    fn of(input: PostCommissionsInput) -> PostCommissionsTiles {
        PostCommissionsTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            control: input.control,
            searches: Words::buffer(&input.searches),
            recovery: comptime!(input.recovery),
            scan: comptime!(input.scan),
        }
    }
}

#[derive(CubeType)]
struct CommissionHistory {
    turnover: CheckedTicks,
    referrals: CheckedTicks,
}

#[cube]
impl CommissionHistory {
    fn of(config: &EconomyConfig, tables: &MarketTables, broker: u32, sales: &BrokerSales) -> Self {
        let history = &tables.commercial().portfolios;
        let row = relationships::portfolio(config, broker);
        CommissionHistory {
            turnover: sales.turnover.onto(load_tick_pair(
                history,
                row,
                comptime!(crate::domain::commerce::TURNOVER),
            )),
            referrals: sales.referrals.onto(load_tick_pair(
                history,
                row,
                comptime!(crate::domain::commerce::REFERRAL_EXPENSE),
            )),
        }
    }

    fn faults(&self, sales: &BrokerSales) -> KernelFaults {
        let mut faults = self.turnover.faults;
        faults.insert(self.referrals.faults);
        if sales.credit.overflow != 0 {
            faults.insert(KernelFaults::new(comptime!(
                FaultFlags::ARITHMETIC_OVERFLOW
            )));
        }
        faults
    }

    fn store(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        broker: u32,
        sales: &BrokerSales,
    ) {
        let history = &mut tables.commercial_mut().portfolios;
        let row = relationships::portfolio(config, broker);
        store_tick_pair(
            history,
            row,
            comptime!(crate::domain::commerce::TURNOVER),
            self.turnover.value,
        );
        store_tick_pair(
            history,
            row,
            comptime!(crate::domain::commerce::REFERRAL_EXPENSE),
            self.referrals.value,
        );
        history[row + 3] = history[row + 3] + sales.repeat;
    }
}

struct PostCommissions;

#[cube]
impl Kernel for PostCommissions {
    type Input = PostCommissionsInput;

    fn execute(input: PostCommissionsInput, space: &Partitioning) {
        let mut input = PostCommissionsTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if comptime!(input.recovery == SellerRecovery::Collect) && members.group == 0 {
                    let mut retries = SellerRetryBatch::new(input.searches.clone());
                    let pending = BlockList::open(
                        &input.config,
                        &input.tables,
                        comptime!(BrokerList::SellerRetries),
                    );
                    visit_blocks::<SellerRetryBatch>(
                        &input.config,
                        &mut input.tables,
                        &pending,
                        &mut retries,
                        comptime!(LIST_BATCH),
                        comptime!(input.scan),
                        &members,
                    );
                    if members.unit == 0 {
                        input.tables.price_table
                            [counter(&input.config, comptime!(Counter::SellerRetries))] =
                            retries.position;
                    }
                }
                let broker = lane_broker(&input.config, &input.tables, members.item);
                let mut batch = SalesBatch::new(
                    broker,
                    members.group * members.width,
                    members.group * members.width + members.width,
                    comptime!(input.scan),
                );
                let published = BlockList::open(
                    &input.config,
                    &input.tables,
                    comptime!(BrokerList::Published),
                );
                visit_blocks::<SalesBatch>(
                    &input.config,
                    &mut input.tables,
                    &published,
                    &mut batch,
                    comptime!(SALES_BATCH),
                    comptime!(input.scan),
                    &members,
                );
                if broker < input.config.actors {
                    post_sales(&mut input, broker, &batch.sales);
                }
            }
        }
    }
}

#[cube]
fn post_sales(input: &mut PostCommissionsTiles, broker: u32, sales: &BrokerSales) {
    let config = &input.config;
    let tables = &mut input.tables;
    let row = broker_row(config, tables, broker);
    tables.commercial_mut().brokers[row + comptime!(BrokerField::Customers as usize)] =
        sales.customers;
    tables.commercial_mut().brokers[row + comptime!(BrokerField::SettledUnits as usize)] =
        sales.units;
    let history = CommissionHistory::of(config, tables, broker, sales);
    history.faults(sales).record(&mut input.control);
    if KernelFaults::load(&input.control).is_empty() {
        history.store(config, tables, broker, sales);
        let fee = sales.credit.ticks();
        let mut ledger = Ledger::new(&input.state, config);
        let settled = sales.customers;
        let prior = broker_value(
            config,
            tables,
            broker,
            comptime!(BrokerField::SettledBefore),
        );
        let orders = broker_value(
            config,
            tables,
            broker,
            comptime!(BrokerField::ReservedOrders),
        );
        if orders > settled {
            let labor = BrokerLabor::load(config, tables, broker);
            let refund = labor.administration(prior, orders) - labor.administration(prior, settled);
            ledger.increase(
                &mut input.control,
                Field::RetailOpen,
                broker,
                ticks(refund as u32, 0),
            );
        }
        relationships::count_customers(config, tables, broker, settled);
        let released =
            broker_value(config, tables, broker, comptime!(BrokerField::Reserved)) - sales.units;
        if released > 0 {
            let field = relationships::field(config, comptime!(CommercialAccount::BrokerageUnits));
            let reserved = ledger.value_at(field, broker);
            ledger.set_at(field, broker, minus(reserved, ticks(released, 0)));
        }
        if !equal(fee, zero()) {
            ledger.increase(&mut input.control, Field::Cash, broker, fee);
            ledger.increase(&mut input.control, Field::BusinessRevenue, broker, fee);
            ledger.increase_at(
                &mut input.control,
                relationships::field(config, comptime!(CommercialAccount::Commission)),
                broker,
                fee,
            );
        }
    }
}

fn post_commissions(simulation: &Simulation, scan: parallel::ScanMode, recovery: SellerRecovery) {
    let device = &simulation.device;
    let config = &simulation.economy.config;
    let brokers = config.broker_directory.actors.len();
    let lanes = match recovery {
        SellerRecovery::Collect => brokers.max(1),
        SellerRecovery::Scheduled => brokers,
    };
    if lanes > 0 && config.commercial_networks == CommercialNetworks::Enabled {
        PostCommissions::launch_tiled(
            device,
            Tiling::whole(ITEMS, lanes, MAX_WORKGROUP_SIZE),
            |_| PostCommissionsInputLaunch {
                state: simulation.economy.state.buffer_arg(),
                config: config.launch(),
                tables: config.commercial_tables(),
                control: simulation.economy.control.buffer_arg(),
                searches: simulation.market.searches.requests.buffer_arg(),
                recovery,
                scan,
            },
        );
    }
}

pub(in crate::simulation) fn begin_day(simulation: &Simulation) {
    if matches!(
        simulation.economy.config.commercial_networks,
        CommercialNetworks::Enabled
    ) {
        let device = &simulation.device;
        ClearAccounts::launch_tiled(
            device,
            Tiling::whole(
                ITEMS,
                simulation.economy.config.broker_directory.actors.len(),
                device.workgroup,
            ),
            |_| ClearAccountsInputLaunch {
                state: simulation.economy.state.buffer_arg(),
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.commercial_tables(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClearAccountsInput {
    state: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
}

#[derive(CubeType)]
struct ClearAccountsTiles {
    state: Words,
    config: EconomyConfig,
    tables: MarketTables,
}

#[cube]
impl ClearAccountsTiles {
    fn of(input: ClearAccountsInput) -> ClearAccountsTiles {
        ClearAccountsTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
        }
    }
}

struct ClearAccounts;

#[cube]
impl Kernel for ClearAccounts {
    type Input = ClearAccountsInput;

    fn execute(input: ClearAccountsInput, space: &Partitioning) {
        let mut input = ClearAccountsTiles::of(input);
        let tables = &mut input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                if slot < input.config.brokers {
                    let actor = broker_at(&input.config, tables, slot);
                    let mut ledger = Ledger::new(&input.state, &input.config);
                    let units = relationships::field(
                        &input.config,
                        comptime!(CommercialAccount::BrokerageUnits),
                    );
                    let revenue = relationships::field(
                        &input.config,
                        comptime!(CommercialAccount::Commission),
                    );
                    let used = ledger.value_at(units, actor);
                    let open = max(native(ledger.value(Field::RetailOpen, actor)), 1);
                    let used_units = min(native(used), open);
                    let pressure = if used_units <= u64::MAX / (PRESSURE_SCALE as u64) {
                        u32::cast_from(used_units * (PRESSURE_SCALE as u64) / open)
                    } else {
                        u32::cast_from(used_units / (open / (PRESSURE_SCALE as u64)))
                    };
                    relationships::adjust_rate(
                        tables,
                        &ledger,
                        actor,
                        min(pressure, PRESSURE_SCALE),
                        used,
                    );
                    ledger.set_at(units, actor, zero());
                    ledger.set_at(revenue, actor, zero());
                }
            }
        }
    }
}

fn broker_rows(simulation: &Simulation) -> anyhow::Result<Vec<u32>> {
    let config = &simulation.economy.config;
    let rows = BrokerTable::of(config).rows();
    match rows.len() {
        0 => Ok(Vec::new()),
        len => simulation
            .device
            .read_range(&config.broker_table, rows.start, len),
    }
}

pub(in crate::simulation) fn allocation_results(
    simulation: &Simulation,
) -> anyhow::Result<Vec<u32>> {
    let config = &simulation.economy.config;
    let firms = (config.actors - config.first_firm) as usize;
    let encoded = simulation.device.read_range(
        &config.price_table,
        PriceTable::of(config).first_row(),
        firms.next_multiple_of(FIRM_LANES) * FirmRow::WORDS,
    )?;
    let brokers = broker_rows(simulation)?;
    Ok((0..firms)
        .flat_map(|slot| (0..FirmRow::WORDS).map(move |field| firm_word(slot, field)))
        .map(|index| encoded[index])
        .chain(
            bytemuck::cast_slice::<u32, BrokerRow>(&brokers)
                .iter()
                .flat_map(|row| {
                    [
                        row.field(BrokerField::Reserved),
                        row.field(BrokerField::ReservedOrders),
                    ]
                }),
        )
        .collect())
}

struct ExchangeWords {
    words: Vec<u32>,
}

impl ExchangeWords {
    const FIRST: Counter = Counter::Discoveries;

    fn read(simulation: &Simulation) -> anyhow::Result<Self> {
        let config = &simulation.economy.config;
        let firms = (config.actors - config.first_firm) as usize;
        let words = simulation.device.read_range(
            &config.price_table,
            PriceTable::of(config).counter(Self::FIRST),
            HEADER - Self::FIRST as usize + firms.next_multiple_of(FIRM_LANES) * FirmRow::WORDS,
        )?;
        Ok(Self { words })
    }

    fn counter(&self, counter: Counter) -> u32 {
        self.words[counter as usize - Self::FIRST as usize]
    }

    fn cell(&self, slot: usize, column: Column) -> u32 {
        self.words[HEADER - Self::FIRST as usize + firm_word(slot, column as usize)]
    }
}

#[derive(Clone, Copy, Default)]
struct DecisionTally {
    orders: u64,
    authorized: u64,
    filled: u64,
}

const RELEASES: [Column; 3] = [
    Column::EarlyRelease,
    Column::FreshRelease,
    Column::HeldRelease,
];

#[derive(Default)]
struct FirmTally {
    settled: u64,
    known: u64,
    listings: u64,
    settled_listings: u64,
    releases: [u64; 3],
    decisions: [DecisionTally; 32],
    rejected_orders: u64,
    partial_orders: u64,
}

impl FirmTally {
    fn record(mut self, cell: impl Fn(Column) -> u32) -> Self {
        let outcome = SettlementOutcome::lenient(cell(Column::Settled));
        let inspected = u64::from(cell(Column::ListingsEvaluated));
        self.releases =
            std::array::from_fn(|index| self.releases[index] + u64::from(cell(RELEASES[index])));
        if let Some(index) = cell(Column::SellerDecision).checked_sub(SELLER_DECIDED) {
            let authorized = cell(Column::AuthorizedUnits);
            let filled = match outcome {
                SettlementOutcome::Unsettled => 0,
                SettlementOutcome::Discovered | SettlementOutcome::Known => {
                    cell(Column::QuantityLow)
                }
            };
            let bucket = &mut self.decisions[index as usize];
            bucket.orders += 1;
            bucket.authorized += u64::from(authorized);
            bucket.filled += u64::from(filled);
            self.rejected_orders += u64::from(filled == 0);
            self.partial_orders += u64::from(filled > 0 && filled < authorized);
        }
        self.listings += inspected;
        match outcome {
            SettlementOutcome::Unsettled => (),
            SettlementOutcome::Discovered | SettlementOutcome::Known => {
                self.settled += 1;
                self.known += u64::from(outcome == SettlementOutcome::Known);
                self.settled_listings += inspected;
            }
        }
        self
    }

    fn affected(&self, mask: usize) -> u64 {
        self.decisions
            .iter()
            .enumerate()
            .filter(|(reasons, _)| reasons & mask != 0)
            .map(|(_, decision)| decision.orders)
            .sum()
    }
}

#[derive(Default)]
struct BrokerTally {
    rebuilt: u64,
    initial_sizes: Vec<u32>,
    requests: Vec<u32>,
    retry_groups: u64,
    large_retry_groups: u64,
    large_retry_requests: u64,
    max_retry_group: u32,
    reserved: u64,
    filled: u64,
    customers: u64,
}

impl BrokerTally {
    fn record(mut self, row: &BrokerRow) -> Self {
        let initial = row.field(BrokerField::InitialRequests);
        let retry = row.field(BrokerField::RequestCount);
        let large = retry >= LARGE_RETRY_GROUP;
        self.rebuilt += u64::from(row.field(BrokerField::RebuiltPasses));
        self.initial_sizes.extend((initial > 0).then_some(initial));
        self.retry_groups += u64::from(retry > 0);
        self.max_retry_group = self.max_retry_group.max(retry);
        self.large_retry_groups += u64::from(large);
        self.large_retry_requests += u64::from(large) * u64::from(retry);
        let count = initial + retry;
        self.requests.extend((count > 0).then_some(count));
        self.reserved += u64::from(row.field(BrokerField::Reserved));
        self.filled += u64::from(row.field(BrokerField::SettledUnits));
        self.customers += u64::from(row.field(BrokerField::Customers));
        self
    }
}

const LARGE_RETRY_GROUP: u32 = 256;

struct CommercialReport {
    market: crate::domain::Market,
    round: usize,
    brokers: usize,
    discoveries: u32,
    retries: u32,
    retry_requests: u32,
    seller_retry_buyers: u32,
    firms: FirmTally,
    rows: BrokerTally,
}

impl std::fmt::Display for CommercialReport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let firms = &self.firms;
        let rows = &self.rows;
        let mut requests = rows.requests.clone();
        requests.sort_unstable();
        let median = requests.get(requests.len() / 2).copied().unwrap_or(0);
        let max = requests.last().copied().unwrap_or(0);
        let total: u64 = requests.iter().map(|&count| u64::from(count)).sum();
        let [early_release, fresh_release, held_release] = firms.releases;
        let publish_release = fresh_release + held_release;
        let gross_allocated = rows.reserved + early_release + publish_release;
        let authorized_orders: u64 = firms.decisions.iter().map(|d| d.orders).sum();
        let authorized_units: u64 = firms.decisions.iter().map(|d| d.authorized).sum();
        let rejected_units =
            authorized_units - firms.decisions.iter().map(|d| d.filled).sum::<u64>();
        let inventory = firms.affected(SellerConstraint::Inventory.mask());
        let freight_rejections = firms.affected(SellerConstraint::FreightFunds.mask());
        let handling = firms.affected(SellerConstraint::Handling.mask());
        let displaced = firms.affected(SellerConstraint::Brokerage.mask());
        let protected = firms.affected(SellerConstraint::ProtectedStock.mask());
        let stock_rejections = firms.affected(!SellerConstraint::FreightFunds.mask());
        let initial_groups = rows.initial_sizes.len();
        let max_initial_group = rows.initial_sizes.iter().copied().max().unwrap_or(0);
        let initial_gt32 = rows.initial_sizes.iter().filter(|&&n| n > 32).count();
        write!(
            formatter,
            "COMMERCIAL {market:?} {round} known={known} settled={settled} referral_passes={referral_passes} referral_rebuilds={rebuilt} discovery={discovery} retries={retries} listings={listings} settled_listings={settled_listings} retry_groups={retry_groups} max_retry_group={max_retry_group} retry_groups_ge256={large_retry_groups} retry_requests_ge256={large_retry_requests} retry_requests={retry_requests} requesting_brokers={requesting_brokers} requests={total} median_requests={median} max_requests={max} reserved={reserved} filled={filled} brokered_orders={customers} seller_authorized_orders={authorized_orders} seller_authorized_units={authorized_units} seller_rejected_orders={rejected_orders} seller_rejected_units={rejected_units} seller_partial_orders={partial_orders} seller_retry_buyers={seller_retry_buyers} physical_shortfalls={inventory} handling_shortfalls={handling} brokerage_displacements={displaced} protected_stock_shortfalls={protected} initial_groups={initial_groups} max_initial_group={max_initial_group} initial_groups_gt32={initial_gt32} stock_rejections={stock_rejections} freight_funds_rejections={freight_rejections} gross_allocated_units={gross_allocated} early_released_units={early_release} publish_released_units={publish_release} fresh_released_units={fresh_release} held_released_units={held_release}",
            market = self.market,
            round = self.round,
            known = firms.known,
            settled = firms.settled,
            referral_passes = self.brokers * 3,
            rebuilt = rows.rebuilt,
            discovery = self.discoveries,
            retries = self.retries,
            listings = firms.listings,
            settled_listings = firms.settled_listings,
            retry_groups = rows.retry_groups,
            max_retry_group = rows.max_retry_group,
            large_retry_groups = rows.large_retry_groups,
            large_retry_requests = rows.large_retry_requests,
            retry_requests = self.retry_requests,
            requesting_brokers = requests.len(),
            reserved = rows.reserved,
            filled = rows.filled,
            customers = rows.customers,
            rejected_orders = firms.rejected_orders,
            partial_orders = firms.partial_orders,
            seller_retry_buyers = self.seller_retry_buyers,
        )
    }
}

pub(in crate::simulation) fn report(
    simulation: &Simulation,
    market: crate::domain::Market,
    round: usize,
) -> anyhow::Result<()> {
    let config = &simulation.economy.config;
    let firms = (config.actors - config.first_firm) as usize;
    let words = ExchangeWords::read(simulation)?;
    let brokers = broker_rows(simulation)?;
    eprintln!(
        "{}",
        CommercialReport {
            market,
            round,
            brokers: config.broker_directory.actors.len(),
            discoveries: words.counter(Counter::Discoveries),
            retries: words.counter(Counter::Retries),
            retry_requests: words.counter(Counter::RetryRequests),
            seller_retry_buyers: words.counter(Counter::SellerRetries),
            firms: (0..firms).fold(FirmTally::default(), |tally, slot| {
                tally.record(|column| words.cell(slot, column))
            }),
            rows: bytemuck::cast_slice::<u32, BrokerRow>(&brokers)
                .iter()
                .fold(BrokerTally::default(), |tally, row| tally.record(row)),
        }
    );
    Ok(())
}
