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
use crate::simulation::capabilities::PlaneWidth;
use crate::simulation::{Simulation, storage::flags::FAULT_WORD};

const REGIONS: usize = crate::domain::wholesale::REGIONS;
const LISTINGS: usize = 8;
const MARKET_GOOD: usize = 0;
const DISCOVERY_COUNT: usize = 1;
const RETRY_COUNT: usize = DISCOVERY_COUNT + 1;
const RETRY_REQUESTS: usize = RETRY_COUNT + 1;
const RETRY_BROKERS: usize = RETRY_REQUESTS + 1;
const INITIAL_COUNT: usize = RETRY_BROKERS + 1;
const INITIAL_REQUESTS: usize = INITIAL_COUNT + 1;
const INITIAL_BROKERS: usize = INITIAL_REQUESTS + 1;
const SELLER_RETRIES: usize = INITIAL_BROKERS + 1;
const SELLER_SOURCE: usize = SELLER_RETRIES + 1;
const HEADER: usize = SELLER_SOURCE + 1;

mod allocation;
pub(in crate::simulation::economy) mod congestion;
mod directory;
mod geography;
#[cfg(test)]
mod tests;
pub(in crate::simulation) use allocation::BrokerOrders;
pub(in crate::simulation) use directory::{BrokerDirectory, broker_map_words};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Column {
    TopologyDirty,
    Venue,
    Seller,
    Parent,
    ParentSecond,
    ParentThird,
    Ask,
    Rate,
    QuantityLow,
    QuantityHigh,
    UnitScore,
    Risk,
    Proven,
    ChargeLow,
    ChargeHigh,
    Matched,
    DirectSeller,
    DirectQuantityLow,
    DirectQuantityHigh,
    DirectScoreLow,
    DirectScoreHigh,
    DirectReliable,
    DiscoveryPlan,
    PriceTarget,
    PriceTargetHigh,
    KnownVenue,
    ListingsEvaluated,
    Settled,
    FallbackLow,
    FallbackHigh,
    SellerDecision,
    AuthorizedUnits,
    Shortfall,
    ShortfallLow,
    ShortfallHigh,
    FailedSeller,
    Administration,
    SupplierRisk,
    HouseholdRisk,
    HouseholdPeer,
    LiveAsk,
    LiveStockLow,
    LiveStockHigh,
    LiveFlags,
    EarlyRelease,
    FreshRelease,
    HeldRelease,
    RequestNext,
    Ordinal,
    RequestQuantity,
}

#[derive(Clone, Copy)]
enum BrokerField {
    Capacity,
    QuotedUnits,
    RequestCount,
    RequestHead,
    Reserved,
    SettledUnits,
    Customers,
    CreditLow,
    CreditHigh,
    InitialRequests,
    SettledBefore,
    PriorOrders,
    ReservedOrders,
    LaborMinutes,
    Output,
    RetryStart,
    Listings,
    RebuiltPasses,
    LocalDirty,
    FirstDirty,
    SecondDirty,
    EligibleListings,
}

const FIRM_LANES: usize = 32;
const FIRM_HEADER: usize = Column::RequestQuantity as usize + 1;
const HELD: usize = FIRM_HEADER + MASKS;
const OFFER_WORDS: usize = Column::ChargeHigh as usize + 1 - Column::Venue as usize;
const FIRM_WORDS: usize = HELD + OFFER_WORDS;
const BROKER_HEADER: usize = BrokerField::EligibleListings as usize + 1;
const MASKS: usize = 2 * Good::COUNT;
const ZONE_WORDS: usize = 3;
const CUSTOMER_SHARDS: usize = 4;
const QUOTE_START: usize = BROKER_HEADER + ZONE_WORDS * CUSTOMER_ZONES * CUSTOMER_SHARDS;
const QUOTE_WORDS: usize = 3;
const LIVE_WORDS: usize = QUOTE_START + LISTINGS * QUOTE_WORDS;
const BROKER_WORDS: usize = LIVE_WORDS + Good::COUNT * CACHE_WORDS;

pub(in crate::simulation) fn words(
    networks: CommercialNetworks,
    firms: usize,
    households: usize,
) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        _ => {
            HEADER
                + (FIRM_WORDS + 1) * firms.next_multiple_of(256)
                + firms.next_multiple_of(256) / 32
                + households
        }
    }
}

#[cube]
fn base(config: &EconomyConfig) -> usize {
    let firms = config.actors - config.first_firm;
    comptime!(crate::domain::wholesale::TRIP_FARES + 1 + REGIONS * REGIONS)
        + config.search_radius as usize
        + (ceildiv(firms, 256) * 256) as usize * comptime!(crate::domain::wholesale::QUOTE_WORDS)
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
fn firm_word(slot: usize, field: usize) -> usize {
    slot / FIRM_LANES * (FIRM_WORDS * FIRM_LANES) + field * FIRM_LANES + slot % FIRM_LANES
}

#[cube]
fn firm_field(config: &EconomyConfig, firm: u32, field: usize) -> usize {
    base(config) + comptime!(HEADER) + firm_word((firm - config.first_firm) as usize, field)
}

#[cube]
fn queue(config: &EconomyConfig) -> usize {
    base(config)
        + comptime!(HEADER)
        + ceildiv(config.actors - config.first_firm, 256) as usize * comptime!(256 * FIRM_WORDS)
}

#[cube]
fn request_mask(config: &EconomyConfig) -> usize {
    queue(config) + (ceildiv(config.actors - config.first_firm, 256) * 256) as usize
}

#[cube]
fn directory_base(config: &EconomyConfig) -> usize {
    broker_map_words((config.actors - config.first_firm) as usize) + comptime!(REGIONS + 1)
}

#[cube]
fn broker_slot(config: &EconomyConfig, actor: u32) -> u32 {
    config.commercial().brokers[actor as usize - config.first_firm as usize].load()
}

#[cube]
fn broker_at(config: &EconomyConfig, slot: u32) -> u32 {
    config.commercial().brokers[directory_base(config) + slot as usize].load()
}

#[cube]
fn active_brokers(config: &EconomyConfig) -> usize {
    directory_base(config) + config.brokers as usize
}

#[cube]
fn broker_row(config: &EconomyConfig, actor: u32) -> usize {
    directory::masks(config)
        + config.brokers as usize
        + broker_slot(config, actor) as usize * comptime!(LIVE_WORDS)
}

#[cube]
fn broker_field(config: &EconomyConfig, actor: u32, #[comptime] field: BrokerField) -> usize {
    broker_row(config, actor) + comptime!(field as usize)
}

#[cube]
fn broker_value(config: &EconomyConfig, actor: u32, #[comptime] field: BrokerField) -> u32 {
    config.commercial().brokers[broker_field(config, actor, comptime!(field))].load()
}

#[cube]
fn read(config: &EconomyConfig, firm: u32, #[comptime] column: Column) -> u32 {
    config.price_table[firm_field(config, firm, comptime!(column as usize))].load()
}

#[cube]
fn write(config: &EconomyConfig, firm: u32, value: u32, #[comptime] column: Column) {
    config.price_table[firm_field(config, firm, comptime!(column as usize))].store(value);
}

#[cube]
fn quantity(config: &EconomyConfig, firm: u32) -> Ticks {
    ticks(
        read(config, firm, comptime!(Column::QuantityLow)),
        read(config, firm, comptime!(Column::QuantityHigh)),
    )
}

#[cube]
fn set_quantity(config: &EconomyConfig, firm: u32, amount: Ticks) {
    write(
        config,
        firm,
        amount.extract(LOW_WORD),
        comptime!(Column::QuantityLow),
    );
    write(
        config,
        firm,
        amount.extract(HIGH_WORD),
        comptime!(Column::QuantityHigh),
    );
}

#[cube]
fn active_good(config: &EconomyConfig, good: u32) -> bool {
    config.price_table[base(config) + comptime!(MARKET_GOOD)].load() == good
}

#[cube]
fn operating(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger.number(Field::EnterpriseStatus, firm) == comptime!(EnterpriseState::Operating as u32)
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
    fn load(config: &EconomyConfig, broker: u32) -> Self {
        BrokerLabor {
            capacity: broker_value(config, broker, comptime!(BrokerField::Capacity)),
            prior_orders: broker_value(config, broker, comptime!(BrokerField::PriorOrders)),
            minutes: max(
                broker_value(config, broker, comptime!(BrokerField::LaborMinutes)),
                1,
            ),
            output: broker_value(config, broker, comptime!(BrokerField::Output)),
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
pub(super) fn reset(input: &mut SearchInput) {
    let slot = grid_position();
    let config = &input.config;
    let firm = config.first_firm + slot as u32;
    if slot < ceildiv(config.brokers, 32) as usize {
        config.commercial().brokers[active_brokers(config) + slot].store(0);
    }
    if slot < ceildiv(config.actors - config.first_firm, 32) as usize {
        config.price_table[request_mask(config) + slot].store(0);
    }
    if slot == 0 {
        for field in comptime!([
            INITIAL_COUNT,
            INITIAL_REQUESTS,
            INITIAL_BROKERS,
            SELLER_RETRIES
        ]) {
            config.price_table[base(config) + field].store(0);
        }
        config.price_table[base(config) + comptime!(RETRY_REQUESTS)].store(0);
        config.price_table[base(config) + comptime!(RETRY_BROKERS)].store(0);
        config.price_table[base(config) + comptime!(RETRY_COUNT)].store(0);
        config.price_table[base(config) + comptime!(DISCOVERY_COUNT)].store(0);
        config.price_table[base(config) + comptime!(MARKET_GOOD)]
            .store(input.parameters.traded_good());
    }
    let good = input.parameters.traded_good();
    if slot < config.first_firm as usize && congestion::household_good(good) {
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        congestion::refresh_household(&economy, &input.parameters, slot as u32);
    }
    if firm < config.actors {
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        congestion::refresh(&economy, &input.parameters, firm);
        config.price_table[firm_field(config, firm, comptime!(HELD))].store(NO_ACTOR);
        write(config, firm, u32::MAX, comptime!(Column::Venue));
        write(config, firm, u32::MAX, comptime!(Column::Matched));
        write(config, firm, u32::MAX, comptime!(Column::DirectSeller));
        write(config, firm, u32::MAX, comptime!(Column::DirectScoreLow));
        write(config, firm, u32::MAX, comptime!(Column::DirectScoreHigh));
        write(config, firm, u32::MAX, comptime!(Column::KnownVenue));
        write(config, firm, u32::MAX, comptime!(Column::DiscoveryPlan));
        write(config, firm, 0, comptime!(Column::Shortfall));
        if input.parameters.matching_round == 0 {
            write(config, firm, NO_ACTOR, comptime!(Column::FailedSeller));
        }
        if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
            write(config, firm, 0, comptime!(Column::ListingsEvaluated));
            write(config, firm, 0, comptime!(Column::Settled));
            write(config, firm, 0, comptime!(Column::SellerDecision));
            write(config, firm, 0, comptime!(Column::Administration));
            write(config, firm, 0, comptime!(Column::EarlyRelease));
            write(config, firm, 0, comptime!(Column::FreshRelease));
            write(config, firm, 0, comptime!(Column::HeldRelease));
        }
    }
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
            first: u32::MAX,
            second: u32::MAX,
            third: u32::MAX,
        }
    }

    fn includes(&self, broker: u32) -> bool {
        self.first == broker || self.second == broker || self.third == broker
    }

    fn record(&self, config: &EconomyConfig, buyer: u32) {
        write(config, buyer, self.first, comptime!(Column::Parent));
        write(config, buyer, self.second, comptime!(Column::ParentSecond));
        write(config, buyer, self.third, comptime!(Column::ParentThird));
    }

    fn distribute(
        config: &EconomyConfig,
        buyer: u32,
        gross: Ticks,
        control: &[Atomic<u32>],
    ) -> Ticks {
        let first = read(config, buyer, comptime!(Column::Parent));
        let second = read(config, buyer, comptime!(Column::ParentSecond));
        let third = read(config, buyer, comptime!(Column::ParentThird));
        let access = select(first < config.actors, divide_fixed(gross, 4u32), zero());
        if first < config.actors {
            let onward = select(second < config.actors, divide_fixed(access, 4u32), zero());
            credit(config, first, minus(access, onward), control);
            if second < config.actors {
                let final_fee = select(third < config.actors, divide_fixed(onward, 4u32), zero());
                credit(config, second, minus(onward, final_fee), control);
                if third < config.actors {
                    credit(config, third, final_fee, control);
                }
            }
        }
        minus(gross, access)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Propagation {
    First,
    Second,
    Third,
}

#[derive(CubeType)]
struct RouteBook {
    start: usize,
    stride: usize,
}

#[cube]
impl RouteBook {
    fn new(config: &EconomyConfig, broker: u32, good: u32) -> Self {
        let stride = config.brokers as usize;
        let start = directory::masks(config)
            + stride
            + stride * (comptime!(LIVE_WORDS) + (good - 1) as usize * comptime!(CACHE_WORDS))
            + broker_slot(config, broker) as usize;
        RouteBook { start, stride }
    }

    fn at(&self, field: usize) -> usize {
        self.start + self.stride * field
    }
}

#[cube]
fn changed(config: &EconomyConfig, at: usize, value: u32) -> bool {
    let differs = config.commercial().brokers[at].load() != value;
    if differs {
        config.commercial().brokers[at].store(value);
    }
    differs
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
    fn at(config: &EconomyConfig, broker: u32, good: u32, slot: u32) -> Self {
        let book = RouteBook::new(config, broker, good);
        let start = slot as usize * comptime!(LISTING_WORDS);
        Listing {
            seller: config.commercial().brokers[book.at(start)].load(),
            referral: Referral {
                first: config.commercial().brokers[book.at(start + 1)].load(),
                second: config.commercial().brokers[book.at(start + 2)].load(),
                third: config.commercial().brokers[book.at(start + 3)].load(),
            },
            ask: 0,
            proven: config.commercial().brokers[book.at(start + 4)].load(),
            stock: zero(),
        }
    }

    fn store(&self, config: &EconomyConfig, broker: u32, good: u32, slot: u32) {
        let book = RouteBook::new(config, broker, good);
        let start = slot as usize * comptime!(LISTING_WORDS);
        config.commercial().brokers[book.at(start)].store(self.seller);
        config.commercial().brokers[book.at(start + 4)].store(self.proven);
        config.commercial().brokers[book.at(start + 1)].store(self.referral.first);
        config.commercial().brokers[book.at(start + 2)].store(self.referral.second);
        config.commercial().brokers[book.at(start + 3)].store(self.referral.third);
    }

    fn resolve(&mut self, economy: &EconomyView<'_>, good: u32) {
        let supply = congestion::supply(economy, self.seller, good);
        self.ask = supply.quote;
        self.stock = select(supply.offered, supply.available, zero());
    }

    fn publish_terms(&self, config: &EconomyConfig, row: usize, slot: u32) {
        let at = row + comptime!(QUOTE_START) + slot as usize * comptime!(QUOTE_WORDS);
        let terms = &config.commercial().brokers;
        terms[at].store(self.ask);
        terms[at + 1].store(self.stock.extract(LOW_WORD));
        terms[at + 2].store(self.stock.extract(HIGH_WORD));
    }

    fn quoted(config: &EconomyConfig, book: &RouteBook, row: usize, slot: u32) -> Self {
        let at = row + comptime!(QUOTE_START) + slot as usize * comptime!(QUOTE_WORDS);
        let terms = &config.commercial().brokers;
        Listing {
            seller: terms[book.at(slot as usize * comptime!(LISTING_WORDS))].load(),
            ask: terms[at].load(),
            stock: ticks(terms[at + 1].load(), terms[at + 2].load()),
            referral: Referral::direct(),
            proven: 0,
        }
    }

    fn precedes(&self, cost: u64, other: &Listing, other_cost: u64) -> bool {
        let route =
            (u64::cast_from(self.referral.first) << 32) | u64::cast_from(self.referral.second);
        let alternative =
            (u64::cast_from(other.referral.first) << 32) | u64::cast_from(other.referral.second);
        let earlier = route < alternative
            || (route == alternative && self.referral.third < other.referral.third);
        let preferred = self.seller < other.seller || (self.seller == other.seller && earlier);
        cost < other_cost || (cost == other_cost && preferred)
    }

    fn forwarding_cost(
        &self,
        economy: &EconomyView<'_>,
        broker: u32,
        spare: Ticks,
        income: Ticks,
    ) -> u64 {
        let config = economy.ledger.config;
        let zones = broker_row(config, broker) + comptime!(BROKER_HEADER);
        let mut costs = Array::<u64>::new(comptime!(CUSTOMER_ZONES));
        let mut weights = Array::<u64>::new(comptime!(CUSTOMER_ZONES));
        let mut demand = 0u64;
        let mut greatest = 0u64;
        for zone in 0..comptime!(CUSTOMER_ZONES) {
            let at = zones + comptime!(ZONE_WORDS) * zone;
            let weight = native(ticks(
                config.commercial().brokers[at].load(),
                config.commercial().brokers[at + 1].load(),
            ));
            let mut cost = 0u64;
            if weight > 0 {
                let buyer = config.commercial().brokers[at + 2].load();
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
        economy: &EconomyView<'_>,
        control: &[Atomic<u32>],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        trip: u32,
        total: Ticks,
        rate: u32,
    ) -> Candidate {
        let request = OfferRequest {
            buyer: buyer.id,
            seller: self.seller,
            trip,
            buyer_access: buyer.access,
            demand: BuyerDemand {
                wanted: buyer.demand.wanted,
                purchasing_power: buyer.demand.purchasing_power,
            },
        };
        let mut offer = Candidate::empty();
        if candidates::input_counterparty(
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
pub(super) fn record_slots(config: &EconomyConfig, buyer: u32, key: u32) -> u32 {
    if read(config, buyer, comptime!(Column::TopologyDirty)) == 0 {
        topology(config, buyer, key)
    } else {
        u32::new(u32::MAX as i64)
    }
}

#[cube]
pub(super) fn invalidate_topology(config: &EconomyConfig, actor: u32) {
    write(config, actor, 1, comptime!(Column::TopologyDirty));
}

#[cube]
fn refresh_topology(config: &EconomyConfig, broker: u32) {
    use crate::domain::commerce::{PORTFOLIO_HEADER, RELATIONSHIP_WORDS};
    let dirty = firm_field(config, broker, comptime!(Column::TopologyDirty as usize));
    if config.price_table[dirty].exchange(0) != 0 {
        let masks = firm_field(config, broker, comptime!(FIRM_HEADER));
        for key in 0..comptime!(MASKS) {
            config.price_table[masks + key * comptime!(FIRM_LANES)].store(0);
        }
        let start = relationships::portfolio(config, broker) + comptime!(PORTFOLIO_HEADER);
        for slot in 0..comptime!(PORTFOLIO_SLOTS) {
            let key =
                config.commercial().portfolios[start + slot * comptime!(RELATIONSHIP_WORDS)].load();
            if key > 0 && key <= comptime!(MASKS as u32) {
                config.price_table[masks + (key as usize - 1) * comptime!(FIRM_LANES)]
                    .fetch_or(1u32 << slot as u32);
            }
        }
    }
}

#[cube]
fn topology(config: &EconomyConfig, broker: u32, code: u32) -> u32 {
    config.price_table[firm_field(config, broker, comptime!(FIRM_HEADER) + code as usize - 1)]
        .load()
}

pub(in crate::simulation) fn restore_topology(simulation: &Simulation) {
    let count = (simulation.config.actors - simulation.config.first_firm) as usize;
    if count > 0 {
        invalidate_portfolios::launch(
            &simulation.device.client,
            simulation.device.count(count),
            CubeDim::new_1d(simulation.device.workgroup),
            simulation.config.commercial_launch(),
        );
    }
}

#[cube(launch)]
fn invalidate_portfolios(config: EconomyConfig) {
    let slot = grid_position() as u32;
    if slot < config.actors - config.first_firm {
        let actor = config.first_firm + slot;
        invalidate_topology(&config, actor);
        if broker_slot(&config, actor) < config.brokers {
            for good in 1u32..comptime!(Good::COUNT as u32 + 1) {
                config.commercial().brokers
                    [RouteBook::new(&config, actor, good).at(comptime!(DEPENDENCIES))]
                .store(0);
            }
        }
    }
}

#[cube]
pub(super) fn list(input: &mut SearchInput) {
    let config = &input.config;
    let slot = grid_position() as u32;
    if slot < config.brokers {
        let broker = broker_at(config, slot);
        refresh_topology(config, broker);
        for field in 0..comptime!(BROKER_HEADER) {
            config.commercial().brokers[broker_row(config, broker) + field].store(0);
        }
        config.commercial().brokers
            [broker_field(config, broker, comptime!(BrokerField::RequestHead))]
        .store(NO_ACTOR);
        if input.parameters.matching_round == 0 {
            for zone in 0..comptime!(CUSTOMER_ZONES * CUSTOMER_SHARDS) {
                let at = broker_row(config, broker)
                    + comptime!(BROKER_HEADER)
                    + comptime!(ZONE_WORDS) * zone;
                config.commercial().brokers[at].store(0);
                config.commercial().brokers[at + 1].store(0);
                config.commercial().brokers[at + 2].store(u32::MAX);
            }
        }
        let good = input.parameters.traded_good();
        let book = RouteBook::new(config, broker, good);
        let deps = comptime!(DEPENDENCIES);
        let cold = changed(config, book.at(deps), broker + 1);
        let mut dirty = cold;
        let mut count = 0u32;
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        let ledger = &economy.ledger;
        if pricing::distributor(ledger, broker) && operating(ledger, broker) {
            let row = broker_row(config, broker);
            let settled =
                config.commercial().portfolios[relationships::portfolio(config, broker) + 2].load();
            config.commercial().brokers[row + comptime!(BrokerField::SettledBefore as usize)]
                .store(settled);
            config.commercial().brokers[row + comptime!(BrokerField::PriorOrders as usize)]
                .store(settled);
            config.commercial().brokers[row + comptime!(BrokerField::LaborMinutes as usize)]
                .store(ledger.number(Field::BasicLaborMinutes, broker));
            config.commercial().brokers[row + comptime!(BrokerField::Output as usize)]
                .store(ledger.number(Field::BasicOutputTicks, broker));
            let opening =
                minimum(capacity(ledger, broker), ticks(u32::MAX - 1, 0)).extract(LOW_WORD);
            config.commercial().brokers[row + comptime!(BrokerField::Capacity as usize)]
                .store(opening);
            let labor = BrokerLabor::load(config, broker);
            let quoted = match comptime!(config.commercial_networks) {
                CommercialNetworks::Information => u32::new(comptime!(i64::from(u32::MAX - 1))),
                _ => labor.grant(0, 0, opening),
            };
            let desk_open =
                comptime!(config.commercial_networks == CommercialNetworks::Information)
                    || relationships::open_desk(config, broker, input.parameters.day);
            let quoted = select(desk_open, quoted, 0);
            config.commercial().brokers[row + comptime!(BrokerField::QuotedUnits as usize)]
                .store(quoted);
            let spare = ticks(quoted, 0);
            if !equal(spare, zero()) {
                let good = input.parameters.traded_good();
                let own = congestion::supply(&economy, broker, good);
                let cost = ledger.number_at(
                    pricing::cost_field(config, economy.actors.kind(broker).output(), good),
                    broker,
                );
                let basis = select(cost > 0, cost, config.opening_price(good - 1));
                let margin = own.quote - min(own.quote, basis);
                let rate = relationships::commission_rate(config, broker);
                let freight_epoch =
                    select(config.railway.has_routes(), input.parameters.day + 1, 0);
                let mut values = Array::<u32>::new(10usize);
                values[0usize] = quoted;
                values[1usize] = margin;
                values[2usize] = own.available.extract(LOW_WORD);
                values[3usize] = own.available.extract(HIGH_WORD);
                values[4usize] = rate;
                values[5usize] = labor.administration(labor.prior_orders, 1) as u32;
                values[6usize] = economy.actors.x(broker);
                values[7usize] = economy.actors.y(broker);
                values[8usize] = freight_epoch;
                values[9usize] = config.shipment_speed;
                for i in 0..10usize {
                    let modified = changed(config, book.at(deps + 1 + i), values[i]);
                    dirty |= modified;
                }
                let mut mask = topology(config, broker, good);
                while mask != 0 {
                    let slot = mask.trailing_zeros();
                    mask &= mask - 1;
                    let relationship =
                        Relationship::at(config, broker, input.parameters.day, slot, good);
                    let seller = relationship.peer;
                    if relationship.code == good
                        && count < comptime!(DIRECT_LISTINGS as u32)
                        && (seller < config.first_firm || operating(ledger, seller))
                    {
                        let supply = congestion::supply(&economy, seller, good);
                        let volume = minimum(spare, supply.available);
                        let revenue = commission(supply.quote, volume, rate);
                        if supply.offered
                            && (comptime!(
                                config.commercial_networks == CommercialNetworks::Information
                            ) || labor.prefers_service(own.available, margin, volume, revenue))
                        {
                            let next = Listing {
                                seller,
                                referral: Referral::direct(),
                                ask: supply.quote,
                                stock: supply.available,
                                proven: min(
                                    native(congestion::expected(
                                        ratio_fixed(
                                            relationship.volume,
                                            relationships::fulfillment_age(
                                                config,
                                                broker,
                                                seller,
                                                good,
                                                input.parameters.day,
                                            ),
                                            comptime!(crate::domain::commerce::RECOVERY_DAYS),
                                        )
                                        .value,
                                        congestion::risk(config, broker, seller),
                                    )),
                                    u64::cast_from(u32::MAX),
                                ) as u32,
                            };
                            let old = Listing::at(config, broker, good, count);
                            let site =
                                comptime!(SITE_DEPS) + comptime!(SUPPLIER_DEPS) * count as usize;
                            let mut attributes = Array::<u32>::new(comptime!(SUPPLIER_DEPS));
                            attributes[0usize] = economy.actors.x(seller);
                            attributes[1usize] = economy.actors.y(seller);
                            attributes[2usize] = supply.quote;
                            attributes[3usize] = supply.available.extract(LOW_WORD);
                            attributes[4usize] = supply.available.extract(HIGH_WORD);
                            attributes[5usize] =
                                economy.ledger.number(Field::EnterpriseModel, seller);
                            let mut terms_changed = false;
                            for i in 0..comptime!(SUPPLIER_DEPS) {
                                let modified = changed(config, book.at(site + i), attributes[i]);
                                terms_changed |= modified;
                            }
                            if cold
                                || old.seller != seller
                                || old.proven != next.proven
                                || terms_changed
                            {
                                next.store(config, broker, good, count);
                                dirty = true;
                            }
                            count += 1;
                        }
                    }
                }
            }
        }
        for slot in count..comptime!(DIRECT_LISTINGS as u32) {
            let removed = changed(
                config,
                book.at(slot as usize * comptime!(LISTING_WORDS)),
                NO_ACTOR,
            );
            dirty |= removed;
        }
        let enabled = broker_value(config, broker, comptime!(BrokerField::QuotedUnits)) > 0;
        let toggled = changed(config, book.at(deps + 11), u32::cast_from(enabled));
        dirty |= toggled;
        let code = relationships::code(good, comptime!(Connection::Broker));
        let mut partners = topology(config, broker, code);
        let mut member = 0usize;
        while partners != 0 && member < 4 {
            let index = partners.trailing_zeros();
            partners &= partners - 1;
            let relation = Relationship::at(config, broker, input.parameters.day, index, good);
            let pos = comptime!(PARTNER_DEPS) + member * 3;
            let peer = changed(
                config,
                book.at(pos),
                select(relation.code == code, relation.peer + 1, 0),
            );
            let low = changed(config, book.at(pos + 1), relation.volume.extract(LOW_WORD));
            let high = changed(config, book.at(pos + 2), relation.volume.extract(HIGH_WORD));
            dirty |= peer || low || high;
            member += 1;
        }
        dirty |= partners != 0;
        for i in member..4usize {
            let removed = changed(config, book.at(comptime!(PARTNER_DEPS) + i * 3), 0);
            dirty |= removed;
        }
        config.commercial().brokers
            [broker_field(config, broker, comptime!(BrokerField::LocalDirty))]
        .store(u32::cast_from(dirty));
        config.commercial().brokers[broker_field(config, broker, comptime!(BrokerField::Listings))]
            .store((1u32 << count) - 1);
    }
}

#[cube]
pub(super) fn list_plane(input: &mut SearchInput) {
    let config = &input.config;
    let slot = grid_position() as u32 / comptime!(PORTFOLIO_SLOTS as u32);
    let lane = UNIT_POS_PLANE;
    if slot < config.brokers {
        let broker = broker_at(config, slot);
        if lane == 0 {
            refresh_topology(config, broker);
        }
        let row = broker_row(config, broker);
        if lane < comptime!(BROKER_HEADER as u32) {
            config.commercial().brokers[row + lane as usize].store(select(
                lane == comptime!(BrokerField::RequestHead as u32),
                NO_ACTOR,
                0,
            ));
        }
        if input.parameters.matching_round == 0
            && lane < comptime!((CUSTOMER_ZONES * CUSTOMER_SHARDS) as u32)
        {
            let at = row + comptime!(BROKER_HEADER) + comptime!(ZONE_WORDS) * lane as usize;
            config.commercial().brokers[at].store(0);
            config.commercial().brokers[at + 1].store(0);
            config.commercial().brokers[at + 2].store(u32::MAX);
        }
        sync_plane_storage();
        let good = input.parameters.traded_good();
        let book = RouteBook::new(config, broker, good);
        let deps = comptime!(DEPENDENCIES);
        let mut first = false;
        if lane == 0 {
            first = changed(config, book.at(deps), broker + 1);
        }
        let cold = plane_any(first);
        let mut dirty = cold;
        let mut count = 0u32;
        let mut quoted_units = 0u32;
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        let ledger = &economy.ledger;
        if pricing::distributor(ledger, broker) && operating(ledger, broker) {
            let settled =
                config.commercial().portfolios[relationships::portfolio(config, broker) + 2].load();
            let minutes = ledger.number(Field::BasicLaborMinutes, broker);
            let produced = ledger.number(Field::BasicOutputTicks, broker);
            let opening =
                minimum(capacity(ledger, broker), ticks(u32::MAX - 1, 0)).extract(LOW_WORD);
            if lane == 0 {
                config.commercial().brokers[row + comptime!(BrokerField::SettledBefore as usize)]
                    .store(settled);
                config.commercial().brokers[row + comptime!(BrokerField::PriorOrders as usize)]
                    .store(settled);
                config.commercial().brokers[row + comptime!(BrokerField::LaborMinutes as usize)]
                    .store(minutes);
                config.commercial().brokers[row + comptime!(BrokerField::Output as usize)]
                    .store(produced);
                config.commercial().brokers[row + comptime!(BrokerField::Capacity as usize)]
                    .store(opening);
            }
            let labor = BrokerLabor {
                capacity: opening,
                prior_orders: settled,
                minutes: max(minutes, 1),
                output: produced,
            };
            let quoted = match comptime!(config.commercial_networks) {
                CommercialNetworks::Information => u32::new(comptime!(i64::from(u32::MAX - 1))),
                _ => labor.grant(0, 0, opening),
            };
            let desk_open =
                comptime!(config.commercial_networks == CommercialNetworks::Information)
                    || relationships::open_desk(config, broker, input.parameters.day);
            let quoted = select(desk_open, quoted, 0);
            if lane == 0 {
                config.commercial().brokers[row + comptime!(BrokerField::QuotedUnits as usize)]
                    .store(quoted);
            }
            quoted_units = quoted;
            let spare = ticks(quoted, 0);
            if !equal(spare, zero()) {
                let own = congestion::supply(&economy, broker, good);
                let cost = ledger.number_at(
                    pricing::cost_field(config, economy.actors.kind(broker).output(), good),
                    broker,
                );
                let basis = select(cost > 0, cost, config.opening_price(good - 1));
                let margin = own.quote - min(own.quote, basis);
                let rate = relationships::commission_rate(config, broker);
                let freight_epoch =
                    select(config.railway.has_routes(), input.parameters.day + 1, 0);
                let mut values = Array::<u32>::new(10usize);
                values[0usize] = quoted;
                values[1usize] = margin;
                values[2usize] = own.available.extract(LOW_WORD);
                values[3usize] = own.available.extract(HIGH_WORD);
                values[4usize] = rate;
                values[5usize] = labor.administration(labor.prior_orders, 1) as u32;
                values[6usize] = economy.actors.x(broker);
                values[7usize] = economy.actors.y(broker);
                values[8usize] = freight_epoch;
                values[9usize] = config.shipment_speed;
                if lane < 10 {
                    let modified = changed(
                        config,
                        book.at(deps + 1 + lane as usize),
                        values[lane as usize],
                    );
                    dirty |= modified;
                }
                let mask = topology(config, broker, good);
                let mut eligible = false;
                let mut seller = u32::new(comptime!(i64::from(NO_ACTOR)));
                let mut ask = 0u32;
                let mut stock = zero();
                let mut volume = zero();
                if (mask >> lane) & 1 != 0 {
                    let relationship =
                        Relationship::at(config, broker, input.parameters.day, lane, good);
                    seller = relationship.peer;
                    volume = relationship.volume;
                    if relationship.code == good
                        && (seller < config.first_firm || operating(ledger, seller))
                    {
                        let supply = congestion::supply(&economy, seller, good);
                        let offered = minimum(spare, supply.available);
                        let revenue = commission(supply.quote, offered, rate);
                        ask = supply.quote;
                        stock = supply.available;
                        eligible = supply.offered
                            && (comptime!(
                                config.commercial_networks == CommercialNetworks::Information
                            ) || labor.prefers_service(
                                own.available,
                                margin,
                                offered,
                                revenue,
                            ));
                    }
                }
                let rank = plane_exclusive_sum(u32::cast_from(eligible));
                count = min(
                    plane_sum(u32::cast_from(eligible)),
                    comptime!(DIRECT_LISTINGS as u32),
                );
                if eligible && rank < comptime!(DIRECT_LISTINGS as u32) {
                    let next = Listing {
                        seller,
                        referral: Referral::direct(),
                        ask,
                        stock,
                        proven: min(
                            native(congestion::expected(
                                ratio_fixed(
                                    volume,
                                    relationships::fulfillment_age(
                                        config,
                                        broker,
                                        seller,
                                        good,
                                        input.parameters.day,
                                    ),
                                    comptime!(crate::domain::commerce::RECOVERY_DAYS),
                                )
                                .value,
                                congestion::risk(config, broker, seller),
                            )),
                            u64::cast_from(u32::MAX),
                        ) as u32,
                    };
                    let old = Listing::at(config, broker, good, rank);
                    let site = comptime!(SITE_DEPS) + comptime!(SUPPLIER_DEPS) * rank as usize;
                    let mut attributes = Array::<u32>::new(comptime!(SUPPLIER_DEPS));
                    attributes[0usize] = economy.actors.x(seller);
                    attributes[1usize] = economy.actors.y(seller);
                    attributes[2usize] = ask;
                    attributes[3usize] = stock.extract(LOW_WORD);
                    attributes[4usize] = stock.extract(HIGH_WORD);
                    attributes[5usize] = economy.ledger.number(Field::EnterpriseModel, seller);
                    let mut terms_changed = false;
                    for i in 0..comptime!(SUPPLIER_DEPS) {
                        let modified = changed(config, book.at(site + i), attributes[i]);
                        terms_changed |= modified;
                    }
                    if cold || old.seller != seller || old.proven != next.proven || terms_changed {
                        next.store(config, broker, good, rank);
                        dirty = true;
                    }
                }
            }
        }
        if lane >= count && lane < comptime!(DIRECT_LISTINGS as u32) {
            let removed = changed(
                config,
                book.at(lane as usize * comptime!(LISTING_WORDS)),
                NO_ACTOR,
            );
            dirty |= removed;
        }
        if lane == 0 {
            let toggled = changed(config, book.at(deps + 11), u32::cast_from(quoted_units > 0));
            dirty |= toggled;
        }
        let code = relationships::code(good, comptime!(Connection::Broker));
        let partners = topology(config, broker, code);
        let member = (partners & ((1u32 << lane) - 1)).count_ones();
        if (partners >> lane) & 1 != 0 && member < 4 {
            let relation = Relationship::at(config, broker, input.parameters.day, lane, good);
            let pos = comptime!(PARTNER_DEPS) + member as usize * 3;
            let peer = changed(
                config,
                book.at(pos),
                select(relation.code == code, relation.peer + 1, 0),
            );
            let low = changed(config, book.at(pos + 1), relation.volume.extract(LOW_WORD));
            let high = changed(config, book.at(pos + 2), relation.volume.extract(HIGH_WORD));
            dirty |= peer || low || high;
        }
        let members = min(partners.count_ones(), 4);
        dirty |= partners.count_ones() > 4;
        if lane >= members && lane < 4 {
            let removed = changed(
                config,
                book.at(comptime!(PARTNER_DEPS) + lane as usize * 3),
                0,
            );
            dirty |= removed;
        }
        let rebuilt = plane_any(dirty);
        if lane == 0 {
            config.commercial().brokers
                [broker_field(config, broker, comptime!(BrokerField::LocalDirty))]
            .store(u32::cast_from(rebuilt));
            config.commercial().brokers
                [broker_field(config, broker, comptime!(BrokerField::Listings))]
            .store((1u32 << count) - 1);
        }
    }
}

#[cube]
pub(super) fn locate_customers(input: &SearchInput) {
    let config = &input.config;
    let mut slot = grid_position() as u32;
    let count = input.control[SEARCHES_WORD].load();
    let actors = ActorTable::new(&input.actors);
    let good = input.parameters.traded_good();
    let code = relationships::code(good, comptime!(Connection::Broker));
    while slot < count {
        let actor = input.searches[slot as usize];
        if actor >= config.first_firm && actor < config.actors {
            refresh_topology(config, actor);
            let mut mask = topology(config, actor, code);
            let cell = observation::histogram_region(&actors, config, actor);
            let side = comptime!(crate::domain::wholesale::SIDE as u32);
            let zone = (cell % side) / (side / 2) + 2 * ((cell / side) / (side / 2));
            let weight = geography::weight(&input.searches, config.actors, actor);
            while weight > 0 && mask != 0 {
                let index = mask.trailing_zeros();
                mask &= mask - 1;
                let member = Relationship::at(config, actor, input.parameters.day, index, good);
                if member.code == code
                    && member.peer >= config.first_firm
                    && broker_slot(config, member.peer) < config.brokers
                    && topology(config, member.peer, code) != 0
                    && broker_value(config, member.peer, comptime!(BrokerField::QuotedUnits)) > 0
                {
                    geography::record(input, member.peer, actor, zone, weight);
                }
            }
        }
        slot += grid_cubes() as u32 * CUBE_DIM;
    }
}

#[cube]
pub(super) fn share(input: &mut SearchInput, #[comptime] pass: Propagation) {
    let config = &input.config;
    let index = grid_position() as u32;
    if index < config.brokers {
        let broker = broker_at(config, index);
        let good = input.parameters.traded_good();
        let partners = topology(
            config,
            broker,
            relationships::code(good, comptime!(Connection::Broker)),
        );
        let available = broker_value(config, broker, comptime!(BrokerField::QuotedUnits));
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        let book = RouteBook::new(config, broker, good);
        let mut dirty = broker_value(config, broker, comptime!(BrokerField::LocalDirty)) != 0;
        if comptime!(pass == Propagation::First)
            && input.parameters.matching_round == 0
            && partners != 0
            && available > 0
        {
            geography::merge(config, &input.searches, broker, good, input.parameters.day);
            for i in 0..comptime!(CUSTOMER_ZONES) {
                let from = broker_row(config, broker)
                    + comptime!(BROKER_HEADER)
                    + i * comptime!(ZONE_WORDS);
                let to = comptime!(ZONE_DEPS) + i * 6;
                let buyer = config.commercial().brokers[from + 2].load();
                let mut zone_changed = false;
                for j in 0..3usize {
                    let modified = changed(
                        config,
                        book.at(to + j),
                        config.commercial().brokers[from + j].load(),
                    );
                    zone_changed |= modified;
                }
                if buyer < config.actors {
                    let x = changed(config, book.at(to + 3), economy.actors.x(buyer));
                    let y = changed(config, book.at(to + 4), economy.actors.y(buyer));
                    let model = changed(
                        config,
                        book.at(to + 5),
                        economy.ledger.number(Field::EnterpriseModel, buyer),
                    );
                    zone_changed |= x || y || model;
                }
                dirty |= zone_changed;
            }
        }
        if comptime!(pass != Propagation::First) {
            dirty |= broker_value(config, broker, comptime!(BrokerField::FirstDirty)) != 0;
        }
        let upstream = comptime!(match pass {
            Propagation::First => BrokerField::LocalDirty,
            Propagation::Second => BrokerField::FirstDirty,
            Propagation::Third => BrokerField::SecondDirty,
        });
        for i in 0..4usize {
            let member =
                config.commercial().brokers[book.at(comptime!(PARTNER_DEPS) + 3 * i)].load();
            if member > config.first_firm
                && member <= config.actors
                && broker_slot(config, member - 1) < config.brokers
            {
                dirty |= broker_value(config, member - 1, upstream) != 0;
            }
        }
        if comptime!(pass != Propagation::Third) {
            let field = comptime!(match pass {
                Propagation::First => BrokerField::FirstDirty,
                _ => BrokerField::SecondDirty,
            });
            config.commercial().brokers[broker_field(config, broker, field)]
                .store(u32::cast_from(dirty));
        }
        let output = comptime!(match pass {
            Propagation::First => 3 * DIRECT_LISTINGS as u32,
            Propagation::Second => LISTINGS as u32,
            Propagation::Third => DIRECT_LISTINGS as u32,
        });
        if dirty {
            if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
                config.commercial().brokers
                    [broker_field(config, broker, comptime!(BrokerField::RebuiltPasses))]
                .fetch_add(1);
            }
            for i in 0..comptime!(DIRECT_LISTINGS as u32) {
                config.commercial().brokers
                    [book.at((output + i) as usize * comptime!(LISTING_WORDS))]
                .store(NO_ACTOR);
            }
            if comptime!(pass == Propagation::Third) {
                config.commercial().brokers[book.at(comptime!(CACHE_MASK))].store(0);
            }
        }
        if partners != 0 && available > 0 && dirty {
            let rate = relationships::commission_rate(config, broker);
            let spare = ticks(
                broker_value(config, broker, comptime!(BrokerField::QuotedUnits)),
                0,
            );
            let own = congestion::supply(&economy, broker, good);
            let basis = economy.ledger.number_at(
                pricing::cost_field(config, economy.actors.kind(broker).output(), good),
                broker,
            );
            let margin = own.quote
                - min(
                    own.quote,
                    select(basis > 0, basis, config.opening_price(good - 1)),
                );
            let labor = BrokerLabor::load(config, broker);
            let end = output + comptime!(DIRECT_LISTINGS as u32);
            let members = comptime!(match pass {
                Propagation::First => DIRECT_LISTINGS as u32,
                _ => LISTINGS as u32,
            });
            let mut slot = u32::new(output as i64);
            let mut ranks = Array::<u64>::new(comptime!(DIRECT_LISTINGS));
            let mut mask = partners;
            while mask != 0 {
                let index = mask.trailing_zeros();
                mask &= mask - 1;
                let relation = Relationship::at(config, broker, input.parameters.day, index, good);
                let other = relation.peer;
                if relation.code == relationships::code(good, comptime!(Connection::Broker))
                    && other >= config.first_firm
                    && other < config.actors
                    && broker_slot(config, other) < config.brokers
                {
                    for member in 0..members {
                        let member = match comptime!(pass) {
                            Propagation::Third => {
                                member
                                    + select(
                                        member >= comptime!(DIRECT_LISTINGS as u32),
                                        comptime!(DIRECT_LISTINGS as u32),
                                        0,
                                    )
                            }
                            Propagation::Second => {
                                member
                                    + select(
                                        member >= comptime!(DIRECT_LISTINGS as u32),
                                        comptime!(2 * DIRECT_LISTINGS as u32),
                                        0,
                                    )
                            }
                            _ => member,
                        };
                        let mut listing = Listing::at(config, other, good, member);
                        if listing.seller < config.actors
                            && listing.seller != broker
                            && !listing.referral.includes(broker)
                        {
                            listing.resolve(&economy, good);
                            let mut duplicate = false;
                            for prior in 0..comptime!(DIRECT_LISTINGS as u32) {
                                duplicate |= Listing::at(config, broker, good, prior).seller
                                    == listing.seller;
                            }
                            let volume = minimum(listing.stock, spare);
                            let gross = commission(listing.ask, volume, rate);
                            let income = minus(gross, divide_fixed(gross, 4u32));
                            if !duplicate
                                && (comptime!(
                                    config.commercial_networks == CommercialNetworks::Information
                                ) || labor.prefers_service(
                                    own.available,
                                    margin,
                                    volume,
                                    income,
                                ))
                            {
                                listing.referral.third = listing.referral.second;
                                listing.referral.second = listing.referral.first;
                                listing.referral.first = other;
                                listing.proven = min(
                                    listing.proven,
                                    min(native(relation.volume), u64::cast_from(u32::MAX)) as u32,
                                );
                                let rank = listing.forwarding_cost(&economy, broker, spare, income);
                                let mut worst = u32::new(output as i64);
                                let mut same = u32::new(end as i64);
                                for prior in output..slot {
                                    let previous = Listing::at(config, broker, good, prior);
                                    if previous.seller == listing.seller {
                                        same = prior;
                                    }
                                    let weakest = Listing::at(config, broker, good, worst);
                                    if weakest.precedes(
                                        ranks[(worst - output) as usize],
                                        &previous,
                                        ranks[(prior - output) as usize],
                                    ) {
                                        worst = prior;
                                    }
                                }
                                let dest =
                                    select(same < end, same, select(slot < end, slot, worst));
                                let mut replace = dest == slot;
                                if dest < slot {
                                    let previous = Listing::at(config, broker, good, dest);
                                    replace = listing.precedes(
                                        rank,
                                        &previous,
                                        ranks[(dest - output) as usize],
                                    );
                                }
                                if replace {
                                    listing.store(config, broker, good, dest);
                                    ranks[(dest - output) as usize] = rank;
                                    slot += u32::cast_from(dest == slot);
                                }
                            }
                        }
                    }
                }
            }
            if comptime!(pass == Propagation::Third) {
                let published = ((1u32 << (slot - output)) - 1) << output;
                config.commercial().brokers[book.at(comptime!(CACHE_MASK))].store(published);
            }
        }
        if comptime!(pass == Propagation::Third) {
            config.commercial().brokers
                [broker_field(config, broker, comptime!(BrokerField::Listings))]
            .fetch_or(config.commercial().brokers[book.at(comptime!(CACHE_MASK))].load());
        }
        if comptime!(pass == Propagation::Third) {
            let row = broker_row(config, broker);
            let all = broker_value(config, broker, comptime!(BrokerField::Listings));
            let mut mask = all;
            if mask != 0 {
                config.commercial().brokers[active_brokers(config) + (index / 32) as usize]
                    .fetch_or(1u32 << (index % 32));
            }
            let mut distributors = 0u32;
            let mut factories = 0u32;
            let mut farms = 0u32;
            while mask != 0 {
                let slot = mask.trailing_zeros();
                mask &= mask - 1;
                let mut listing = Listing::at(config, broker, good, slot);
                listing.resolve(&economy, good);
                listing.publish_terms(config, row, slot);
                let seller = listing.seller;
                let output = economy.actors.kind(seller).output();
                distributors |=
                    u32::cast_from(pricing::distributor(&economy.ledger, seller)) << slot;
                factories |=
                    u32::cast_from(output > 0 && !pricing::merchant(&economy.ledger, seller))
                        << slot;
                if good == comptime!(Good::Grain as u32) {
                    farms |= u32::cast_from(
                        farming::FarmSite::new(seller, output).sells_direct(&economy.ledger),
                    ) << slot;
                }
            }
            let eligible = all
                | (distributors << comptime!(ListingClass::Distributors as u32))
                | ((distributors | factories) << comptime!(ListingClass::Factories as u32))
                | ((distributors | farms) << comptime!(ListingClass::Farms as u32));
            config.commercial().brokers[row + comptime!(BrokerField::EligibleListings as usize)]
                .store(eligible);
        }
    }
}

#[cube]
fn merge_zone(
    config: &EconomyConfig,
    searches: &[u32],
    broker: u32,
    good: u32,
    day: u32,
    zone: u32,
) {
    let customers = &config.commercial().brokers;
    let at = broker_row(config, broker)
        + comptime!(BROKER_HEADER)
        + zone as usize * comptime!(ZONE_WORDS);
    let salt = geography::zone_salt(broker, good, config.checkout_seed, day);
    let mut total = 0u64;
    let mut best = geography::Sample::empty();
    for shard in 0..comptime!(CUSTOMER_SHARDS) {
        let from = at + shard * comptime!(ZONE_WORDS * CUSTOMER_ZONES);
        let buyer = customers[from + 2].load();
        if buyer < config.actors {
            total += native(ticks(customers[from].load(), customers[from + 1].load()));
            let candidate = geography::Sample::new(
                buyer,
                geography::weight(searches, config.actors, buyer),
                salt,
            );
            if candidate.precedes(&best) {
                best.buyer = candidate.buyer;
                best.log = candidate.log;
                best.weight = candidate.weight;
            }
        }
    }
    customers[at].store(total as u32);
    customers[at + 1].store((total >> 32) as u32);
    customers[at + 2].store(best.buyer);
}

#[cube]
pub(super) fn share_plane(input: &mut SearchInput, #[comptime] pass: Propagation) {
    let config = &input.config;
    let index = grid_position() as u32 / comptime!(PORTFOLIO_SLOTS as u32);
    let lane = UNIT_POS_PLANE;
    if index < config.brokers {
        let broker = broker_at(config, index);
        let good = input.parameters.traded_good();
        let code = relationships::code(good, comptime!(Connection::Broker));
        let partners = topology(config, broker, code);
        let available = broker_value(config, broker, comptime!(BrokerField::QuotedUnits));
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        let book = RouteBook::new(config, broker, good);
        let mut dirty = broker_value(config, broker, comptime!(BrokerField::LocalDirty)) != 0;
        if comptime!(pass == Propagation::First)
            && input.parameters.matching_round == 0
            && partners != 0
            && available > 0
        {
            if lane < comptime!(CUSTOMER_ZONES as u32) {
                merge_zone(
                    config,
                    &input.searches,
                    broker,
                    good,
                    input.parameters.day,
                    lane,
                );
                let from = broker_row(config, broker)
                    + comptime!(BROKER_HEADER)
                    + lane as usize * comptime!(ZONE_WORDS);
                let to = comptime!(ZONE_DEPS) + lane as usize * 6;
                let buyer = config.commercial().brokers[from + 2].load();
                let mut zone_changed = false;
                for j in 0..3usize {
                    let modified = changed(
                        config,
                        book.at(to + j),
                        config.commercial().brokers[from + j].load(),
                    );
                    zone_changed |= modified;
                }
                if buyer < config.actors {
                    let x = changed(config, book.at(to + 3), economy.actors.x(buyer));
                    let y = changed(config, book.at(to + 4), economy.actors.y(buyer));
                    let model = changed(
                        config,
                        book.at(to + 5),
                        economy.ledger.number(Field::EnterpriseModel, buyer),
                    );
                    zone_changed |= x || y || model;
                }
                dirty |= zone_changed;
            }
            sync_plane_storage();
        }
        if comptime!(pass != Propagation::First) {
            dirty |= broker_value(config, broker, comptime!(BrokerField::FirstDirty)) != 0;
        }
        let upstream = comptime!(match pass {
            Propagation::First => BrokerField::LocalDirty,
            Propagation::Second => BrokerField::FirstDirty,
            Propagation::Third => BrokerField::SecondDirty,
        });
        if lane < 4 {
            let member = config.commercial().brokers
                [book.at(comptime!(PARTNER_DEPS) + 3 * lane as usize)]
            .load();
            if member > config.first_firm
                && member <= config.actors
                && broker_slot(config, member - 1) < config.brokers
            {
                dirty |= broker_value(config, member - 1, upstream) != 0;
            }
        }
        let dirty = plane_any(dirty);
        if comptime!(pass != Propagation::Third) && lane == 0 {
            let field = comptime!(match pass {
                Propagation::First => BrokerField::FirstDirty,
                _ => BrokerField::SecondDirty,
            });
            config.commercial().brokers[broker_field(config, broker, field)]
                .store(u32::cast_from(dirty));
        }
        let output = comptime!(match pass {
            Propagation::First => 3 * DIRECT_LISTINGS as u32,
            Propagation::Second => LISTINGS as u32,
            Propagation::Third => DIRECT_LISTINGS as u32,
        });
        if dirty {
            if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled)
                && lane == 0
            {
                config.commercial().brokers
                    [broker_field(config, broker, comptime!(BrokerField::RebuiltPasses))]
                .fetch_add(1);
            }
            if lane < comptime!(DIRECT_LISTINGS as u32) {
                config.commercial().brokers
                    [book.at((output + lane) as usize * comptime!(LISTING_WORDS))]
                .store(NO_ACTOR);
            }
            if comptime!(pass == Propagation::Third) && lane == 0 {
                config.commercial().brokers[book.at(comptime!(CACHE_MASK))].store(0);
            }
        }
        if partners != 0 && available > 0 && dirty {
            let rate = relationships::commission_rate(config, broker);
            let spare = ticks(available, 0);
            let own = congestion::supply(&economy, broker, good);
            let basis = economy.ledger.number_at(
                pricing::cost_field(config, economy.actors.kind(broker).output(), good),
                broker,
            );
            let margin = own.quote
                - min(
                    own.quote,
                    select(basis > 0, basis, config.opening_price(good - 1)),
                );
            let labor = BrokerLabor::load(config, broker);
            let members = comptime!(match pass {
                Propagation::First => DIRECT_LISTINGS as u32,
                _ => LISTINGS as u32,
            });
            let mut own_sellers = Array::<u32>::new(comptime!(DIRECT_LISTINGS));
            for prior in 0..comptime!(DIRECT_LISTINGS as u32) {
                own_sellers[prior as usize] = Listing::at(config, broker, good, prior).seller;
            }
            let mut sellers = Array::<u32>::new(comptime!(DIRECT_LISTINGS));
            let mut firsts = Array::<u32>::new(comptime!(DIRECT_LISTINGS));
            let mut seconds = Array::<u32>::new(comptime!(DIRECT_LISTINGS));
            let mut thirds = Array::<u32>::new(comptime!(DIRECT_LISTINGS));
            let mut provens = Array::<u32>::new(comptime!(DIRECT_LISTINGS));
            let mut ranks = Array::<u64>::new(comptime!(DIRECT_LISTINGS));
            let mut slot = 0u32;
            let total = partners.count_ones() * members;
            let mut batch = 0u32;
            while batch < total {
                let candidate = batch + lane;
                let mut accepted = false;
                let mut listing = Listing {
                    seller: NO_ACTOR,
                    referral: Referral::direct(),
                    ask: 0,
                    stock: zero(),
                    proven: 0,
                };
                let mut rank = 0u64;
                if candidate < total {
                    let partner = candidate / members;
                    let mut remaining = partners;
                    for _ in 0..partner {
                        remaining &= remaining - 1;
                    }
                    let position = remaining.trailing_zeros();
                    let relation =
                        Relationship::at(config, broker, input.parameters.day, position, good);
                    let other = relation.peer;
                    if relation.code == code
                        && other >= config.first_firm
                        && other < config.actors
                        && broker_slot(config, other) < config.brokers
                    {
                        let raw = candidate % members;
                        let member = match comptime!(pass) {
                            Propagation::Third => {
                                raw + select(
                                    raw >= comptime!(DIRECT_LISTINGS as u32),
                                    comptime!(DIRECT_LISTINGS as u32),
                                    0,
                                )
                            }
                            Propagation::Second => {
                                raw + select(
                                    raw >= comptime!(DIRECT_LISTINGS as u32),
                                    comptime!(2 * DIRECT_LISTINGS as u32),
                                    0,
                                )
                            }
                            _ => raw,
                        };
                        let fetched = Listing::at(config, other, good, member);
                        listing.seller = fetched.seller;
                        listing.referral.first = fetched.referral.first;
                        listing.referral.second = fetched.referral.second;
                        listing.referral.third = fetched.referral.third;
                        listing.proven = fetched.proven;
                        if listing.seller < config.actors
                            && listing.seller != broker
                            && !listing.referral.includes(broker)
                        {
                            listing.resolve(&economy, good);
                            let mut duplicate = false;
                            for prior in 0..comptime!(DIRECT_LISTINGS) {
                                duplicate |= own_sellers[prior] == listing.seller;
                            }
                            let volume = minimum(listing.stock, spare);
                            let gross = commission(listing.ask, volume, rate);
                            let income = minus(gross, divide_fixed(gross, 4u32));
                            if !duplicate
                                && (comptime!(
                                    config.commercial_networks == CommercialNetworks::Information
                                ) || labor.prefers_service(
                                    own.available,
                                    margin,
                                    volume,
                                    income,
                                ))
                            {
                                listing.referral.third = listing.referral.second;
                                listing.referral.second = listing.referral.first;
                                listing.referral.first = other;
                                listing.proven = min(
                                    listing.proven,
                                    min(native(relation.volume), u64::cast_from(u32::MAX)) as u32,
                                );
                                rank = listing.forwarding_cost(&economy, broker, spare, income);
                                accepted = true;
                            }
                        }
                    }
                }
                let flags = u32::cast_from(accepted);
                for source in 0..comptime!(PORTFOLIO_SLOTS as u32) {
                    if plane_shuffle(flags, source) != 0 {
                        let candidate = Listing {
                            seller: plane_shuffle(listing.seller, source),
                            referral: Referral {
                                first: plane_shuffle(listing.referral.first, source),
                                second: plane_shuffle(listing.referral.second, source),
                                third: plane_shuffle(listing.referral.third, source),
                            },
                            ask: 0,
                            stock: zero(),
                            proven: plane_shuffle(listing.proven, source),
                        };
                        let cost = (u64::cast_from(plane_shuffle((rank >> 32) as u32, source))
                            << 32)
                            | u64::cast_from(plane_shuffle(rank as u32, source));
                        let mut worst = 0u32;
                        let mut same = u32::new(comptime!(DIRECT_LISTINGS as i64));
                        for prior in 0..slot {
                            let previous = Listing {
                                seller: sellers[prior as usize],
                                referral: Referral {
                                    first: firsts[prior as usize],
                                    second: seconds[prior as usize],
                                    third: thirds[prior as usize],
                                },
                                ask: 0,
                                stock: zero(),
                                proven: 0,
                            };
                            if previous.seller == candidate.seller {
                                same = prior;
                            }
                            let weakest = Listing {
                                seller: sellers[worst as usize],
                                referral: Referral {
                                    first: firsts[worst as usize],
                                    second: seconds[worst as usize],
                                    third: thirds[worst as usize],
                                },
                                ask: 0,
                                stock: zero(),
                                proven: 0,
                            };
                            if weakest.precedes(
                                ranks[worst as usize],
                                &previous,
                                ranks[prior as usize],
                            ) {
                                worst = prior;
                            }
                        }
                        let limit = comptime!(DIRECT_LISTINGS as u32);
                        let dest = select(same < limit, same, select(slot < limit, slot, worst));
                        let mut replace = dest == slot;
                        if dest < slot {
                            let previous = Listing {
                                seller: sellers[dest as usize],
                                referral: Referral {
                                    first: firsts[dest as usize],
                                    second: seconds[dest as usize],
                                    third: thirds[dest as usize],
                                },
                                ask: 0,
                                stock: zero(),
                                proven: 0,
                            };
                            replace = candidate.precedes(cost, &previous, ranks[dest as usize]);
                        }
                        if replace {
                            sellers[dest as usize] = candidate.seller;
                            firsts[dest as usize] = candidate.referral.first;
                            seconds[dest as usize] = candidate.referral.second;
                            thirds[dest as usize] = candidate.referral.third;
                            provens[dest as usize] = candidate.proven;
                            ranks[dest as usize] = cost;
                            slot += u32::cast_from(dest == slot);
                        }
                    }
                }
                batch += comptime!(PORTFOLIO_SLOTS as u32);
            }
            if lane < slot {
                Listing {
                    seller: sellers[lane as usize],
                    referral: Referral {
                        first: firsts[lane as usize],
                        second: seconds[lane as usize],
                        third: thirds[lane as usize],
                    },
                    ask: 0,
                    stock: zero(),
                    proven: provens[lane as usize],
                }
                .store(config, broker, good, output + lane);
            }
            if comptime!(pass == Propagation::Third) && lane == 0 {
                let published = ((1u32 << slot) - 1) << output;
                config.commercial().brokers[book.at(comptime!(CACHE_MASK))].store(published);
            }
        }
        if comptime!(pass == Propagation::Third) {
            let mut all = 0u32;
            if lane == 0 {
                let previous = config.commercial().brokers
                    [broker_field(config, broker, comptime!(BrokerField::Listings))]
                .fetch_or(config.commercial().brokers[book.at(comptime!(CACHE_MASK))].load());
                all = previous | config.commercial().brokers[book.at(comptime!(CACHE_MASK))].load();
                if all != 0 {
                    config.commercial().brokers[active_brokers(config) + (index / 32) as usize]
                        .fetch_or(1u32 << (index % 32));
                }
            }
            let all = plane_broadcast(all, 0u32);
            sync_plane_storage();
            let row = broker_row(config, broker);
            let mut distributors = 0u32;
            let mut factories = 0u32;
            let mut farms = 0u32;
            if (all >> lane) & 1 != 0 {
                let mut listing = Listing::at(config, broker, good, lane);
                listing.resolve(&economy, good);
                listing.publish_terms(config, row, lane);
                let seller = listing.seller;
                let output = economy.actors.kind(seller).output();
                distributors =
                    u32::cast_from(pricing::distributor(&economy.ledger, seller)) << lane;
                factories =
                    u32::cast_from(output > 0 && !pricing::merchant(&economy.ledger, seller))
                        << lane;
                if good == comptime!(Good::Grain as u32) {
                    farms = u32::cast_from(
                        farming::FarmSite::new(seller, output).sells_direct(&economy.ledger),
                    ) << lane;
                }
            }
            let distributors = plane_sum(distributors);
            let factories = plane_sum(factories);
            let farms = plane_sum(farms);
            if lane == 0 {
                let eligible = all
                    | (distributors << comptime!(ListingClass::Distributors as u32))
                    | ((distributors | factories) << comptime!(ListingClass::Factories as u32))
                    | ((distributors | farms) << comptime!(ListingClass::Farms as u32));
                config.commercial().brokers
                    [row + comptime!(BrokerField::EligibleListings as usize)]
                .store(eligible);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ListingClass {
    All = 0,
    Distributors = LISTINGS as isize,
    Factories = 2 * LISTINGS as isize,
    Farms = 3 * LISTINGS as isize,
}

#[cube]
fn listing_class(
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    buyer: u32,
    #[comptime] metrics: configuration::Feature,
) -> u32 {
    let config = economy.ledger.config;
    let mut class = u32::new(comptime!(ListingClass::All as i64));
    if comptime!(config.separate_stores == Feature::Enabled && metrics == Feature::Disabled)
        && !economy
            .actors
            .kind(buyer)
            .is(comptime!(ActorKind::Household))
    {
        if pricing::shop(&economy.ledger, buyer) {
            let large = economy.actors.capacity(buyer)
                >= comptime!(crate::domain::enterprise::EnterpriseModel::FACTORY_PURCHASE_CAPACITY);
            class = select(
                large,
                comptime!(ListingClass::Factories as u32),
                comptime!(ListingClass::Distributors as u32),
            );
        } else if !pricing::distributor(&economy.ledger, buyer) {
            let grain = parameters.traded_good() == comptime!(Good::Grain as u32);
            let mill = economy.actors.kind(buyer).output() == comptime!(Good::Flour as u32);
            class = select(
                grain,
                select(
                    mill,
                    comptime!(ListingClass::Farms as u32),
                    comptime!(ListingClass::Distributors as u32),
                ),
                comptime!(ListingClass::Factories as u32),
            );
        } else if comptime!(parameters.market == MarketFlag::Input(InputMarket::Grain)) {
            let sender = market::farm_offers::sender(config, buyer, parameters.settlement_rotation);
            class = select(
                sender == NO_ACTOR,
                comptime!(ListingClass::Distributors as u32),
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
            venue: u32::MAX,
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
        economy: &EconomyView<'_>,
        control: &[Atomic<u32>],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        broker: u32,
        #[comptime] metrics: configuration::Feature,
    ) {
        let config = economy.ledger.config;
        if broker != buyer.id && broker_slot(config, broker) < config.brokers {
            let class = listing_class(economy, parameters, buyer.id, comptime!(metrics));
            let eligible = broker_value(config, broker, comptime!(BrokerField::EligibleListings));
            self.visit_listings(
                economy,
                control,
                parameters,
                buyer,
                broker,
                (eligible >> class) & comptime!((1u32 << LISTINGS) - 1),
                comptime!(metrics),
            );
        }
    }

    fn visit_listings(
        &mut self,
        economy: &EconomyView<'_>,
        control: &[Atomic<u32>],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        broker: u32,
        mask: u32,
        #[comptime] metrics: configuration::Feature,
    ) {
        let config = economy.ledger.config;
        if mask != 0 {
            let row = broker_row(config, broker);
            let rate = relationships::commission_rate(config, broker);
            let capacity = config.commercial().brokers
                [row + comptime!(BrokerField::QuotedUnits as usize)]
            .load();
            let wanted = minimum(buyer.demand.wanted, ticks(capacity, 0));
            let mut mask = mask;
            let book = RouteBook::new(config, broker, parameters.traded_good());
            while mask != 0 {
                let slot = mask.trailing_zeros();
                mask &= mask - 1;
                let listing = Listing::quoted(config, &book, row, slot);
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
                    let offer =
                        listing.candidate(economy, control, parameters, buyer, trip, maximum, rate);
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
fn remember(config: &EconomyConfig, good: u32, buyer: &MatchingBuyer, choice: &RequestChoice) {
    let id = buyer.id;
    write(config, id, choice.venue, comptime!(Column::Venue));
    write(config, id, choice.seller, comptime!(Column::Seller));
    let listing = Listing::at(config, choice.venue, good, choice.slot);
    listing.referral.record(config, id);
    write(
        config,
        id,
        congestion::risk(config, id, choice.seller),
        comptime!(Column::Risk),
    );
    write(config, id, choice.ask, comptime!(Column::Ask));
    write(config, id, listing.proven, comptime!(Column::Proven));
    write(
        config,
        id,
        choice.amount.extract(LOW_WORD),
        comptime!(Column::RequestQuantity),
    );
    set_quantity(config, id, choice.amount);
    write(
        config,
        id,
        choice.score.extract(LOW_WORD),
        comptime!(Column::UnitScore),
    );
    write(
        config,
        id,
        buyer.input_target.extract(LOW_WORD),
        comptime!(Column::PriceTarget),
    );
    write(
        config,
        id,
        buyer.input_target.extract(HIGH_WORD),
        comptime!(Column::PriceTargetHigh),
    );
}

#[cube]
fn direct_score(config: &EconomyConfig, buyer: u32) -> Ticks {
    ticks(
        read(config, buyer, comptime!(Column::DirectScoreLow)),
        read(config, buyer, comptime!(Column::DirectScoreHigh)),
    )
}

#[cube]
fn quoted_score(config: &EconomyConfig, buyer: u32) -> Ticks {
    let mut score = ticks(u32::MAX, u32::MAX);
    let amount = read(config, buyer, comptime!(Column::QuantityLow));
    if read(config, buyer, comptime!(Column::Venue)) < config.actors && amount > 0 {
        let target = ticks(
            read(config, buyer, comptime!(Column::PriceTarget)),
            read(config, buyer, comptime!(Column::PriceTargetHigh)),
        );
        score = ticks(
            read(config, buyer, comptime!(Column::UnitScore)),
            positive(
                target,
                congestion::expected(
                    ticks(amount, 0),
                    read(config, buyer, comptime!(Column::Risk)),
                ),
            )
            .extract(LOW_WORD),
        );
    }
    score
}

#[cube]
fn apply(config: &EconomyConfig, buyer: u32, broker: u32, accepted: u32) {
    let amount = ticks(accepted, 0);
    let ask = read(config, buyer, comptime!(Column::Ask));
    let rate = relationships::commission_rate(config, broker);
    write(config, buyer, rate, comptime!(Column::Rate));
    let gross = commission(ask, amount, rate);
    let requested = ticks(read(config, buyer, comptime!(Column::RequestQuantity)), 0);
    let previous = unit_fee(commission(ask, requested, rate), requested);
    let unit = read(config, buyer, comptime!(Column::UnitScore));
    write(
        config,
        buyer,
        unit - min(unit, previous) + unit_fee(gross, amount),
        comptime!(Column::UnitScore),
    );
    write(
        config,
        buyer,
        gross.extract(LOW_WORD),
        comptime!(Column::ChargeLow),
    );
    write(
        config,
        buyer,
        gross.extract(HIGH_WORD),
        comptime!(Column::ChargeHigh),
    );
    set_quantity(config, buyer, amount);
    config.commercial().brokers[broker_field(config, broker, comptime!(BrokerField::Reserved))]
        .fetch_add(accepted);
    if accepted > 0 {
        config.commercial().brokers
            [broker_field(config, broker, comptime!(BrokerField::ReservedOrders))]
        .fetch_add(1);
    }
}

#[cube]
fn buyer(
    economy: &EconomyView<'_>,
    searches: &[u32],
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
    actor: u32,
    good: u32,
    #[comptime] stage: SearchStage,
    #[comptime] metrics: configuration::Feature,
) -> u32 {
    let plane = comptime!(stage == SearchStage::RequestBrokerPlane);
    let mut suppliers = 0u32;
    let mut brokers = 0u32;
    if !plane || UNIT_POS == 0 {
        refresh_topology(config, actor);
        suppliers = topology(config, actor, good);
        brokers = topology(
            config,
            actor,
            relationships::code(good, comptime!(Connection::Broker)),
        );
    }
    match comptime!(stage) {
        SearchStage::ScanBrokerRelationships => u32::new(u32::MAX as i64),
        SearchStage::RequestBrokerPlane => match comptime!(metrics) {
            configuration::Feature::Disabled => {
                plane_broadcast(suppliers | brokers, 0u32) & (1u32 << UNIT_POS)
            }
            configuration::Feature::Enabled => {
                (plane_broadcast(suppliers, 0u32) & (1u32 << UNIT_POS)) | brokers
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
    fn select(choice: &RequestChoice, #[comptime] stage: SearchStage) -> Self {
        match comptime!(stage) {
            SearchStage::RequestBrokerPlane => {
                let high = choice.score.extract(HIGH_WORD);
                let low = choice.score.extract(LOW_WORD);
                let best_high = plane_min(high);
                let best_low = plane_min(select(high == best_high, low, u32::MAX));
                let tied = high == best_high && low == best_low;
                let seller = plane_min(select(tied, choice.seller, u32::MAX));
                let lane = plane_min(select(tied && choice.seller == seller, UNIT_POS, u32::MAX));
                DirectWinner {
                    lane,
                    score: ticks(best_low, best_high),
                }
            }
            _ => DirectWinner {
                lane: UNIT_POS,
                score: choice.score,
            },
        }
    }
}

#[cube]
pub(super) fn request(input: &mut SearchInput) {
    let plane = comptime!(input.program.stage == SearchStage::RequestBrokerPlane);
    let mut slot = if plane {
        grid_cube() as u32
    } else {
        grid_position() as u32
    };
    let stride = if plane {
        grid_cubes() as u32
    } else {
        (grid_cubes() as u32) * CUBE_DIM
    };
    let config = &input.config;
    let count = input.control[SEARCHES_WORD].load();
    while slot < count {
        let actor = input.searches[slot as usize];
        if actor >= config.first_firm && actor < config.actors {
            let economy = EconomyView::new(&mut input.state, &input.actors, config);
            let good = input.parameters.traded_good();
            let buyer = buyer(&economy, &input.searches, &input.parameters, actor);
            let mut best = RequestChoice::empty();
            let mut direct = RequestChoice::empty();
            let mut reliable = false;
            let mut mask = request_slots(
                config,
                actor,
                good,
                comptime!(input.program.stage),
                comptime!(input.program.commercial_metrics),
            );
            while mask != 0 {
                let index = mask.trailing_zeros();
                mask &= mask - 1;
                let relation = Relationship::at(config, actor, input.parameters.day, index, good);
                let peer = relation.peer;
                if relation.code == good
                    && (peer < config.first_firm || operating(&economy.ledger, peer))
                {
                    let supply = congestion::supply(&economy, peer, good);
                    let offer = OfferRequest {
                        buyer: actor,
                        seller: peer,
                        trip: economy.actors.distance(actor, peer),
                        buyer_access: buyer.access,
                        demand: BuyerDemand {
                            wanted: buyer.demand.wanted,
                            purchasing_power: buyer.demand.purchasing_power,
                        },
                    }
                    .with_supply(
                        &economy,
                        &input.control,
                        &input.parameters,
                        &supply,
                    );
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
                                congestion::risk(config, actor, peer),
                            ),
                            buyer.demand.wanted,
                        ) && !lt(
                            ratio_fixed(
                                relation.volume,
                                relationships::fulfillment_age(
                                    config,
                                    actor,
                                    peer,
                                    good,
                                    input.parameters.day,
                                ),
                                comptime!(crate::domain::commerce::RECOVERY_DAYS),
                            )
                            .value,
                            buyer.demand.wanted,
                        );
                    }
                }
                if relation.code == relationships::code(good, comptime!(Connection::Broker))
                    && peer >= config.first_firm
                {
                    best.visit(
                        &economy,
                        &input.control,
                        &input.parameters,
                        &buyer,
                        peer,
                        comptime!(input.program.commercial_metrics),
                    );
                }
            }
            if comptime!(
                plane && input.program.commercial_metrics == configuration::Feature::Disabled
            ) {
                let chosen = plane_choice(&best);
                best.venue = chosen.venue;
                best.seller = chosen.seller;
                best.slot = chosen.slot;
                best.ask = chosen.ask;
                best.amount = chosen.amount;
                best.score = chosen.score;
            }
            let winner = DirectWinner::select(&direct, comptime!(input.program.stage));
            if UNIT_POS == winner.lane && direct.seller != NO_ACTOR {
                write(
                    config,
                    actor,
                    direct.seller,
                    comptime!(Column::DirectSeller),
                );
                write(
                    config,
                    actor,
                    direct.amount.extract(LOW_WORD),
                    comptime!(Column::DirectQuantityLow),
                );
                write(
                    config,
                    actor,
                    direct.amount.extract(HIGH_WORD),
                    comptime!(Column::DirectQuantityHigh),
                );
                write(
                    config,
                    actor,
                    direct.score.extract(LOW_WORD),
                    comptime!(Column::DirectScoreLow),
                );
                write(
                    config,
                    actor,
                    direct.score.extract(HIGH_WORD),
                    comptime!(Column::DirectScoreHigh),
                );
                write(
                    config,
                    actor,
                    u32::cast_from(reliable),
                    comptime!(Column::DirectReliable),
                );
            }
            if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled)
                && (!plane || UNIT_POS == 0)
            {
                write(
                    config,
                    actor,
                    best.evaluated,
                    comptime!(Column::ListingsEvaluated),
                );
            }
            if best.venue < config.actors && lt(best.score, winner.score) {
                remember(config, input.parameters.traded_good(), &buyer, &best);
                write(config, actor, best.venue, comptime!(Column::KnownVenue));
            }
        }
        slot += stride;
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum DiscoveryPlan {
    Skip,
    Compare,
    Fill,
    Retry,
}

#[cube]
fn reliable_quote(config: &EconomyConfig, buyer: u32, wanted: Ticks) -> bool {
    let predicted = congestion::expected(
        quantity(config, buyer),
        read(config, buyer, comptime!(Column::Risk)),
    );
    let proven = ticks(read(config, buyer, comptime!(Column::Proven)), 0);
    !lt(minimum(predicted, proven), wanted)
}

#[cube]
pub(super) fn enqueue(input: &mut SearchInput) {
    let mut slot = grid_position() as u32;
    let config = &input.config;
    if comptime!(matches!(
        config.commercial_networks,
        CommercialNetworks::Enabled | CommercialNetworks::Information
    )) {
        directory::index(&*input);
    }
    let count = input.control[SEARCHES_WORD].load();
    while slot < count {
        let actor = input.searches[slot as usize];
        if actor >= config.first_firm && actor < config.actors {
            let economy = EconomyView::new(&mut input.state, &input.actors, config);
            let buyer = buyer(&economy, &input.searches, &input.parameters, actor);
            let direct = direct_score(config, actor);
            let offer = quoted_score(config, actor);
            let known = lt(offer, direct);
            let chosen = minimum(offer, direct);
            let mut amount = zero();
            let mut reliable = false;
            if known {
                amount = quantity(config, actor);
                reliable = reliable_quote(config, actor, buyer.demand.wanted);
            } else if read(config, actor, comptime!(Column::DirectSeller)) < config.actors {
                amount = ticks(
                    read(config, actor, comptime!(Column::DirectQuantityLow)),
                    read(config, actor, comptime!(Column::DirectQuantityHigh)),
                );
                reliable = read(config, actor, comptime!(Column::DirectReliable)) == 1;
            }
            let mut plan = u32::new(comptime!(DiscoveryPlan::Fill as i64));
            if reliable && !lt(amount, buyer.demand.wanted) && input.parameters.matching_round == 0
            {
                let venue = select(
                    known,
                    read(config, actor, comptime!(Column::Venue)),
                    u32::MAX,
                );
                plan = select(
                    explore(
                        &economy,
                        &input.parameters,
                        &buyer,
                        chosen.extract(LOW_WORD),
                        venue,
                    ),
                    comptime!(DiscoveryPlan::Compare as u32),
                    comptime!(DiscoveryPlan::Skip as u32),
                );
            }
            write(config, actor, plan, comptime!(Column::DiscoveryPlan));
            if comptime!(
                config.commercial_networks != CommercialNetworks::Relationships
                    || input.program.commercial_metrics == configuration::Feature::Enabled
            ) && plan != comptime!(DiscoveryPlan::Skip as u32)
            {
                let index =
                    config.price_table[base(config) + comptime!(DISCOVERY_COUNT)].fetch_add(1);
                if comptime!(config.commercial_networks != CommercialNetworks::Relationships) {
                    config.price_table[queue(config) + index as usize].store(actor);
                }
            }
        }
        slot += (grid_cubes() as u32) * CUBE_DIM;
    }
}

#[cube]
pub(super) fn queued(config: &EconomyConfig, slot: u32) -> u32 {
    config.price_table[queue(config) + slot as usize].load()
}

#[cube]
pub(super) fn retries(config: &EconomyConfig) -> u32 {
    config.price_table[base(config) + comptime!(RETRY_COUNT)].load()
}

#[cube]
pub(super) fn discover(input: &mut SearchInput) {
    let config = &input.config;
    let retry = comptime!(input.program.stage == SearchStage::DiscoverRetryBrokers);
    let mut slot = grid_cube();
    let count = if retry {
        retries(config)
    } else {
        config.price_table[base(config) + comptime!(DISCOVERY_COUNT)].load()
    } as usize;
    while slot < count {
        let actor = config.price_table[queue(config) + slot].load();
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        let buyer = buyer(&economy, &input.searches, &input.parameters, actor);
        let region = observation::histogram_region(&economy.actors, config, actor);
        let incumbent = if retry {
            minimum(fallback_score(config, actor), held_score(config, actor))
        } else {
            minimum(direct_score(config, actor), quoted_score(config, actor))
        };
        let mut best = RequestChoice::empty();
        best.score = incumbent;
        let side = comptime!(crate::domain::wholesale::SIDE as u32);
        let x = region % side;
        let y = region / side;
        let known = read(config, actor, comptime!(Column::KnownVenue));
        let held = config.price_table[firm_field(config, actor, comptime!(HELD))].load();
        if retry {
            let good = input.parameters.traded_good();
            let code = relationships::code(good, comptime!(Connection::Broker));
            let mut members = topology(config, actor, code);
            while members != 0 {
                let slot = members.trailing_zeros();
                members &= members - 1;
                let member = Relationship::at(config, actor, input.parameters.day, slot, good);
                if member.code == code
                    && member.peer >= config.first_firm
                    && member.peer != held
                    && broker_slot(config, member.peer) % 32 == UNIT_POS
                {
                    best.visit(
                        &economy,
                        &input.control,
                        &input.parameters,
                        &buyer,
                        member.peer,
                        comptime!(input.program.commercial_metrics),
                    );
                }
            }
        }
        if comptime!(input.program.stage == SearchStage::ScanRegionalBrokers) {
            let mut index = UNIT_POS;
            while index < config.brokers {
                let broker = broker_at(config, index);
                let cell = observation::histogram_region(&economy.actors, config, broker);
                let bx = cell % side;
                let by = cell / side;
                if broker != known && max(x, bx) - min(x, bx) <= 1 && max(y, by) - min(y, by) <= 1 {
                    best.visit(
                        &economy,
                        &input.control,
                        &input.parameters,
                        &buyer,
                        broker,
                        comptime!(input.program.commercial_metrics),
                    );
                }
                index += CUBE_DIM;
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
                let offsets = directory::region_offsets(config);
                let start = config.commercial().brokers[offsets + first].load();
                let end = config.commercial().brokers[offsets + past].load();
                let mut slot = start + UNIT_POS;
                while slot < end {
                    let broker = config.commercial().brokers
                        [directory::members(config) + slot as usize]
                        .load();
                    let available = !retry
                        || broker_value(config, broker, comptime!(BrokerField::QuotedUnits)) > 0;
                    let eligible = config.commercial().brokers
                        [directory::masks(config) + slot as usize]
                        .load();
                    let mask = (eligible >> class) & comptime!((1u32 << LISTINGS) - 1);
                    if available && broker != actor && broker != known && (!retry || broker != held)
                    {
                        best.visit_listings(
                            &economy,
                            &input.control,
                            &input.parameters,
                            &buyer,
                            broker,
                            mask,
                            comptime!(input.program.commercial_metrics),
                        );
                    }
                    slot += CUBE_DIM;
                }
            }
        }
        if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
            let inspected = parallel::reduce::<u32>(best.evaluated, comptime!(Reduction::Sum));
            if UNIT_POS == 0 {
                let evaluated = read(config, actor, comptime!(Column::ListingsEvaluated));
                write(
                    config,
                    actor,
                    evaluated + inspected,
                    comptime!(Column::ListingsEvaluated),
                );
            }
        }
        let score = native(best.score);
        let winner = if comptime!(input.parameters.scan == parallel::ScanMode::Plane)
            && CUBE_DIM <= PLANE_DIM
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
            let lowest = parallel::reduce::<u64>(score, comptime!(Reduction::Minimum));
            let route = (u64::cast_from(best.venue) << 32) | u64::cast_from(best.seller);
            let preferred = parallel::reduce::<u64>(
                select(score == lowest, route, u64::MAX),
                comptime!(Reduction::Minimum),
            );
            score == lowest && route == preferred
        };
        if winner && best.venue < config.actors && lt(best.score, incumbent) {
            remember(config, input.parameters.traded_good(), &buyer, &best);
        }
        sync_cube();
        slot += grid_cubes();
    }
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
    let savings = max(max(price, benchmark) - benchmark, max(price / 100, 1));
    let wage = economy.ledger.number(Field::Wage, buyer.id);
    let cost = max(
        select(wage > 0, wage, config.starting_wage) * select(venue < config.actors, 15, 60),
        1,
    );
    let volume = minimum(buyer.demand.wanted, ticks(u32::MAX / savings, 0)).extract(LOW_WORD);
    let benefit = max(volume * savings, 1);
    let interval = min(30, max(2, ceildiv(cost, benefit) + 1));
    (parameters.day + buyer.id) % interval == 0
}

#[cube]
pub(super) fn consider(
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    buyer: &MatchingBuyer,
    selection: &mut ranking::MatchSelection,
) -> CommercialMatch {
    let config = economy.ledger.config;
    let good = parameters.traded_good();
    let mut commercial = CommercialMatch {
        broker: u32::MAX,
        score: ticks(u32::MAX, u32::MAX),
        complete: false,
        compare_market: false,
    };
    if buyer.id >= config.first_firm && active_good(config, good) {
        let direct = read(config, buyer.id, comptime!(Column::DirectSeller));
        if direct < config.actors {
            let score = ticks(
                read(config, buyer.id, comptime!(Column::DirectScoreLow)),
                read(config, buyer.id, comptime!(Column::DirectScoreHigh)),
            );
            if selection.proposal.peer == NO_ACTOR || lt(score, selection.score) {
                selection.proposal.peer = direct;
                selection.proposal.quantity = ticks(
                    read(config, buyer.id, comptime!(Column::DirectQuantityLow)),
                    read(config, buyer.id, comptime!(Column::DirectQuantityHigh)),
                );
                selection.proposal.trip = economy.actors.distance(buyer.id, direct);
                selection.score = score;
            }
        }
        let venue = read(config, buyer.id, comptime!(Column::Venue));
        if venue < config.actors {
            let amount = quantity(config, buyer.id);
            if !equal(amount, zero()) {
                let unit = read(config, buyer.id, comptime!(Column::UnitScore));
                let score = supply_score(
                    economy,
                    parameters,
                    buyer.id,
                    buyer.demand.wanted,
                    congestion::expected(amount, read(config, buyer.id, comptime!(Column::Risk))),
                    ticks(unit, 0),
                );
                if selection.proposal.peer == NO_ACTOR || lt(score, selection.score) {
                    commercial.score = score;
                    commercial.broker = venue;
                }
            }
        }
        let plan = read(config, buyer.id, comptime!(Column::DiscoveryPlan));
        let assured = reliable_quote(config, buyer.id, buyer.demand.wanted);
        let complete_broker = commercial.broker < config.actors
            && assured
            && plan == comptime!(DiscoveryPlan::Fill as u32)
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
                    congestion::risk(config, buyer.id, selection.proposal.peer),
                ),
                buyer.demand.wanted,
            )
        };
        commercial.complete =
            (plan == comptime!(DiscoveryPlan::Skip as u32) || complete_broker) && expected_fill;
        commercial.compare_market = (commercial.broker < config.actors && !assured)
            || plan == comptime!(DiscoveryPlan::Compare as u32)
            || plan == comptime!(DiscoveryPlan::Retry as u32);
    }
    commercial
}

#[cube]
pub(super) fn introduction(
    config: &EconomyConfig,
    actors: &ActorTable<'_>,
    buyer: u32,
    broker: u32,
) -> MarketProposal {
    write(config, buyer, broker, comptime!(Column::Matched));
    let seller = read(config, buyer, comptime!(Column::Seller));
    MarketProposal {
        peer: seller,
        quantity: quantity(config, buyer),
        trip: actors.distance(buyer, seller),
    }
}

#[cube]
pub(super) fn mark(
    config: &EconomyConfig,
    parameters: &EconomyParameters,
    control: &[Atomic<u32>],
    buyer: u32,
    broker: u32,
    #[comptime] buyers: SearchBuyers,
    #[comptime] reference: configuration::Feature,
) {
    write(config, buyer, broker, comptime!(Column::Matched));
    let ordinal = config.commercial().brokers
        [broker_field(config, broker, comptime!(BrokerField::RequestCount))]
    .fetch_add(1);
    if comptime!(buyers == SearchBuyers::BrokerRetries) {
        write(config, buyer, ordinal, comptime!(Column::RequestNext));
    } else {
        let slot = config.price_table[base(config) + comptime!(INITIAL_COUNT)].fetch_add(1);
        config.price_table[queue(config) + slot as usize].store(buyer);
        write(config, buyer, ordinal, comptime!(Column::Ordinal));
        if parameters.matching_round == 0 {
            let history = &config.commercial().portfolios;
            let row = relationships::portfolio(config, broker);
            let units = quantity(config, buyer);
            let gross = commission(
                read(config, buyer, comptime!(Column::Ask)),
                units,
                relationships::commission_rate(config, broker),
            );
            let fee = select(
                read(config, buyer, comptime!(Column::Parent)) < config.actors,
                minus(gross, divide_fixed(gross, 4u32)),
                gross,
            );
            accumulate(
                history,
                row + comptime!(crate::domain::commerce::REQUESTED_UNITS),
                units,
                control,
            );
            accumulate(
                history,
                row + comptime!(crate::domain::commerce::REQUESTED_ORDERS),
                ticks(1, 0),
                control,
            );
            accumulate(
                history,
                row + comptime!(crate::domain::commerce::EXPECTED_FEES),
                congestion::expected(fee, read(config, buyer, comptime!(Column::Risk))),
                control,
            );
        }
    }
    if comptime!(buyers == SearchBuyers::Prepared && reference == configuration::Feature::Enabled) {
        let firms = config.actors - config.first_firm;
        let start = max(parameters.settlement_rotation, config.first_firm);
        let priority = ((buyer - config.first_firm) + firms - (start - config.first_firm)) % firms;
        config.price_table[request_mask(config) + (priority / 32) as usize]
            .fetch_or(1u32 << (priority % 32));
        let previous = config.commercial().brokers
            [broker_field(config, broker, comptime!(BrokerField::RequestHead))]
        .exchange(buyer);
        write(config, buyer, previous, comptime!(Column::RequestNext));
    }
}

#[cube]
pub(in crate::simulation::economy) fn charge(
    config: &EconomyConfig,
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
        && active_good(config, good)
        && read(config, buyer, comptime!(Column::Matched)) < config.actors
        && seller == read(config, buyer, comptime!(Column::Seller))
    {
        fee = quoted_charge(config, buyer);
    }
    fee
}

#[cube]
pub(in crate::simulation::economy) fn commercial_input(
    config: &EconomyConfig,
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
        active = active_good(config, parameters.traded_good());
    }
    active
}

#[cube]
pub(in crate::simulation::economy) fn exhausted(
    config: &EconomyConfig,
    parameters: &EconomyParameters,
    buyer: u32,
    seller: u32,
) -> bool {
    let mut unavailable = false;
    if parameters.matching_round > 0 && commercial_input(config, parameters, buyer) {
        unavailable = read(config, buyer, comptime!(Column::FailedSeller)) == seller;
    }
    unavailable
}

#[cube]
pub(in crate::simulation::economy) fn seller_shortfall(
    config: &EconomyConfig,
    buyer: u32,
    seller: u32,
    missing: Ticks,
) {
    write(config, buyer, seller, comptime!(Column::FailedSeller));
    write(config, buyer, 1, comptime!(Column::Shortfall));
    write(
        config,
        buyer,
        missing.extract(LOW_WORD),
        comptime!(Column::ShortfallLow),
    );
    write(
        config,
        buyer,
        missing.extract(HIGH_WORD),
        comptime!(Column::ShortfallHigh),
    );
}

#[cube]
pub(in crate::simulation::economy) fn filled_quantity(
    config: &EconomyConfig,
    buyer: u32,
    seller: u32,
    requested: Ticks,
) -> Ticks {
    let mut filled = requested;
    let missing = unfilled_units(config, buyer, seller);
    if !equal(missing, zero()) {
        filled = positive(requested, missing);
        if read(config, buyer, comptime!(Column::Matched)) < config.actors {
            let fee = commission(
                read(config, buyer, comptime!(Column::Ask)),
                filled,
                read(config, buyer, comptime!(Column::Rate)),
            );
            write(
                config,
                buyer,
                fee.extract(LOW_WORD),
                comptime!(Column::ChargeLow),
            );
            write(
                config,
                buyer,
                fee.extract(HIGH_WORD),
                comptime!(Column::ChargeHigh),
            );
            set_quantity(config, buyer, filled);
        }
    }
    filled
}

#[cube]
pub(in crate::simulation::economy) fn unfilled_units(
    config: &EconomyConfig,
    buyer: u32,
    seller: u32,
) -> Ticks {
    let mut missing = zero();
    if read(config, buyer, comptime!(Column::Shortfall)) > 0
        && read(config, buyer, comptime!(Column::FailedSeller)) == seller
    {
        missing = ticks(
            read(config, buyer, comptime!(Column::ShortfallLow)),
            read(config, buyer, comptime!(Column::ShortfallHigh)),
        );
    }
    missing
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum SellerConstraint {
    Inventory = 1,
    FreightFunds = 2,
    Handling = 4,
    Brokerage = 8,
    ProtectedStock = 16,
}

#[cube]
pub(in crate::simulation::economy) fn seller_decision(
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
        && read(config, buyer, comptime!(Column::Matched)) < config.actors
        && seller == read(config, buyer, comptime!(Column::Seller))
    {
        let mut reasons = comptime!(SellerConstraint::Inventory as u32)
            * u32::cast_from(lt(stock, quantity))
            + comptime!(SellerConstraint::FreightFunds as u32)
                * u32::cast_from(
                    net_freight_rate > 0 && lt(divide(funds, max(net_freight_rate, 1)), quantity),
                );
        if pricing::merchant(ledger, seller) {
            let open = ledger.value(Field::RetailOpen, seller);
            let admin = ticks(read(config, seller, comptime!(Column::Administration)), 0);
            let without_brokers = positive(plus(open, admin).value, sales);
            let with_brokers = positive(
                positive(open, sales),
                ledger.value_at(
                    relationships::field(config, comptime!(CommercialAccount::BrokerageUnits)),
                    seller,
                ),
            );
            reasons += comptime!(SellerConstraint::Handling as u32)
                * u32::cast_from(lt(without_brokers, quantity));
            reasons += comptime!(SellerConstraint::Brokerage as u32)
                * u32::cast_from(lt(with_brokers, minimum(quantity, without_brokers)));
        } else {
            reasons += comptime!(SellerConstraint::ProtectedStock as u32)
                * u32::cast_from(lt(available, minimum(stock, quantity)));
        }
        write(
            config,
            buyer,
            1 + reasons,
            comptime!(Column::SellerDecision),
        );
        write(
            config,
            buyer,
            quantity.extract(LOW_WORD),
            comptime!(Column::AuthorizedUnits),
        );
    }
}

#[cube]
fn quoted_charge(config: &EconomyConfig, buyer: u32) -> Ticks {
    ticks(
        read(config, buyer, comptime!(Column::ChargeLow)),
        read(config, buyer, comptime!(Column::ChargeHigh)),
    )
}

#[cube]
pub(super) fn reserve(input: &mut SearchInput) {
    let config = &input.config;
    let slot = grid_position() as u32;
    if slot < config.brokers {
        let broker = broker_at(config, slot);
        let used = ticks(
            broker_value(config, broker, comptime!(BrokerField::Reserved)),
            0,
        );
        if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
            let admin_labor = BrokerLabor::load(config, broker);
            let settled = broker_value(config, broker, comptime!(BrokerField::SettledBefore));
            let reserved = broker_value(config, broker, comptime!(BrokerField::ReservedOrders));
            write(
                config,
                broker,
                admin_labor.administration(0, settled + reserved) as u32,
                comptime!(Column::Administration),
            );
        }
        if !equal(used, zero()) {
            let mut ledger = Ledger::new(&mut input.state, config);
            let labor = BrokerLabor::load(config, broker);
            let prior = broker_value(config, broker, comptime!(BrokerField::SettledBefore));
            let orders = broker_value(config, broker, comptime!(BrokerField::ReservedOrders));
            let admin = labor.administration(prior, orders) as u32;
            let open = ledger.value(Field::RetailOpen, broker);
            ledger.set(Field::RetailOpen, broker, minus(open, ticks(admin, 0)));
            ledger.increase_at(
                &input.control,
                relationships::field(config, comptime!(CommercialAccount::BrokerageUnits)),
                broker,
                used,
            );
        }
    }
}

#[cube]
pub(super) fn save_fallback(config: &EconomyConfig, buyer: u32, score: Ticks) {
    write(
        config,
        buyer,
        score.extract(LOW_WORD),
        comptime!(Column::FallbackLow),
    );
    write(
        config,
        buyer,
        score.extract(HIGH_WORD),
        comptime!(Column::FallbackHigh),
    );
}

#[cube]
pub(super) fn fallback_score(config: &EconomyConfig, buyer: u32) -> Ticks {
    ticks(
        read(config, buyer, comptime!(Column::FallbackLow)),
        read(config, buyer, comptime!(Column::FallbackHigh)),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeldOffer {
    Save,
    Restore,
}

#[cube]
fn transfer_offer(config: &EconomyConfig, buyer: u32, #[comptime] action: HeldOffer) {
    for field in 0..comptime!(OFFER_WORDS) {
        let live = firm_field(config, buyer, comptime!(Column::Venue as usize) + field);
        let held = firm_field(config, buyer, comptime!(HELD) + field);
        match comptime!(action) {
            HeldOffer::Save => config.price_table[held].store(config.price_table[live].load()),
            HeldOffer::Restore => config.price_table[live].store(config.price_table[held].load()),
        };
    }
}

#[cube]
fn held_value(config: &EconomyConfig, buyer: u32, #[comptime] field: Column) -> u32 {
    config.price_table[firm_field(
        config,
        buyer,
        comptime!(HELD + field as usize - Column::Venue as usize),
    )]
    .load()
}

#[cube]
fn held_score(config: &EconomyConfig, buyer: u32) -> Ticks {
    let mut score = ticks(u32::MAX, u32::MAX);
    if held_value(config, buyer, comptime!(Column::Venue)) < config.actors {
        let amount = held_value(config, buyer, comptime!(Column::QuantityLow));
        let target = ticks(
            read(config, buyer, comptime!(Column::PriceTarget)),
            read(config, buyer, comptime!(Column::PriceTargetHigh)),
        );
        score = ticks(
            held_value(config, buyer, comptime!(Column::UnitScore)),
            positive(
                target,
                congestion::expected(
                    ticks(amount, 0),
                    held_value(config, buyer, comptime!(Column::Risk)),
                ),
            )
            .extract(LOW_WORD),
        );
    }
    score
}

#[cube]
fn release(config: &EconomyConfig, broker: u32, amount: u32) {
    if broker < config.actors && amount > 0 {
        config.commercial().brokers[broker_field(config, broker, comptime!(BrokerField::Reserved))]
            .fetch_sub(amount);
        config.commercial().brokers
            [broker_field(config, broker, comptime!(BrokerField::ReservedOrders))]
        .fetch_sub(1);
    }
}

#[cube]
pub(super) fn queue_shortfalls(input: &SearchInput) {
    let config = &input.config;
    let mut slot = grid_position() as u32;
    let count = input.control[SEARCHES_WORD].load();
    while slot < count {
        let buyer = input.searches[slot as usize];
        if buyer >= config.first_firm {
            let broker = read(config, buyer, comptime!(Column::Matched));
            let allocated = read(config, buyer, comptime!(Column::QuantityLow));
            if broker < config.actors
                && allocated < read(config, buyer, comptime!(Column::RequestQuantity))
            {
                if lt(quoted_score(config, buyer), fallback_score(config, buyer)) {
                    transfer_offer(config, buyer, comptime!(HeldOffer::Save));
                } else {
                    release(config, broker, allocated);
                    if comptime!(
                        input.program.commercial_metrics == configuration::Feature::Enabled
                    ) {
                        write(config, buyer, allocated, comptime!(Column::EarlyRelease));
                    }
                }
                write(config, buyer, NO_ACTOR, comptime!(Column::Matched));
                write(config, buyer, NO_ACTOR, comptime!(Column::Venue));
                write(
                    config,
                    buyer,
                    comptime!(DiscoveryPlan::Retry as u32),
                    comptime!(Column::DiscoveryPlan),
                );
                let index = config.price_table[base(config) + comptime!(RETRY_COUNT)].fetch_add(1);
                config.price_table[queue(config) + index as usize].store(buyer);
            }
        }
        slot += grid_cubes() as u32 * CUBE_DIM;
    }
}

#[cube]
pub(super) fn retry_capacity(input: &SearchInput) {
    let config = &input.config;
    let mut slot = grid_position() as u32;
    while retries(config) > 0 && slot < config.brokers {
        let broker = broker_at(config, slot);
        let row = broker_row(config, broker);
        let original = config.commercial().brokers
            [row + comptime!(BrokerField::RequestCount as usize)]
        .exchange(0);
        config.commercial().brokers[row + comptime!(BrokerField::InitialRequests as usize)]
            .store(original);
        config.commercial().brokers[row + comptime!(BrokerField::RequestHead as usize)]
            .store(NO_ACTOR);
        let committed = broker_value(config, broker, comptime!(BrokerField::Reserved));
        let labor = BrokerLabor::load(config, broker);
        let reserved = broker_value(config, broker, comptime!(BrokerField::ReservedOrders));
        let used = committed + labor.administration(labor.prior_orders, reserved) as u32;
        config.commercial().brokers[row + comptime!(BrokerField::PriorOrders as usize)]
            .store(labor.prior_orders + reserved);
        config.commercial().brokers[row + comptime!(BrokerField::Capacity as usize)]
            .store(labor.capacity - used);
        let available = BrokerLabor::load(config, broker);
        let quoted = available.grant(0, 0, available.capacity);
        config.commercial().brokers[row + comptime!(BrokerField::QuotedUnits as usize)]
            .store(quoted);
        if quoted == 0 {
            config.commercial().brokers[active_brokers(config) + (slot / 32) as usize]
                .fetch_and(!(1u32 << (slot % 32)));
        }
        slot += grid_cubes() as u32 * CUBE_DIM;
    }
}

#[cube]
pub(super) fn publish(input: &mut SearchInput) {
    let config = &input.config;
    let mut slot = grid_position() as u32;
    let count = input.control[SEARCHES_WORD].load();
    while slot < count {
        let buyer = input.searches[slot as usize];
        if buyer >= config.first_firm
            && (read(config, buyer, comptime!(Column::Matched)) < config.actors
                || read(config, buyer, comptime!(Column::DiscoveryPlan))
                    == comptime!(DiscoveryPlan::Retry as u32))
        {
            let at = buyer as usize * ProposalLayout::WORDS;
            let actors = ActorTable::new(&input.actors);
            let fresh = read(config, buyer, comptime!(Column::Matched));
            let held = held_value(config, buyer, comptime!(Column::Venue));
            let fallback = fallback_score(config, buyer);
            let incumbent = held_score(config, buyer);
            let mut chosen = u32::new(comptime!(i64::from(NO_ACTOR)));
            if fresh < config.actors
                && lt(quoted_score(config, buyer), minimum(fallback, incumbent))
            {
                chosen = fresh;
            } else {
                let amount = quantity(config, buyer).extract(LOW_WORD);
                release(config, fresh, amount);
                if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled)
                    && fresh < config.actors
                {
                    write(config, buyer, amount, comptime!(Column::FreshRelease));
                }
                if held < config.actors && lt(incumbent, fallback) {
                    chosen = held;
                    transfer_offer(config, buyer, comptime!(HeldOffer::Restore));
                }
            }
            if chosen != held {
                if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled)
                    && held < config.actors
                {
                    write(
                        config,
                        buyer,
                        held_value(config, buyer, comptime!(Column::QuantityLow)),
                        comptime!(Column::HeldRelease),
                    );
                }
                release(
                    config,
                    held,
                    held_value(config, buyer, comptime!(Column::QuantityLow)),
                );
            }
            write(config, buyer, chosen, comptime!(Column::Matched));
            if chosen < config.actors {
                let seller = read(config, buyer, comptime!(Column::Seller));
                MarketProposal {
                    peer: seller,
                    quantity: quantity(config, buyer),
                    trip: actors.distance(buyer, seller),
                }
                .store(&mut input.proposals, buyer);
            }
            let seller = input.proposals[at + ProposalLayout::ACTOR];
            if seller != NO_ACTOR {
                let amount = ticks(
                    input.proposals[at + ProposalLayout::QUANTITY_LOW],
                    input.proposals[at + ProposalLayout::QUANTITY_HIGH],
                );
                record_purchase(
                    config,
                    &actors,
                    &mut input.searches,
                    &input.successes,
                    &input.control,
                    &input.parameters,
                    buyer,
                    &railway::DeliveryRequest {
                        buyer,
                        seller,
                        trip: input.proposals[at + ProposalLayout::DISTANCE],
                        buyer_access: BuyerLocation::new(&actors, config, buyer).access,
                    },
                    amount,
                    comptime!(input.program.collection),
                );
            }
        }
        slot += (grid_cubes() as u32) * CUBE_DIM;
    }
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

pub(in crate::simulation) fn pending_seller_retries(
    simulation: &mut Simulation,
) -> anyhow::Result<usize> {
    use crate::domain::wholesale;
    let config = &simulation.config;
    let firms = (config.actors - config.first_firm) as usize;
    let base = wholesale::TRIP_FARES
        + wholesale::fare_words(config.search_radius)
        + wholesale::quote_words(firms);
    let start = simulation
        .profiling(ProfileChannel::Recovery)
        .then(std::time::Instant::now);
    let retry = simulation
        .device
        .read_range(&config.price_table, base + SELLER_RETRIES, 1)?;
    simulation.readback_bytes += size_of::<u32>() as u64;
    if let Some(start) = start {
        eprintln!(
            "RECOVERY_READ day={} ns={}",
            simulation.day + 1,
            start.elapsed().as_nanos()
        );
    }
    Ok(retry[0] as usize)
}

pub(in crate::simulation) fn schedule_seller_retries(simulation: &Simulation, count: usize) {
    let config = &simulation.config;
    let device = &simulation.device;
    prepare_seller_retries::launch(
        &device.client,
        CubeCount::Static(config.actors.div_ceil(device.workgroup).clamp(1, 32), 1, 1),
        CubeDim::new_1d(device.workgroup),
        config.launch(),
        simulation.work.proposals.buffer_arg(),
        simulation.work.scratch.buffer_arg(),
        simulation.control.buffer_arg(),
        count as u32,
    );
    orders::prepare_dispatch(
        &simulation.device,
        &simulation.control,
        &simulation.searches.dispatches,
        config.actors as usize,
    );
}

pub(in crate::simulation) fn route_books(
    config: &configuration::Configuration,
    good: Good,
) -> std::ops::Range<usize> {
    let firms = (config.actors - config.first_firm) as usize;
    let brokers = config.broker_directory.actors.len();
    let directory = broker_map_words(firms) + REGIONS + 1;
    let region_offsets = directory + brokers + 2 * brokers.div_ceil(32);
    let masks = region_offsets + REGIONS + 1 + brokers;
    let start = masks + brokers + brokers * (LIVE_WORDS + (good as usize - 1) * CACHE_WORDS);
    start..start + brokers * CACHE_WORDS
}

#[cube(launch)]
fn invalidate_firm_topology(config: EconomyConfig) {
    let firm = config.first_firm + grid_position() as u32;
    if firm < config.actors {
        invalidate_topology(&config, firm);
    }
}

pub(in crate::simulation) fn invalidate_topology_everywhere(simulation: &Simulation) {
    let count = (simulation.config.actors - simulation.config.first_firm) as usize;
    if count > 0 {
        invalidate_firm_topology::launch(
            &simulation.device.client,
            simulation.device.count(count),
            CubeDim::new_1d(simulation.device.workgroup),
            simulation.config.launch(),
        );
    }
}

#[cube(launch)]
fn prepare_seller_retries(
    config: EconomyConfig,
    proposals: &mut [u32],
    scratch: &[u32],
    control: &[Atomic<u32>],
    retries: u32,
) {
    let source = config.price_table[base(&config) + comptime!(SELLER_SOURCE)].load();
    let count = control[CONSTRUCTED_EVENTS_WORD].load();
    let mut slot = grid_position() as u32;
    while slot < count {
        let actor = scratch[(source + config.actors + slot) as usize];
        proposals[actor as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR] = NO_ACTOR;
        slot += grid_cubes() as u32 * CUBE_DIM;
    }
    if grid_position() == 0 {
        control[orders::PREPARATION_ACTORS_WORD].store(retries);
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
    let dim = CubeDim::new_1d(device.workgroup);
    let brokers = simulation.config.broker_directory.actors.len();
    let (lanes, groups) = match (device.capabilities.plane_width(), parameters.market) {
        (PlaneWidth::Fixed(32), MarketFlag::Input(InputMarket::Other)) => (
            pricing::SearchLanes::Plane,
            parameters.count.div_ceil(device.workgroup).clamp(1, 1024),
        ),
        _ => (
            pricing::SearchLanes::Single,
            parameters.count.div_ceil(device.workgroup).clamp(1, 64),
        ),
    };
    let groups = CubeCount::Static(groups, 1, 1);
    let window = profile.start(device);
    complete::launch(
        &device.client,
        groups,
        dim,
        simulation.state.buffer_arg(),
        simulation.actors.buffer_arg(),
        simulation.config.commercial_launch(),
        simulation.work.proposals.buffer_arg(),
        simulation.work.scratch.buffer_arg(),
        simulation.control.buffer_arg(),
        parameters.launch(),
        simulation.searches.requests.buffer_arg(),
        recovery,
        metrics,
        lanes,
    );
    profile.end(device, window, "BROKER", "SettleOrdersAndRelationships");
    let window = profile.start(device);
    if brokers > 0 && simulation.config.commercial_networks == CommercialNetworks::Enabled {
        post_commissions::launch(
            &device.client,
            device.count(brokers),
            dim,
            simulation.state.buffer_arg(),
            simulation.config.commercial_launch(),
            simulation.control.buffer_arg(),
        );
    }
    profile.end(device, window, "BROKER", "PostCommissionsAndRelease");
}

#[cube(launch)]
fn complete(
    state: &mut [u32],
    actors: &[u32],
    mut config: EconomyConfig,
    proposals: &[u32],
    scratch: &mut [u32],
    control: &[Atomic<u32>],
    mut parameters: EconomyParameters,
    searches: &mut [u32],
    #[comptime] recovery: SellerRecovery,
    #[comptime] metrics: configuration::Feature,
    #[comptime] lanes: pricing::SearchLanes,
) {
    parameters.refresh(&mut config);
    if comptime!(recovery == SellerRecovery::Collect) && grid_position() == 0 {
        config.price_table[base(&config) + comptime!(SELLER_SOURCE)].store(parameters.sort_source);
    }
    let width = comptime!(match lanes {
        pricing::SearchLanes::Single => 1u32,
        pricing::SearchLanes::Plane => pricing::SEARCH_PLANE,
    });
    let mut lead = true;
    if comptime!(lanes == pricing::SearchLanes::Plane) {
        lead = UNIT_POS_PLANE == 0;
    }
    let mut slot = grid_position() as u32 / width;
    let count = control[CONSTRUCTED_EVENTS_WORD].load();
    let mut clear = control[FAULT_WORD].load() == 0;
    if comptime!(lanes == pricing::SearchLanes::Plane) {
        clear = plane_all(clear);
    }
    while slot < count && clear {
        let buyer = scratch[(parameters.sort_source + parameters.count + slot) as usize];
        if buyer >= config.first_firm && buyer < config.actors {
            let status = KernelEventStatus::load(scratch, 4 * parameters.count + buyer);
            let at = buyer as usize * ProposalLayout::WORDS;
            let seller = proposals[at + ProposalLayout::ACTOR];
            let shipped = select(
                status.contains(comptime!(EventStatus::Accepted)),
                ticks(
                    proposals[at + ProposalLayout::QUANTITY_LOW],
                    proposals[at + ProposalLayout::QUANTITY_HIGH],
                ),
                zero(),
            );
            if lead
                && seller < config.actors
                && (seller >= config.first_firm
                    || congestion::household_good(parameters.traded_good()))
            {
                congestion::observe(
                    &config,
                    seller,
                    parameters.traded_good(),
                    parameters.day,
                    shipped,
                    unfilled_units(&config, buyer, seller),
                    control,
                );
            }
            if lead && read(&config, buyer, comptime!(Column::Shortfall)) != 0 {
                if comptime!(recovery == SellerRecovery::Collect) {
                    let retry =
                        config.price_table[base(&config) + comptime!(SELLER_RETRIES)].fetch_add(1);
                    searches[(5 * config.actors + retry) as usize] = buyer;
                }
                relationships::missed(
                    &config,
                    buyer,
                    read(&config, buyer, comptime!(Column::FailedSeller)),
                    parameters.traded_good(),
                    parameters.day,
                );
            }
            if status.contains(comptime!(EventStatus::Accepted)) {
                let at = buyer as usize * ProposalLayout::WORDS;
                let seller = proposals[at + ProposalLayout::ACTOR];
                let amount = ticks(
                    proposals[at + ProposalLayout::QUANTITY_LOW],
                    proposals[at + ProposalLayout::QUANTITY_HIGH],
                );
                let good = parameters.traded_good();
                let actor_table = ActorTable::new(actors);
                let terms =
                    household_production::TradeFields::new(&actor_table, &config, seller, good);
                let mut ledger = Ledger::new(state, &config);
                let ask = ledger.number_at(terms.price, seller);
                let value = times(amount, ask).value;
                Relationship::record(
                    &config,
                    buyer,
                    seller,
                    relationships::code(good, comptime!(Connection::Supplier)),
                    parameters.day,
                    amount,
                    value,
                    comptime!(lanes),
                );
                let broker = read(&config, buyer, comptime!(Column::Matched));
                if comptime!(metrics == configuration::Feature::Enabled) && lead {
                    let known = select(
                        broker < config.actors,
                        broker == read(&config, buyer, comptime!(Column::KnownVenue)),
                        seller == read(&config, buyer, comptime!(Column::DirectSeller)),
                    );
                    write(
                        &config,
                        buyer,
                        1 + u32::cast_from(known),
                        comptime!(Column::Settled),
                    );
                }
                if broker < config.actors {
                    relationships::record_broker(
                        &config,
                        buyer,
                        broker,
                        good,
                        parameters.day,
                        amount,
                        value,
                        comptime!(lanes),
                    );
                }
                if comptime!(config.commercial_networks == CommercialNetworks::Enabled)
                    && broker < config.actors
                    && lead
                {
                    let row = broker_row(&config, broker);
                    config.commercial().brokers[row + comptime!(BrokerField::Customers as usize)]
                        .fetch_add(1);
                    config.commercial().brokers
                        [row + comptime!(BrokerField::SettledUnits as usize)]
                    .fetch_add(quantity(&config, buyer).extract(LOW_WORD));
                    let net = quoted_charge(&config, buyer);
                    let income = Referral::distribute(&config, buyer, net, control);
                    credit(&config, broker, income, control);
                    let row = relationships::portfolio(&config, broker);
                    let history = &config.commercial().portfolios;
                    accumulate(
                        history,
                        row + comptime!(crate::domain::commerce::TURNOVER),
                        value,
                        control,
                    );
                    if !equal(income, net) {
                        accumulate(
                            history,
                            row + comptime!(crate::domain::commerce::REFERRAL_EXPENSE),
                            minus(net, income),
                            control,
                        );
                    }
                    let fee = unit_fee(net, amount);
                    if fee > 0 {
                        for input in 0..2u32 {
                            if ledger.number_at(comptime!(Field::FirstInput as u32) + input, buyer)
                                == good
                            {
                                ledger.increase_at(
                                    control,
                                    comptime!(Field::FirstInputCost as u32) + input,
                                    buyer,
                                    ticks(fee, 0),
                                );
                            }
                        }
                        if pricing::merchant(&ledger, buyer) {
                            let field = pricing::cost_field(
                                &config,
                                ActorTable::new(actors).kind(buyer).output(),
                                good,
                            );
                            ledger.increase_at(control, field, buyer, ticks(fee, 0));
                        }
                    }
                }
            }
        }
        slot += (grid_cubes() as u32) * CUBE_DIM / width;
        clear = control[FAULT_WORD].load() == 0;
        if comptime!(lanes == pricing::SearchLanes::Plane) {
            clear = plane_all(clear);
        }
    }
}

#[cube]
fn credit(config: &EconomyConfig, broker: u32, fee: Ticks, control: &[Atomic<u32>]) {
    accumulate(
        &config.commercial().brokers,
        broker_field(config, broker, comptime!(BrokerField::CreditLow)),
        fee,
        control,
    );
}

#[cube]
fn accumulate(words: &[Atomic<u32>], at: usize, value: Ticks, control: &[Atomic<u32>]) {
    let low = value.extract(LOW_WORD);
    let previous = words[at].fetch_add(low);
    let high = value.extract(HIGH_WORD);
    let carry = u32::cast_from(low > u32::MAX - previous);
    let old = words[at + 1].fetch_add(high + carry);
    if high + carry < high || high + carry > u32::MAX - old {
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
    }
}

#[cube(launch)]
fn post_commissions(state: &mut [u32], config: EconomyConfig, control: &[Atomic<u32>]) {
    let slot = grid_position() as u32;
    if slot < config.brokers && control[FAULT_WORD].load() == 0 {
        let broker = broker_at(&config, slot);
        let fee = ticks(
            broker_value(&config, broker, comptime!(BrokerField::CreditLow)),
            broker_value(&config, broker, comptime!(BrokerField::CreditHigh)),
        );
        let mut ledger = Ledger::new(state, &config);
        let settled = broker_value(&config, broker, comptime!(BrokerField::Customers));
        let prior = broker_value(&config, broker, comptime!(BrokerField::SettledBefore));
        let orders = broker_value(&config, broker, comptime!(BrokerField::ReservedOrders));
        if orders > settled {
            let labor = BrokerLabor::load(&config, broker);
            let refund = labor.administration(prior, orders) - labor.administration(prior, settled);
            ledger.increase(control, Field::RetailOpen, broker, ticks(refund as u32, 0));
        }
        relationships::count_customers(&config, broker, settled);
        let released = broker_value(&config, broker, comptime!(BrokerField::Reserved))
            - broker_value(&config, broker, comptime!(BrokerField::SettledUnits));
        if released > 0 {
            let field = relationships::field(&config, comptime!(CommercialAccount::BrokerageUnits));
            let reserved = ledger.value_at(field, broker);
            ledger.set_at(field, broker, minus(reserved, ticks(released, 0)));
        }
        if !equal(fee, zero()) {
            ledger.increase(control, Field::Cash, broker, fee);
            ledger.increase(control, Field::BusinessRevenue, broker, fee);
            ledger.increase_at(
                control,
                relationships::field(&config, comptime!(CommercialAccount::Commission)),
                broker,
                fee,
            );
        }
    }
}

pub(in crate::simulation) fn begin_day(simulation: &Simulation) {
    if matches!(
        simulation.config.commercial_networks,
        CommercialNetworks::Enabled
    ) {
        let device = &simulation.device;
        clear_accounts::launch(
            &device.client,
            device.count(simulation.config.broker_directory.actors.len()),
            CubeDim::new_1d(device.workgroup),
            simulation.state.buffer_arg(),
            simulation.config.commercial_launch(),
        );
    }
}

#[cube(launch)]
fn clear_accounts(state: &mut [u32], config: EconomyConfig) {
    let slot = grid_position() as u32;
    if slot < config.brokers {
        let actor = broker_at(&config, slot);
        let mut ledger = Ledger::new(state, &config);
        let units = relationships::field(&config, comptime!(CommercialAccount::BrokerageUnits));
        let revenue = relationships::field(&config, comptime!(CommercialAccount::Commission));
        let used = ledger.value_at(units, actor);
        let open = max(native(ledger.value(Field::RetailOpen, actor)), 1);
        let used_units = min(native(used), open);
        let pressure = if used_units <= u64::MAX / 1000 {
            u32::cast_from(used_units * 1000 / open)
        } else {
            u32::cast_from(used_units / (open / 1000))
        };
        relationships::adjust_rate(&ledger, actor, min(pressure, 1000), used);
        ledger.set_at(units, actor, zero());
        ledger.set_at(revenue, actor, zero());
    }
}

pub(in crate::simulation) fn allocation_results(
    simulation: &Simulation,
) -> anyhow::Result<Vec<u32>> {
    let config = &simulation.config;
    let firms = (config.actors - config.first_firm) as usize;
    let base = crate::domain::wholesale::TRIP_FARES
        + crate::domain::wholesale::fare_words(config.search_radius)
        + crate::domain::wholesale::quote_words(firms);
    let encoded = simulation.device.read_range(
        &config.price_table,
        base + HEADER,
        firms.next_multiple_of(FIRM_LANES) * FIRM_WORDS,
    )?;
    let mut result: Vec<_> = (0..firms)
        .flat_map(|slot| (0..FIRM_WORDS).map(move |field| firm_word(slot, field)))
        .map(|index| encoded[index])
        .collect();
    let n = config.broker_directory.actors.len();
    if n > 0 {
        let brokers = simulation.device.read_range(
            &config.broker_table,
            config.broker_table.meta.num_elements() - n * BROKER_WORDS,
            n * LIVE_WORDS,
        )?;
        for row in brokers.chunks_exact(LIVE_WORDS) {
            result.extend([
                row[BrokerField::Reserved as usize],
                row[BrokerField::ReservedOrders as usize],
            ]);
        }
    }
    Ok(result)
}

pub(in crate::simulation) fn report(
    simulation: &Simulation,
    market: crate::domain::Market,
    round: usize,
) -> anyhow::Result<u64> {
    use crate::domain::wholesale;
    let config = &simulation.config;
    let firms = (config.actors - config.first_firm) as usize;
    let base = wholesale::TRIP_FARES
        + wholesale::fare_words(config.search_radius)
        + wholesale::quote_words(firms);
    let words = simulation.device.read_range(
        &config.price_table,
        base + DISCOVERY_COUNT,
        HEADER - DISCOVERY_COUNT + firms.next_multiple_of(FIRM_LANES) * FIRM_WORDS,
    )?;
    let (mut settled, mut known, mut listings, mut settled_listings) = (0u64, 0u64, 0u64, 0u64);
    let mut requests = Vec::new();
    let mut releases = [0u64; 3];
    let mut decisions = [[0u64; 3]; 32];
    let mut rejected_orders = 0u64;
    let mut partial_orders = 0u64;
    for slot in 0..firms {
        let row =
            |column: Column| words[HEADER - DISCOVERY_COUNT + firm_word(slot, column as usize)];
        let status = row(Column::Settled);
        let inspected = u64::from(row(Column::ListingsEvaluated));
        for (sum, col) in releases.iter_mut().zip([
            Column::EarlyRelease,
            Column::FreshRelease,
            Column::HeldRelease,
        ]) {
            *sum += u64::from(row(col));
        }
        if let Some(index) = row(Column::SellerDecision).checked_sub(1) {
            let bucket = &mut decisions[index as usize];
            bucket[0] += 1;
            let authorized = row(Column::AuthorizedUnits);
            let filled = match status {
                0 => 0,
                _ => row(Column::QuantityLow),
            };
            bucket[1] += u64::from(authorized);
            bucket[2] += u64::from(filled);
            rejected_orders += u64::from(filled == 0);
            partial_orders += u64::from(filled > 0 && filled < authorized);
        }
        listings += inspected;
        if status > 0 {
            settled += 1;
            known += u64::from(status == 2);
            settled_listings += inspected;
        }
    }
    let n = config.broker_directory.actors.len();
    let broker_words = match n {
        0 => Vec::new(),
        _ => simulation.device.read_range(
            &config.broker_table,
            config.broker_table.meta.num_elements() - n * BROKER_WORDS,
            n * LIVE_WORDS,
        )?,
    };
    let mut reserved = 0u64;
    let mut filled = 0u64;
    let mut customers = 0u64;
    let mut initial_sizes = Vec::new();
    let mut retry_groups = 0;
    let mut large_retry_groups = 0;
    let mut large_retry_requests = 0u64;
    let mut max_retry_group = 0;
    let mut rebuilt = 0u64;
    for row in broker_words.chunks_exact(LIVE_WORDS) {
        rebuilt += u64::from(row[BrokerField::RebuiltPasses as usize]);
        let retry = row[BrokerField::RequestCount as usize];
        let initial = match words[RETRY_COUNT - DISCOVERY_COUNT] {
            0 => retry,
            _ => row[BrokerField::InitialRequests as usize],
        };
        if initial > 0 {
            initial_sizes.push(initial);
        }
        if words[RETRY_COUNT - DISCOVERY_COUNT] > 0 && retry > 0 {
            retry_groups += 1;
            max_retry_group = max_retry_group.max(retry);
            if retry >= 256 {
                large_retry_groups += 1;
                large_retry_requests += u64::from(retry);
            }
        }
        let count =
            row[BrokerField::InitialRequests as usize] + row[BrokerField::RequestCount as usize];
        if count > 0 {
            requests.push(count);
        }
        reserved += u64::from(row[BrokerField::Reserved as usize]);
        filled += u64::from(row[BrokerField::SettledUnits as usize]);
        customers += u64::from(row[BrokerField::Customers as usize]);
    }
    requests.sort_unstable();
    let median = requests.get(requests.len() / 2).copied().unwrap_or(0);
    let max = requests.last().copied().unwrap_or(0);
    let total: u64 = requests.iter().map(|&count| u64::from(count)).sum();
    let [early_release, fresh_release, held_release] = releases;
    let publish_release = fresh_release + held_release;
    let gross_allocated = reserved + early_release + publish_release;
    let authorized_orders: u64 = decisions.iter().map(|d| d[0]).sum();
    let authorized_units: u64 = decisions.iter().map(|d| d[1]).sum();
    let rejected_units = authorized_units - decisions.iter().map(|d| d[2]).sum::<u64>();
    let affected = |mask: usize| {
        decisions
            .iter()
            .enumerate()
            .filter(|(i, _)| i & mask != 0)
            .map(|(_, d)| d[0])
            .sum::<u64>()
    };
    let inventory = affected(SellerConstraint::Inventory as usize);
    let freight_rejections = affected(SellerConstraint::FreightFunds as usize);
    let handling = affected(SellerConstraint::Handling as usize);
    let displaced = affected(SellerConstraint::Brokerage as usize);
    let protected = affected(SellerConstraint::ProtectedStock as usize);
    let stock_rejections = affected(!(SellerConstraint::FreightFunds as usize));
    let seller_retry_buyers = words[SELLER_RETRIES - DISCOVERY_COUNT];
    let initial_groups = initial_sizes.len();
    let max_initial_group = initial_sizes.iter().copied().max().unwrap_or(0);
    let initial_gt32 = initial_sizes.iter().filter(|&&n| n > 32).count();
    eprintln!(
        "COMMERCIAL {market:?} {round} known={known} settled={settled} referral_passes={} referral_rebuilds={rebuilt} discovery={} retries={} listings={listings} settled_listings={settled_listings} retry_groups={retry_groups} max_retry_group={max_retry_group} retry_groups_ge256={large_retry_groups} retry_requests_ge256={large_retry_requests} retry_requests={} requesting_brokers={} requests={total} median_requests={median} max_requests={max} reserved={reserved} filled={filled} brokered_orders={customers} seller_authorized_orders={authorized_orders} seller_authorized_units={authorized_units} seller_rejected_orders={rejected_orders} seller_rejected_units={rejected_units} seller_partial_orders={partial_orders} seller_retry_buyers={seller_retry_buyers} physical_shortfalls={inventory} handling_shortfalls={handling} brokerage_displacements={displaced} protected_stock_shortfalls={protected} initial_groups={initial_groups} max_initial_group={max_initial_group} initial_groups_gt32={initial_gt32} stock_rejections={stock_rejections} freight_funds_rejections={freight_rejections} gross_allocated_units={gross_allocated} early_released_units={early_release} publish_released_units={publish_release} fresh_released_units={fresh_release} held_released_units={held_release}",
        n * 3,
        words[0],
        words[1],
        words[RETRY_REQUESTS - DISCOVERY_COUNT],
        requests.len(),
    );
    Ok(((words.len() + broker_words.len()) * size_of::<u32>()) as u64)
}
