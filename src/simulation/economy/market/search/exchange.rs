use super::{
    relationships::{self, Connection, Relationship},
    *,
};
use crate::domain::{
    CommercialAccount,
    commerce::PORTFOLIO_SLOTS,
    enterprise::{CommercialNetworks, EnterpriseState},
};
use crate::simulation::{Simulation, storage::flags::FAULT_WORD};

const REGIONS: usize = crate::domain::wholesale::REGIONS;
const LISTINGS: usize = 8;
const DIRECT_LISTINGS: usize = 4;
const LISTING_WORDS: usize = 7;
const STORED_LISTINGS: usize = LISTINGS + DIRECT_LISTINGS;
const MARKET_GOOD: usize = REGIONS;
const DISCOVERY_COUNT: usize = MARKET_GOOD + 1;
const REGION_COUNTS: usize = DISCOVERY_COUNT + 1;
const REGION_ENDS: usize = REGION_COUNTS + REGIONS;
const HEADER: usize = REGION_ENDS + REGIONS;

mod allocation;
pub(in crate::simulation) use allocation::{BrokerOrders, RequestPass};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Column {
    DirectorySlot,
    Region,
    Head,
    Capacity,
    Committed,
    Venue,
    Seller,
    Parent,
    ParentSecond,
    ParentThird,
    Ask,
    Rate,
    Next,
    QuantityLow,
    QuantityHigh,
    UnitScore,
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
    DiscoveryVenue,
    DiscoverySeller,
    DiscoveryParent,
    DiscoveryParentSecond,
    DiscoveryParentThird,
    DiscoveryAsk,
    DiscoveryQuantity,
    DiscoveryPrice,
    DiscoveryTarget,
    PriceTarget,
    KnownVenue,
    ListingsEvaluated,
    Settled,
    RequestCount,
    AlternateCount,
    RequestHead,
    AlternateHead,
    RequestNext,
    RequestQuantity,
    CreditLow,
    CreditHigh,
}

const COLUMNS: usize = Column::CreditHigh as usize + 1;
const FIRM_WORDS: usize = COLUMNS + STORED_LISTINGS * LISTING_WORDS;

pub(in crate::simulation) fn words(networks: CommercialNetworks, firms: usize) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        CommercialNetworks::Enabled => HEADER + (FIRM_WORDS + 2) * firms.next_multiple_of(256),
    }
}

#[cube]
fn base(config: &EconomyConfig) -> usize {
    let firms = config.actors - config.first_firm;
    comptime!(crate::domain::wholesale::TRIP_FARES + 1 + REGIONS * REGIONS)
        + config.search_radius as usize
        + (ceildiv(firms, 256) * 256) as usize * comptime!(crate::domain::wholesale::QUOTE_WORDS)
}

#[cube]
pub(super) fn portfolio_base(config: &EconomyConfig) -> usize {
    base(config)
        + comptime!(HEADER)
        + (ceildiv(config.actors - config.first_firm, 256) * 256) as usize
            * comptime!(FIRM_WORDS + 2)
}

pub(in crate::simulation) fn applies(
    networks: CommercialNetworks,
    market: crate::domain::Market,
) -> bool {
    matches!(networks, CommercialNetworks::Enabled)
        && matches!(market, crate::domain::Market::Input(good)
            if !matches!(good, Good::Construction | Good::Housing | Good::Railway))
}

#[cube]
fn row(config: &EconomyConfig, firm: u32) -> usize {
    base(config) + comptime!(HEADER) + (firm - config.first_firm) as usize * comptime!(FIRM_WORDS)
}

#[cube]
fn directory(config: &EconomyConfig) -> usize {
    base(config)
        + comptime!(HEADER)
        + (ceildiv(config.actors - config.first_firm, 256) * 256) as usize * comptime!(FIRM_WORDS)
}

#[cube]
fn queue(config: &EconomyConfig) -> usize {
    directory(config) + (ceildiv(config.actors - config.first_firm, 256) * 256) as usize
}

#[cube]
fn read(config: &EconomyConfig, firm: u32, #[comptime] column: Column) -> u32 {
    config.price_table[row(config, firm) + comptime!(column as usize)].load()
}

#[cube]
fn write(config: &EconomyConfig, firm: u32, value: u32, #[comptime] column: Column) {
    config.price_table[row(config, firm) + comptime!(column as usize)].store(value);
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

#[cube]
fn commission(ask: u32, amount: Ticks, rate: u32) -> Ticks {
    let gross = times(amount, ask);
    ratio_fixed(gross.value, rate, comptime!(POLICY_SCALE)).value
}

#[cube]
fn unit_fee(fee: Ticks, amount: Ticks) -> u32 {
    let denominator = max(native(amount), 1u64);
    u32::cast_from(native(fee) / denominator)
}

#[cube]
pub(super) fn reset(input: &SearchInput) {
    let slot = ABSOLUTE_POS;
    let config = &input.config;
    let firm = config.first_firm + slot as u32;
    if slot < comptime!(REGIONS) {
        config.price_table[base(config) + comptime!(REGION_COUNTS) + slot].store(0);
    }
    if slot == 0 {
        config.price_table[base(config) + comptime!(DISCOVERY_COUNT)].store(0);
        config.price_table[base(config) + comptime!(MARKET_GOOD)]
            .store(input.parameters.traded_good());
    }
    if firm < config.actors {
        write(config, firm, u32::MAX, comptime!(Column::Region));
        write(config, firm, u32::MAX, comptime!(Column::Head));
        write(config, firm, u32::MAX, comptime!(Column::Capacity));
        write(config, firm, u32::MAX, comptime!(Column::Venue));
        write(config, firm, u32::MAX, comptime!(Column::Matched));
        write(config, firm, u32::MAX, comptime!(Column::DirectSeller));
        write(config, firm, u32::MAX, comptime!(Column::DirectScoreLow));
        write(config, firm, u32::MAX, comptime!(Column::DirectScoreHigh));
        write(config, firm, u32::MAX, comptime!(Column::KnownVenue));
        write(config, firm, u32::MAX, comptime!(Column::DiscoveryVenue));
        write(config, firm, u32::MAX, comptime!(Column::DiscoveryPlan));
        write(config, firm, u32::MAX, comptime!(Column::RequestHead));
        write(config, firm, u32::MAX, comptime!(Column::AlternateHead));
        write(config, firm, 0, comptime!(Column::RequestCount));
        write(config, firm, 0, comptime!(Column::AlternateCount));
        write(config, firm, 0, comptime!(Column::Committed));
        write(config, firm, 0, comptime!(Column::CreditLow));
        write(config, firm, 0, comptime!(Column::CreditHigh));
        if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
            write(config, firm, 0, comptime!(Column::ListingsEvaluated));
            write(config, firm, 0, comptime!(Column::Settled));
        }
        for listing in 0..comptime!(STORED_LISTINGS) {
            config.price_table
                [row(config, firm) + comptime!(COLUMNS) + listing * comptime!(LISTING_WORDS)]
            .store(NO_ACTOR);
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

    fn record(&self, config: &EconomyConfig, buyer: u32, #[comptime] pass: RequestPass) {
        match comptime!(pass) {
            RequestPass::Established => {
                write(config, buyer, self.first, comptime!(Column::Parent));
                write(config, buyer, self.second, comptime!(Column::ParentSecond));
                write(config, buyer, self.third, comptime!(Column::ParentThird));
            }
            RequestPass::Discovery => {
                write(
                    config,
                    buyer,
                    self.first,
                    comptime!(Column::DiscoveryParent),
                );
                write(
                    config,
                    buyer,
                    self.second,
                    comptime!(Column::DiscoveryParentSecond),
                );
                write(
                    config,
                    buyer,
                    self.third,
                    comptime!(Column::DiscoveryParentThird),
                );
            }
        }
    }

    fn discovered(config: &EconomyConfig, buyer: u32) -> Self {
        Referral {
            first: read(config, buyer, comptime!(Column::DiscoveryParent)),
            second: read(config, buyer, comptime!(Column::DiscoveryParentSecond)),
            third: read(config, buyer, comptime!(Column::DiscoveryParentThird)),
        }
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
struct Listing {
    seller: u32,
    referral: Referral,
    ask: u32,
    stock: Ticks,
}

#[cube]
impl Listing {
    fn at(config: &EconomyConfig, broker: u32, slot: u32) -> Self {
        let start =
            row(config, broker) + comptime!(COLUMNS) + slot as usize * comptime!(LISTING_WORDS);
        Listing {
            seller: config.price_table[start].load(),
            referral: Referral {
                first: config.price_table[start + 1].load(),
                second: config.price_table[start + 5].load(),
                third: config.price_table[start + 6].load(),
            },
            ask: config.price_table[start + 2].load(),
            stock: ticks(
                config.price_table[start + 3].load(),
                config.price_table[start + 4].load(),
            ),
        }
    }

    fn store(&self, config: &EconomyConfig, broker: u32, slot: u32) {
        let start =
            row(config, broker) + comptime!(COLUMNS) + slot as usize * comptime!(LISTING_WORDS);
        config.price_table[start].store(self.seller);
        config.price_table[start + 1].store(self.referral.first);
        config.price_table[start + 5].store(self.referral.second);
        config.price_table[start + 6].store(self.referral.third);
        config.price_table[start + 2].store(self.ask);
        config.price_table[start + 3].store(self.stock.extract(LOW_WORD));
        config.price_table[start + 4].store(self.stock.extract(HIGH_WORD));
    }

    fn candidate(
        &self,
        economy: &EconomyView<'_>,
        control: &[Atomic<u32>],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        broker: u32,
        #[comptime] pass: RequestPass,
    ) -> Candidate {
        let config = economy.ledger.config;
        let trip = economy.actors.distance(buyer.id, self.seller);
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
        let rate = relationships::commission_rate(config, broker);
        let maximum_fee = (u64::cast_from(self.ask) * u64::cast_from(rate)
            + comptime!(POLICY_SCALE as u64 - 1))
            / comptime!(POLICY_SCALE as u64);
        let estimated = min(
            u64::cast_from(u32::MAX),
            u64::cast_from(budget) + maximum_fee,
        ) as u32;
        let total = minimum(
            minimum(self.stock, buyer.demand.wanted),
            ticks(remaining(config, broker, comptime!(pass)), 0),
        );
        let bounded = minimum(
            total,
            divide(buyer.demand.purchasing_power, max(estimated, 1)),
        );
        let mut lower = native(bounded);
        let mut upper = native(minimum(
            total,
            divide(buyer.demand.purchasing_power, max(budget, 1)),
        ));
        while lower < upper {
            let amount = lower + (upper - lower + 1) / 2;
            let count = ticks(amount as u32, (amount >> 32) as u32);
            let cost = times(count, budget);
            let sum = plus(cost.value, commission(self.ask, count, rate));
            let funded = cost.faults.is_empty()
                && sum.faults.is_empty()
                && !lt(buyer.demand.purchasing_power, sum.value);
            lower = select(funded, amount, lower);
            upper = select(funded, upper, amount - 1);
        }
        let amount = ticks(lower as u32, (lower >> 32) as u32);
        let fee = unit_fee(commission(self.ask, amount, rate), amount);
        let supply = index::Supply {
            quote: self.ask,
            available: amount,
            offered: !equal(amount, zero()),
            producer: true,
        };
        let mut price = candidates::OfferPrice::delivered(self.ask, &shipment, fee);
        price.budget = budget;
        request.with_broker_price(economy, control, parameters, &supply, &price)
    }
}

#[cube]
pub(super) fn list(input: &mut SearchInput) {
    let config = &input.config;
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors {
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        let ledger = &economy.ledger;
        if pricing::distributor(ledger, broker) && operating(ledger, broker) {
            let spare = capacity(ledger, broker);
            if !equal(spare, zero()) {
                let good = input.parameters.traded_good();
                let own = index::Supply::new(&economy, broker, good);
                let cost = ledger.number_at(
                    pricing::cost_field(config, economy.actors.kind(broker).output(), good),
                    broker,
                );
                let basis = select(cost > 0, cost, config.opening_price(good - 1));
                let inventory = times(
                    minimum(spare, own.available),
                    own.quote - min(own.quote, basis),
                );
                let rate = relationships::commission_rate(config, broker);
                let mut count = 0u32;
                for slot in 0..comptime!(PORTFOLIO_SLOTS as u32) {
                    let relationship =
                        Relationship::at(config, broker, input.parameters.day, slot, good);
                    let seller = relationship.peer;
                    if relationship.code == good
                        && count < comptime!(DIRECT_LISTINGS as u32)
                        && (seller < config.first_firm || operating(ledger, seller))
                    {
                        let supply = index::Supply::new(&economy, seller, good);
                        let revenue =
                            commission(supply.quote, minimum(spare, supply.available), rate);
                        if supply.offered
                            && inventory.faults.is_empty()
                            && lt(inventory.value, revenue)
                        {
                            Listing {
                                seller,
                                referral: Referral::direct(),
                                ask: supply.quote,
                                stock: supply.available,
                            }
                            .store(config, broker, count);
                            count += 1;
                        }
                    }
                }
                write(
                    config,
                    broker,
                    minimum(spare, ticks(u32::MAX - 1, 0)).extract(LOW_WORD),
                    comptime!(Column::Capacity),
                );
            }
        }
    }
}

#[cube]
pub(super) fn share(input: &mut SearchInput, #[comptime] pass: Propagation) {
    let config = &input.config;
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors && read(config, broker, comptime!(Column::Capacity)) != u32::MAX {
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        let good = input.parameters.traded_good();
        let rate = relationships::commission_rate(config, broker);
        let spare = ticks(read(config, broker, comptime!(Column::Capacity)), 0);
        let own = index::Supply::new(&economy, broker, good);
        let basis = economy.ledger.number_at(
            pricing::cost_field(config, economy.actors.kind(broker).output(), good),
            broker,
        );
        let margin = own.quote
            - min(
                own.quote,
                select(basis > 0, basis, config.opening_price(good - 1)),
            );
        let inventory = times(minimum(spare, own.available), margin).value;
        let output = comptime!(match pass {
            Propagation::First | Propagation::Third => DIRECT_LISTINGS as u32,
            Propagation::Second => LISTINGS as u32,
        });
        let end = output + comptime!(DIRECT_LISTINGS as u32);
        let members = comptime!(match pass {
            Propagation::First => DIRECT_LISTINGS as u32,
            _ => LISTINGS as u32,
        });
        let mut slot = u32::new(output as i64);
        for index in 0..comptime!(PORTFOLIO_SLOTS as u32) {
            let relation = Relationship::at(config, broker, input.parameters.day, index, good);
            let other = relation.peer;
            if relation.code == relationships::code(good, comptime!(Connection::Broker))
                && other >= config.first_firm
                && other < config.actors
                && slot < end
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
                        _ => member,
                    };
                    let mut listing = Listing::at(config, other, member);
                    if listing.seller < config.actors
                        && listing.seller != broker
                        && !listing.referral.includes(broker)
                        && slot < end
                    {
                        let mut duplicate = false;
                        for prior in 0..comptime!(DIRECT_LISTINGS as u32) {
                            duplicate |=
                                Listing::at(config, broker, prior).seller == listing.seller;
                        }
                        for prior in output..slot {
                            duplicate |=
                                Listing::at(config, broker, prior).seller == listing.seller;
                        }
                        let gross = commission(listing.ask, minimum(listing.stock, spare), rate);
                        let income = minus(gross, divide_fixed(gross, 4u32));
                        if !duplicate && lt(inventory, income) {
                            listing.referral.third = listing.referral.second;
                            listing.referral.second = listing.referral.first;
                            listing.referral.first = other;
                            listing.store(config, broker, slot);
                            slot += 1;
                        }
                    }
                }
            }
        }
        if comptime!(pass == Propagation::Third) {
            for empty in slot..end {
                Listing {
                    seller: NO_ACTOR,
                    referral: Referral::direct(),
                    ask: 0,
                    stock: zero(),
                }
                .store(config, broker, empty);
            }
        }
    }
}

#[cube]
pub(super) fn count_directory(input: &SearchInput) {
    let config = &input.config;
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors
        && (Listing::at(config, broker, 0).seller < config.actors
            || Listing::at(config, broker, comptime!(DIRECT_LISTINGS as u32)).seller
                < config.actors)
    {
        let actors = ActorTable::new(&input.actors);
        let region = observation::histogram_region(&actors, config, broker);
        let index = config.price_table[base(config) + comptime!(REGION_COUNTS) + region as usize]
            .fetch_add(1);
        write(config, broker, region, comptime!(Column::Region));
        write(config, broker, index, comptime!(Column::DirectorySlot));
    }
}

#[cube]
pub(super) fn directory_ends(input: &SearchInput) {
    let config = &input.config;
    let slot = UNIT_POS as usize;
    let count = config.price_table[base(config) + comptime!(REGION_COUNTS) + slot].load();
    let prefix = parallel::scan_prefix(count, comptime!(input.parameters.scan));
    config.price_table[base(config) + comptime!(REGION_ENDS) + slot].store(prefix.inclusive);
}

#[cube]
pub(super) fn fill_directory(input: &SearchInput) {
    let config = &input.config;
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors {
        let region = read(config, broker, comptime!(Column::Region));
        if region < comptime!(REGIONS as u32) {
            let slot = read(config, broker, comptime!(Column::DirectorySlot));
            let end =
                config.price_table[base(config) + comptime!(REGION_ENDS) + region as usize].load();
            let count = config.price_table
                [base(config) + comptime!(REGION_COUNTS) + region as usize]
                .load();
            config.price_table[directory(config) + (end - count + slot) as usize].store(broker);
        }
    }
}

#[derive(CubeType)]
struct RequestChoice {
    venue: u32,
    seller: u32,
    referral: Referral,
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
            referral: Referral::direct(),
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
        #[comptime] pass: RequestPass,
        #[comptime] metrics: configuration::Feature,
    ) {
        let config = economy.ledger.config;
        if broker != buyer.id
            && read(config, broker, comptime!(Column::Capacity)) != u32::MAX
            && remaining(config, broker, comptime!(pass)) > 0
        {
            for slot in 0..comptime!(LISTINGS as u32) {
                let listing = Listing::at(config, broker, slot);
                if listing.seller < config.actors && listing.seller != buyer.id {
                    if comptime!(metrics == configuration::Feature::Enabled) {
                        self.evaluated += 1;
                    }
                    let offer = listing.candidate(
                        economy,
                        control,
                        parameters,
                        buyer,
                        broker,
                        comptime!(pass),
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
                        self.referral.first = listing.referral.first;
                        self.referral.second = listing.referral.second;
                        self.referral.third = listing.referral.third;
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
fn venue(config: &EconomyConfig, buyer: u32, #[comptime] pass: RequestPass) -> u32 {
    read(
        config,
        buyer,
        comptime!(match pass {
            RequestPass::Established => Column::Venue,
            RequestPass::Discovery => Column::DiscoveryVenue,
        }),
    )
}

#[cube]
fn remaining(config: &EconomyConfig, broker: u32, #[comptime] pass: RequestPass) -> u32 {
    let capacity = read(config, broker, comptime!(Column::Capacity));
    match comptime!(pass) {
        RequestPass::Established => capacity,
        RequestPass::Discovery => capacity - read(config, broker, comptime!(Column::Committed)),
    }
}

#[cube]
fn amount(config: &EconomyConfig, buyer: u32, #[comptime] pass: RequestPass) -> u32 {
    read(
        config,
        buyer,
        comptime!(match pass {
            RequestPass::Established => Column::RequestQuantity,
            RequestPass::Discovery => Column::DiscoveryQuantity,
        }),
    )
}

#[cube]
fn remember(
    config: &EconomyConfig,
    buyer: &MatchingBuyer,
    choice: &RequestChoice,
    #[comptime] pass: RequestPass,
) {
    let id = buyer.id;
    match comptime!(pass) {
        RequestPass::Established => {
            write(config, id, choice.venue, comptime!(Column::Venue));
            write(config, id, choice.venue, comptime!(Column::KnownVenue));
            write(config, id, choice.seller, comptime!(Column::Seller));
            choice.referral.record(config, id, comptime!(pass));
            write(config, id, choice.ask, comptime!(Column::Ask));
            write(
                config,
                id,
                relationships::commission_rate(config, choice.venue),
                comptime!(Column::Rate),
            );
            write(
                config,
                id,
                choice.amount.extract(LOW_WORD),
                comptime!(Column::RequestQuantity),
            );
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
        }
        RequestPass::Discovery => {
            write(config, id, choice.venue, comptime!(Column::DiscoveryVenue));
            write(
                config,
                id,
                choice.seller,
                comptime!(Column::DiscoverySeller),
            );
            choice.referral.record(config, id, comptime!(pass));
            write(config, id, choice.ask, comptime!(Column::DiscoveryAsk));
            write(
                config,
                id,
                choice.amount.extract(LOW_WORD),
                comptime!(Column::DiscoveryQuantity),
            );
            write(
                config,
                id,
                choice.score.extract(LOW_WORD),
                comptime!(Column::DiscoveryPrice),
            );
            write(
                config,
                id,
                buyer.input_target.extract(LOW_WORD),
                comptime!(Column::DiscoveryTarget),
            );
        }
    }
    let head = comptime!(match pass {
        RequestPass::Established => Column::RequestHead as usize,
        RequestPass::Discovery => Column::AlternateHead as usize,
    });
    let count = comptime!(match pass {
        RequestPass::Established => Column::RequestCount as usize,
        RequestPass::Discovery => Column::AlternateCount as usize,
    });
    let previous = config.price_table[row(config, choice.venue) + head].exchange(id);
    write(config, id, previous, comptime!(Column::RequestNext));
    config.price_table[row(config, choice.venue) + count].fetch_add(1);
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
        let target = read(config, buyer, comptime!(Column::PriceTarget));
        score = ticks(
            read(config, buyer, comptime!(Column::UnitScore)),
            target - min(target, amount),
        );
    }
    score
}

#[cube]
fn apply(
    config: &EconomyConfig,
    buyer: u32,
    broker: u32,
    accepted: u32,
    #[comptime] pass: RequestPass,
) {
    let requested = ticks(amount(config, buyer, comptime!(pass)), 0);
    let quantity = ticks(accepted, 0);
    let ask = read(
        config,
        buyer,
        comptime!(match pass {
            RequestPass::Established => Column::Ask,
            RequestPass::Discovery => Column::DiscoveryAsk,
        }),
    );
    let prior = read(
        config,
        buyer,
        comptime!(match pass {
            RequestPass::Established => Column::UnitScore,
            RequestPass::Discovery => Column::DiscoveryPrice,
        }),
    );
    let target = read(
        config,
        buyer,
        comptime!(match pass {
            RequestPass::Established => Column::PriceTarget,
            RequestPass::Discovery => Column::DiscoveryTarget,
        }),
    );
    let rate = relationships::commission_rate(config, broker);
    let fee = commission(ask, quantity, rate);
    let old_fee = unit_fee(commission(ask, requested, rate), requested);
    let price = prior - min(prior, old_fee) + unit_fee(fee, quantity);
    let score = ticks(price, target - min(accepted, target));
    match comptime!(pass) {
        RequestPass::Established => {
            config.price_table[row(config, broker) + comptime!(Column::Committed as usize)]
                .fetch_add(accepted);
        }
        RequestPass::Discovery => (),
    }
    if comptime!(pass == RequestPass::Established)
        || (accepted > 0
            && lt(
                score,
                minimum(direct_score(config, buyer), quoted_score(config, buyer)),
            ))
    {
        if comptime!(pass == RequestPass::Discovery) {
            write(config, buyer, broker, comptime!(Column::Venue));
            write(
                config,
                buyer,
                read(config, buyer, comptime!(Column::DiscoverySeller)),
                comptime!(Column::Seller),
            );
            Referral::discovered(config, buyer).record(
                config,
                buyer,
                comptime!(RequestPass::Established),
            );
            write(config, buyer, target, comptime!(Column::PriceTarget));
        }
        write(config, buyer, price, comptime!(Column::UnitScore));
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
        set_quantity(config, buyer, quantity);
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
pub(super) fn request(input: &mut SearchInput) {
    let slot = ABSOLUTE_POS as u32;
    let config = &input.config;
    if slot < input.control[SEARCHES_WORD].load() {
        let actor = input.searches[slot as usize];
        if actor >= config.first_firm && actor < config.actors {
            let economy = EconomyView::new(&mut input.state, &input.actors, config);
            let good = input.parameters.traded_good();
            let buyer = buyer(&economy, &input.searches, &input.parameters, actor);
            let mut best = RequestChoice::empty();
            let mut direct = RequestChoice::empty();
            let mut reliable = false;
            for index in 0..comptime!(PORTFOLIO_SLOTS as u32) {
                let relation = Relationship::at(config, actor, input.parameters.day, index, good);
                let peer = relation.peer;
                if relation.code == good
                    && (peer < config.first_firm || operating(&economy.ledger, peer))
                {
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
                    .evaluate(&economy, &input.control, &input.parameters);
                    if offer.eligible
                        && (lt(offer.score, direct.score)
                            || (equal(offer.score, direct.score) && peer < direct.seller))
                    {
                        direct.seller = peer;
                        direct.amount = offer.quantity;
                        direct.score = offer.score;
                        reliable = !lt(relation.volume, buyer.demand.wanted);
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
                        comptime!(RequestPass::Established),
                        comptime!(input.program.commercial_metrics),
                    );
                }
            }
            if direct.seller != NO_ACTOR {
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
            if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
                write(
                    config,
                    actor,
                    best.evaluated,
                    comptime!(Column::ListingsEvaluated),
                );
            }
            if best.venue < config.actors && lt(best.score, direct.score) {
                remember(config, &buyer, &best, comptime!(RequestPass::Established));
            }
        }
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum DiscoveryPlan {
    Skip,
    Compare,
    Fill,
}

#[cube]
pub(super) fn enqueue(input: &mut SearchInput) {
    let slot = ABSOLUTE_POS as u32;
    let config = &input.config;
    if slot < input.control[SEARCHES_WORD].load() {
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
                reliable = true;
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
            if plan != comptime!(DiscoveryPlan::Skip as u32) {
                let index =
                    config.price_table[base(config) + comptime!(DISCOVERY_COUNT)].fetch_add(1);
                config.price_table[queue(config) + index as usize].store(actor);
            }
        }
    }
}

#[cube]
pub(super) fn discover(input: &mut SearchInput) {
    let slot = ABSOLUTE_POS;
    let config = &input.config;
    if slot < config.price_table[base(config) + comptime!(DISCOVERY_COUNT)].load() as usize {
        let actor = config.price_table[queue(config) + slot].load();
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
        let buyer = buyer(&economy, &input.searches, &input.parameters, actor);
        let region = observation::histogram_region(&economy.actors, config, actor);
        let mut best = RequestChoice::empty();
        let side = comptime!(crate::domain::wholesale::SIDE as u32);
        let x = region % side;
        let y = region / side;
        let known = read(config, actor, comptime!(Column::KnownVenue));
        for row_y in max(y, 1) - 1..min(y + 2, side) {
            for column in max(x, 1) - 1..min(x + 2, side) {
                let cell = (row_y * side + column) as usize;
                let end = config.price_table[base(config) + comptime!(REGION_ENDS) + cell].load();
                let count =
                    config.price_table[base(config) + comptime!(REGION_COUNTS) + cell].load();
                for index in end - count..end {
                    let broker = config.price_table[directory(config) + index as usize].load();
                    if broker != known {
                        best.visit(
                            &economy,
                            &input.control,
                            &input.parameters,
                            &buyer,
                            broker,
                            comptime!(RequestPass::Discovery),
                            comptime!(input.program.commercial_metrics),
                        );
                    }
                }
            }
        }
        if comptime!(input.program.commercial_metrics == configuration::Feature::Enabled) {
            let evaluated = read(config, actor, comptime!(Column::ListingsEvaluated));
            write(
                config,
                actor,
                evaluated + best.evaluated,
                comptime!(Column::ListingsEvaluated),
            );
        }
        if best.venue < config.actors
            && lt(
                best.score,
                minimum(direct_score(config, actor), quoted_score(config, actor)),
            )
        {
            remember(config, &buyer, &best, comptime!(RequestPass::Discovery));
        }
    }
}

#[derive(CubeType)]
pub(super) struct CommercialMatch {
    pub(super) broker: u32,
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
                    amount,
                    ticks(unit, 0),
                );
                if selection.proposal.peer == NO_ACTOR || lt(score, selection.score) {
                    let seller = read(config, buyer.id, comptime!(Column::Seller));
                    selection.proposal.peer = seller;
                    selection.proposal.quantity = amount;
                    selection.proposal.trip = economy.actors.distance(buyer.id, seller);
                    selection.score = score;
                    commercial.broker = venue;
                }
            }
        }
        let plan = read(config, buyer.id, comptime!(Column::DiscoveryPlan));
        let complete_broker = commercial.broker < config.actors
            && plan == comptime!(DiscoveryPlan::Fill as u32)
            && !explore(
                economy,
                parameters,
                buyer,
                selection.score.extract(LOW_WORD),
                commercial.broker,
            );
        commercial.complete = (plan == comptime!(DiscoveryPlan::Skip as u32) || complete_broker)
            && !lt(selection.proposal.quantity, buyer.demand.wanted);
        commercial.compare_market = plan == comptime!(DiscoveryPlan::Compare as u32);
    }
    commercial
}

#[cube]
pub(super) fn mark(config: &EconomyConfig, buyer: u32, seller: u32, broker: u32, amount: Ticks) {
    if broker < config.actors
        && seller == read(config, buyer, comptime!(Column::Seller))
        && equal(amount, quantity(config, buyer))
    {
        write(config, buyer, broker, comptime!(Column::Matched));
        let previous = config.price_table[row(config, broker) + comptime!(Column::Head as usize)]
            .exchange(buyer);
        write(config, buyer, previous, comptime!(Column::Next));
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
fn quoted_charge(config: &EconomyConfig, buyer: u32) -> Ticks {
    ticks(
        read(config, buyer, comptime!(Column::ChargeLow)),
        read(config, buyer, comptime!(Column::ChargeHigh)),
    )
}

#[cube]
pub(super) fn reserve(input: &mut SearchInput) {
    let config = &input.config;
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors {
        let mut buyer = read(config, broker, comptime!(Column::Head));
        let mut used = zero();
        while buyer < config.actors {
            if read(config, buyer, comptime!(Column::Matched)) == broker {
                used = plus(used, quantity(config, buyer)).record(&input.control);
            }
            buyer = read(config, buyer, comptime!(Column::Next));
        }
        if !equal(used, zero()) {
            Ledger::new(&mut input.state, config).increase_at(
                &input.control,
                relationships::field(config, comptime!(CommercialAccount::BrokerageUnits)),
                broker,
                used,
            );
        }
    }
}

pub(in crate::simulation) fn finish(
    simulation: &Simulation,
    parameters: &EconomyParameters,
    metrics: configuration::Feature,
) {
    let device = &simulation.device;
    let dim = CubeDim::new_1d(device.workgroup);
    let firms = (simulation.config.actors - simulation.config.first_firm) as usize;
    if firms > 0 {
        complete::launch(
            &device.client,
            device.count(parameters.count as usize),
            dim,
            simulation.state.buffer_arg(),
            simulation.actors.buffer_arg(),
            simulation.config.launch(),
            simulation.work.proposals.buffer_arg(),
            simulation.work.scratch.buffer_arg(),
            simulation.control.buffer_arg(),
            parameters.launch(),
            metrics,
        );
        settle_brokers::launch(
            &device.client,
            device.count(firms),
            dim,
            simulation.state.buffer_arg(),
            simulation.config.launch(),
            simulation.work.scratch.buffer_arg(),
            simulation.control.buffer_arg(),
            parameters.launch(),
        );
        post_commissions::launch(
            &device.client,
            device.count(firms),
            dim,
            simulation.state.buffer_arg(),
            simulation.config.launch(),
            simulation.control.buffer_arg(),
        );
    }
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
    #[comptime] metrics: configuration::Feature,
) {
    parameters.refresh(&mut config);
    let slot = ABSOLUTE_POS as u32;
    if slot < control[CONSTRUCTED_EVENTS_WORD].load() && control[FAULT_WORD].load() == 0 {
        let buyer = scratch[(parameters.sort_source + parameters.count + slot) as usize];
        if buyer >= config.first_firm && buyer < config.actors {
            let status = KernelEventStatus::load(scratch, 4 * parameters.count + buyer);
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
                );
                let broker = read(&config, buyer, comptime!(Column::Matched));
                if comptime!(metrics == configuration::Feature::Enabled) {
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
                    );
                    let fee = unit_fee(quoted_charge(&config, buyer), amount);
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
    }
}

#[cube]
fn credit(config: &EconomyConfig, broker: u32, fee: Ticks, control: &[Atomic<u32>]) {
    let at = row(config, broker);
    let low = fee.extract(LOW_WORD);
    let previous = config.price_table[at + comptime!(Column::CreditLow as usize)].fetch_add(low);
    let high = fee.extract(HIGH_WORD);
    let carry = u32::cast_from(low > u32::MAX - previous);
    let old =
        config.price_table[at + comptime!(Column::CreditHigh as usize)].fetch_add(high + carry);
    if high + carry < high || high + carry > u32::MAX - old {
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
    }
}

#[cube(launch)]
fn settle_brokers(
    state: &mut [u32],
    mut config: EconomyConfig,
    scratch: &mut [u32],
    control: &[Atomic<u32>],
    mut parameters: EconomyParameters,
) {
    parameters.refresh(&mut config);
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors && control[FAULT_WORD].load() == 0 {
        let mut buyer = read(&config, broker, comptime!(Column::Head));
        let mut rejected = zero();
        let mut customers = 0u32;
        let mut revenue = zero();
        while buyer < config.actors {
            if read(&config, buyer, comptime!(Column::Matched)) == broker {
                let amount = quantity(&config, buyer);
                let status = KernelEventStatus::load(scratch, 4 * parameters.count + buyer);
                if status.contains(comptime!(EventStatus::Accepted)) {
                    let gross = quoted_charge(&config, buyer);
                    let income = Referral::distribute(&config, buyer, gross, control);
                    revenue = plus(revenue, income).record(control);
                    customers += 1;
                } else {
                    rejected = plus(rejected, amount).record(control);
                }
            }
            buyer = read(&config, buyer, comptime!(Column::Next));
        }
        credit(&config, broker, revenue, control);
        relationships::count_customers(&config, broker, customers);
        let mut ledger = Ledger::new(state, &config);
        let field = relationships::field(&config, comptime!(CommercialAccount::BrokerageUnits));
        if !equal(rejected, zero()) {
            let reserved = ledger.value_at(field, broker);
            ledger.set_at(field, broker, minus(reserved, rejected));
        }
    }
}

#[cube(launch)]
fn post_commissions(state: &mut [u32], config: EconomyConfig, control: &[Atomic<u32>]) {
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors && control[FAULT_WORD].load() == 0 {
        let fee = ticks(
            read(&config, broker, comptime!(Column::CreditLow)),
            read(&config, broker, comptime!(Column::CreditHigh)),
        );
        if !equal(fee, zero()) {
            let mut ledger = Ledger::new(state, &config);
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
            device.count((simulation.config.actors - simulation.config.first_firm) as usize),
            CubeDim::new_1d(device.workgroup),
            simulation.state.buffer_arg(),
            simulation.config.launch(),
        );
    }
}

#[cube(launch)]
fn clear_accounts(state: &mut [u32], config: EconomyConfig) {
    let actor = config.first_firm + ABSOLUTE_POS as u32;
    if actor < config.actors {
        let mut ledger = Ledger::new(state, &config);
        let units = relationships::field(&config, comptime!(CommercialAccount::BrokerageUnits));
        let revenue = relationships::field(&config, comptime!(CommercialAccount::Commission));
        let used = ledger.value_at(units, actor);
        let paid = ledger.value_at(revenue, actor);
        let open = ledger.number(Field::RetailOpen, actor);
        if open > 0 && pricing::distributor(&ledger, actor) {
            let utilization = min(native(used) * 1000 / u64::cast_from(open), 1000) as u32;
            relationships::adjust_rate(&config, actor, utilization, paid);
        }
        ledger.set_at(units, actor, zero());
        ledger.set_at(revenue, actor, zero());
    }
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
        HEADER - DISCOVERY_COUNT + firms * FIRM_WORDS,
    )?;
    let (mut settled, mut known, mut listings, mut settled_listings) = (0u64, 0u64, 0u64, 0u64);
    let mut requests = Vec::new();
    for row in words[HEADER - DISCOVERY_COUNT..].chunks_exact(FIRM_WORDS) {
        let status = row[Column::Settled as usize];
        let inspected = u64::from(row[Column::ListingsEvaluated as usize]);
        listings += inspected;
        if status > 0 {
            settled += 1;
            known += u64::from(status == 2);
            settled_listings += inspected;
        }
        let count = row[Column::RequestCount as usize] + row[Column::AlternateCount as usize];
        if count > 0 {
            requests.push(count);
        }
    }
    requests.sort_unstable();
    let median = requests.get(requests.len() / 2).copied().unwrap_or(0);
    let max = requests.last().copied().unwrap_or(0);
    let total: u64 = requests.iter().map(|&count| u64::from(count)).sum();
    eprintln!(
        "COMMERCIAL {market:?} {round} known={known} settled={settled} discovery={} listings={listings} settled_listings={settled_listings} requesting_brokers={} requests={total} median_requests={median} max_requests={max}",
        words[0],
        requests.len(),
    );
    Ok((words.len() * size_of::<u32>()) as u64)
}
