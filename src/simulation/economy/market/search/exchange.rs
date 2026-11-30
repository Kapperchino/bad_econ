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
const LISTING_WORDS: usize = 5;
const MARKET_GOOD: usize = REGIONS;
const HEADER: usize = MARKET_GOOD + 1;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Column {
    RegionNext,
    Head,
    Capacity,
    Venue,
    Seller,
    Parent,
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
    CreditLow,
    CreditHigh,
}

const COLUMNS: usize = Column::CreditHigh as usize + 1;
const FIRM_WORDS: usize = COLUMNS + LISTINGS * LISTING_WORDS;

pub(in crate::simulation) fn words(networks: CommercialNetworks, firms: usize) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        CommercialNetworks::Enabled => HEADER + FIRM_WORDS * firms.next_multiple_of(256),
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
        + (ceildiv(config.actors - config.first_firm, 256) * 256) as usize * comptime!(FIRM_WORDS)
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
    let firms = (config.actors - config.first_firm) as usize;
    if slot < comptime!(HEADER) + firms * comptime!(FIRM_WORDS) {
        let row_word = (max(slot, comptime!(HEADER)) - comptime!(HEADER)) % comptime!(FIRM_WORDS);
        let credit = slot >= comptime!(HEADER)
            && (row_word == comptime!(Column::CreditLow as usize)
                || row_word == comptime!(Column::CreditHigh as usize));
        let value = select(credit, 0, u32::MAX);
        config.price_table[base(config) + slot].store(select(
            slot == comptime!(MARKET_GOOD),
            input.parameters.traded_good(),
            value,
        ));
    }
}

#[derive(CubeType)]
struct Listing {
    seller: u32,
    source: u32,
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
            source: config.price_table[start + 1].load(),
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
        config.price_table[start + 1].store(self.source);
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
            ticks(read(config, broker, comptime!(Column::Capacity)), 0),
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
                    let relationship = Relationship::at(config, broker, input.parameters.day, slot);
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
                                source: u32::MAX,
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
pub(super) fn share(input: &mut SearchInput) {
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
        let mut slot = u32::new(comptime!(DIRECT_LISTINGS as i64));
        for index in 0..comptime!(PORTFOLIO_SLOTS as u32) {
            let relation = Relationship::at(config, broker, input.parameters.day, index);
            let other = relation.peer;
            if relation.code == relationships::code(good, comptime!(Connection::Broker))
                && other >= config.first_firm
                && other < config.actors
                && slot < comptime!(LISTINGS as u32)
            {
                for member in 0..comptime!(DIRECT_LISTINGS as u32) {
                    let mut listing = Listing::at(config, other, member);
                    if listing.seller < config.actors
                        && listing.seller != broker
                        && slot < comptime!(LISTINGS as u32)
                    {
                        let mut duplicate = false;
                        for prior in 0..slot {
                            duplicate |=
                                Listing::at(config, broker, prior).seller == listing.seller;
                        }
                        let gross = commission(listing.ask, minimum(listing.stock, spare), rate);
                        let income = minus(gross, divide(gross, 4));
                        if !duplicate && lt(inventory, income) {
                            listing.source = other;
                            listing.store(config, broker, slot);
                            slot += 1;
                        }
                    }
                }
            }
        }
        if Listing::at(config, broker, 0).seller < config.actors
            || slot > comptime!(DIRECT_LISTINGS as u32)
        {
            let region = observation::histogram_region(&economy.actors, config, broker);
            let previous = config.price_table[base(config) + region as usize].exchange(broker);
            write(config, broker, previous, comptime!(Column::RegionNext));
        }
    }
}

#[derive(CubeType)]
struct RequestChoice {
    venue: u32,
    seller: u32,
    source: u32,
    ask: u32,
    amount: Ticks,
    score: Ticks,
}

#[cube]
impl RequestChoice {
    fn empty() -> Self {
        RequestChoice {
            venue: u32::MAX,
            seller: NO_ACTOR,
            source: u32::MAX,
            ask: 0,
            amount: zero(),
            score: ticks(u32::MAX, u32::MAX),
        }
    }

    fn visit(
        &mut self,
        economy: &EconomyView<'_>,
        control: &[Atomic<u32>],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        broker: u32,
    ) {
        let config = economy.ledger.config;
        if broker != buyer.id && read(config, broker, comptime!(Column::Capacity)) != u32::MAX {
            for slot in 0..comptime!(LISTINGS as u32) {
                let listing = Listing::at(config, broker, slot);
                if listing.seller < config.actors && listing.seller != buyer.id {
                    let offer = listing.candidate(economy, control, parameters, buyer, broker);
                    let tied = equal(offer.score, self.score);
                    if offer.eligible
                        && (lt(offer.score, self.score)
                            || (tied
                                && (broker < self.venue
                                    || (broker == self.venue && listing.seller < self.seller))))
                    {
                        self.venue = broker;
                        self.seller = listing.seller;
                        self.source = listing.source;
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
fn preference(buyer: u32, parameters: &EconomyParameters) -> u32 {
    (buyer + parameters.count - parameters.settlement_rotation) % parameters.count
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
            let region = observation::histogram_region(&economy.actors, config, actor);
            let demand = BuyerDemand::load(&input.searches, config.actors, actor);
            let target =
                candidates::input_target(&economy, &input.parameters, actor, demand.wanted);
            let buyer = MatchingBuyer {
                id: actor,
                demand,
                input_target: target,
                access: BuyerLocation::new(&economy.actors, config, actor).access,
                maximum_delivery_cost: zero(),
            };
            let mut best = RequestChoice::empty();
            let mut direct = RequestChoice::empty();
            let mut reliable = false;
            for index in 0..comptime!(PORTFOLIO_SLOTS as u32) {
                let relation = Relationship::at(config, actor, input.parameters.day, index);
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
                    best.visit(&economy, &input.control, &input.parameters, &buyer, peer);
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
            let side = comptime!(crate::domain::wholesale::SIDE as u32);
            let x = region % side;
            let y = region / side;
            for row_y in max(y, 1) - 1..min(y + 2, side) {
                for column in max(x, 1) - 1..min(x + 2, side) {
                    let cell = row_y * side + column;
                    let mut broker = config.price_table[base(config) + cell as usize].load();
                    while broker < config.actors {
                        best.visit(&economy, &input.control, &input.parameters, &buyer, broker);
                        broker = read(config, broker, comptime!(Column::RegionNext));
                    }
                }
            }
            if best.venue < config.actors && lt(best.score, direct.score) {
                let venue = best.venue;
                write(config, actor, venue, comptime!(Column::Venue));
                write(config, actor, best.seller, comptime!(Column::Seller));
                write(config, actor, best.source, comptime!(Column::Parent));
                write(config, actor, best.ask, comptime!(Column::Ask));
                write(
                    config,
                    actor,
                    relationships::commission_rate(config, venue),
                    comptime!(Column::Rate),
                );
                write(
                    config,
                    actor,
                    best.score.extract(LOW_WORD),
                    comptime!(Column::UnitScore),
                );
                set_quantity(config, actor, best.amount);
                let previous = config.price_table
                    [row(config, venue) + comptime!(Column::Head as usize)]
                .exchange(actor);
                write(config, actor, previous, comptime!(Column::Next));
            }
        }
    }
}

#[cube]
fn merge(
    config: &EconomyConfig,
    parameters: &EconomyParameters,
    broker: u32,
    a: u32,
    b: u32,
) -> u32 {
    let mut left = a;
    let mut right = b;
    let mut link = row(config, broker) + comptime!(Column::Head as usize);
    while left < config.actors && right < config.actors {
        let first = preference(left, parameters) < preference(right, parameters);
        let actor = select(first, left, right);
        let next = read(config, actor, comptime!(Column::Next));
        config.price_table[link].store(actor);
        link = row(config, actor) + comptime!(Column::Next as usize);
        left = select(first, next, left);
        right = select(first, right, next);
    }
    config.price_table[link].store(min(left, right));
    read(config, broker, comptime!(Column::Head))
}

#[cube]
pub(super) fn allocate(input: &SearchInput) {
    let config = &input.config;
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors {
        let mut buyer = read(config, broker, comptime!(Column::Head));
        if buyer < config.actors {
            let mut runs = Array::<u32>::new(u32::BITS as usize);
            let mut count = 0u32;
            while buyer < config.actors {
                let next = read(config, buyer, comptime!(Column::Next));
                write(config, buyer, u32::MAX, comptime!(Column::Next));
                let mut level = 0u32;
                let mut run = buyer;
                while (count >> level) & 1 != 0 {
                    run = merge(config, &input.parameters, broker, runs[level as usize], run);
                    level += 1;
                }
                runs[level as usize] = run;
                count += 1;
                buyer = next;
            }
            let mut head = u32::new(u32::MAX as i64);
            let mut level = 0u32;
            while count > 0 {
                if count & 1 != 0 {
                    head = merge(
                        config,
                        &input.parameters,
                        broker,
                        head,
                        runs[level as usize],
                    );
                }
                count >>= 1;
                level += 1;
            }
            write(config, broker, head, comptime!(Column::Head));
            let mut remaining = ticks(read(config, broker, comptime!(Column::Capacity)), 0);
            while head < config.actors {
                let wanted = quantity(config, head);
                let accepted = minimum(remaining, wanted);
                let ask = read(config, head, comptime!(Column::Ask));
                let rate = read(config, head, comptime!(Column::Rate));
                let prior_fee = unit_fee(commission(ask, wanted, rate), wanted);
                let actual = commission(ask, accepted, rate);
                let actual_fee = unit_fee(actual, accepted);
                write(
                    config,
                    head,
                    actual.extract(LOW_WORD),
                    comptime!(Column::ChargeLow),
                );
                write(
                    config,
                    head,
                    actual.extract(HIGH_WORD),
                    comptime!(Column::ChargeHigh),
                );
                let previous = read(config, head, comptime!(Column::UnitScore));
                write(
                    config,
                    head,
                    previous - min(previous, prior_fee) + actual_fee,
                    comptime!(Column::UnitScore),
                );
                set_quantity(config, head, accepted);
                remaining = minus(remaining, accepted);
                head = read(config, head, comptime!(Column::Next));
            }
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
    config: &EconomyConfig,
    parameters: &EconomyParameters,
    buyer: &MatchingBuyer,
    price: u32,
    venue: u32,
) -> bool {
    let benchmark = config.opening_price(parameters.traded_good() - 1);
    let savings = max(max(price, benchmark) - benchmark, max(price / 20, 1));
    let cost = max(
        config.starting_wage * select(venue < config.actors, 15, 60),
        1,
    );
    let volume = min(buyer.demand.wanted.extract(LOW_WORD), u32::MAX / savings);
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
        let mut reliable = false;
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
                reliable = read(config, buyer.id, comptime!(Column::DirectReliable)) == 1;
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
                    reliable = true;
                }
            }
        }
        let can_use_relationship = reliable
            && !lt(selection.proposal.quantity, buyer.demand.wanted)
            && parameters.matching_round == 0;
        commercial.compare_market = can_use_relationship
            && explore(
                config,
                parameters,
                buyer,
                selection.score.extract(LOW_WORD),
                commercial.broker,
            );
        commercial.complete = can_use_relationship && !commercial.compare_market;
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

pub(in crate::simulation) fn finish(simulation: &Simulation, parameters: &EconomyParameters) {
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
                Relationship::record(
                    &config,
                    buyer,
                    seller,
                    relationships::code(good, comptime!(Connection::Supplier)),
                    parameters.day,
                    amount,
                );
                let broker = read(&config, buyer, comptime!(Column::Matched));
                if broker < config.actors {
                    relationships::record_broker(
                        &config,
                        buyer,
                        broker,
                        good,
                        parameters.day,
                        amount,
                    );
                    let fee = unit_fee(quoted_charge(&config, buyer), amount);
                    if fee > 0 {
                        let mut ledger = Ledger::new(state, &config);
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
                    let parent = read(&config, buyer, comptime!(Column::Parent));
                    let access = select(parent < config.actors, divide(gross, 4), zero());
                    if parent < config.actors {
                        credit(&config, parent, access, control);
                    }
                    revenue = plus(revenue, minus(gross, access)).record(control);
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
