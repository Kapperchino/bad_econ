use super::{relationships, *};
use crate::domain::{
    CommercialAccount,
    enterprise::{CommercialNetworks, EnterpriseState},
};
use crate::simulation::{Simulation, storage::flags::FAULT_WORD};

const VENUES_PER_REGION: u32 = 16;
const REGIONS: usize = crate::domain::wholesale::REGIONS;
const VENUES: usize = REGIONS * VENUES_PER_REGION as usize;
const MARKET_GOOD: usize = VENUES + REGIONS;
const DESTINATIONS: usize = MARKET_GOOD + 1;
pub(in crate::simulation) const QUOTE_WORK_ITEMS: usize = VENUES;

pub(in crate::simulation) fn words(networks: CommercialNetworks, firms: usize) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        CommercialNetworks::Enabled => DESTINATIONS + (Column::MatchedVenue as usize + 1) * firms,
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
    matches!(networks, CommercialNetworks::Enabled)
        && matches!(market, crate::domain::Market::Input(good)
            if !matches!(good, Good::Construction | Good::Housing | Good::Railway))
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Column {
    Supplier,
    Ask,
    StockLow,
    StockHigh,
    Capacity,
    Award,
    RequestedVenue,
    RequestedSupplier,
    QuantityLow,
    QuantityHigh,
    ScoreLow,
    ScoreHigh,
    Destination,
    Days,
    Freight,
    Carrier,
    Fee,
    MatchedVenue,
}

#[cube]
fn position(config: &EconomyConfig, firm: u32, #[comptime] column: Column) -> usize {
    base(config)
        + comptime!(DESTINATIONS)
        + (firm - config.first_firm) as usize * comptime!(Column::MatchedVenue as usize + 1)
        + comptime!(column as usize)
}

#[cube]
fn read(config: &EconomyConfig, firm: u32, #[comptime] column: Column) -> u32 {
    config.price_table[position(config, firm, comptime!(column))].load()
}

#[cube]
fn write(config: &EconomyConfig, firm: u32, value: u32, #[comptime] column: Column) {
    config.price_table[position(config, firm, comptime!(column))].store(value);
}

#[cube]
fn commission(unit_price: u32) -> u32 {
    u32::cast_from(
        (u64::cast_from(unit_price) * comptime!(CommercialNetworks::COMMISSION_PER_MILLE as u64))
            / comptime!(POLICY_SCALE as u64),
    )
}

#[cube]
fn operating(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger.number(Field::EnterpriseStatus, firm) == comptime!(EnterpriseState::Operating as u32)
}

#[cube]
pub(in crate::simulation::economy) fn capacity(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    let capacity = positive(
        ledger.value(Field::RetailOpen, firm),
        ledger.value(Field::Sales, firm),
    );
    let mut available = capacity;
    if comptime!(matches!(
        ledger.config.commercial_networks,
        CommercialNetworks::Enabled
    )) {
        let used = ledger.value_at(
            relationships::field(ledger.config, comptime!(CommercialAccount::BrokerageUnits)),
            firm,
        );
        available = positive(capacity, used);
    }
    available
}

#[cube]
pub(super) fn reset(input: &SearchInput) {
    let slot = ABSOLUTE_POS;
    let config = &input.config;
    let offset = base(config);
    let firms = (config.actors - config.first_firm) as usize;
    if slot < comptime!(DESTINATIONS) + comptime!(Column::MatchedVenue as usize + 1) * firms {
        config.price_table[offset + slot].store(select(
            slot == comptime!(MARKET_GOOD),
            input.parameters.traded_good(),
            u32::MAX,
        ));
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
            let good = input.parameters.traded_good();
            let relationship =
                relationships::Relationship::load(ledger, broker, good, input.parameters.day);
            let seller = relationship.supplier;
            let spare = capacity(ledger, broker);
            if seller != NO_ACTOR && !equal(spare, zero()) {
                let supply = index::Supply::new(&economy, seller, good);
                let own = index::Supply::new(&economy, broker, good);
                let replacement = ledger.number_at(
                    pricing::cost_field(config, economy.actors.kind(broker).output(), good),
                    broker,
                );
                let basis = select(replacement > 0, replacement, config.opening_price(good - 1));
                let margin = own.quote - min(own.quote, basis);
                let fee = commission(supply.quote);
                let feasible = minimum(spare, supply.available);
                let revenue = times(feasible, fee);
                let inventory = times(minimum(spare, own.available), margin);
                if supply.offered
                    && fee > 0
                    && (seller < config.first_firm || operating(ledger, seller))
                    && lt(inventory.value, revenue.value)
                    && revenue.faults.is_empty()
                {
                    write(config, broker, seller, comptime!(Column::Supplier));
                    write(config, broker, supply.quote, comptime!(Column::Ask));
                    write(
                        config,
                        broker,
                        supply.available.extract(LOW_WORD),
                        comptime!(Column::StockLow),
                    );
                    write(
                        config,
                        broker,
                        supply.available.extract(HIGH_WORD),
                        comptime!(Column::StockHigh),
                    );
                    write(
                        config,
                        broker,
                        minimum(feasible, ticks(u32::MAX, 0)).extract(LOW_WORD),
                        comptime!(Column::Capacity),
                    );
                    let region = observation::histogram_region(&economy.actors, config, broker);
                    let slot = region * comptime!(VENUES_PER_REGION)
                        + broker % comptime!(VENUES_PER_REGION);
                    config.price_table[base(config) + slot as usize].fetch_min(broker);
                }
            }
        }
    }
}

#[cube]
pub(super) fn destinations(input: &SearchInput) {
    let slot = ABSOLUTE_POS as u32;
    let config = &input.config;
    if slot < input.control[SEARCHES_WORD].load() {
        let buyer = input.searches[slot as usize];
        if buyer >= config.first_firm && buyer < config.actors {
            let region =
                observation::histogram_region(&ActorTable::new(&input.actors), config, buyer);
            config.price_table[base(config) + comptime!(VENUES) + region as usize].fetch_min(buyer);
        }
    }
}

#[cube]
pub(super) fn quote_destinations(input: &mut SearchInput) {
    let slot = ABSOLUTE_POS;
    let config = &input.config;
    if slot < comptime!(VENUES) {
        let broker = config.price_table[base(config) + slot].load();
        let region = slot / comptime!(VENUES_PER_REGION as usize);
        let buyer = config.price_table[base(config) + comptime!(VENUES) + region].load();
        if broker < config.actors && buyer < config.actors {
            let economy = EconomyView::new(&mut input.state, &input.actors, config);
            let seller = read(config, broker, comptime!(Column::Supplier));
            let trip = economy.actors.distance(buyer, seller);
            if trip <= config.search_radius {
                let delivery = railway::DeliveryRequest::new(&economy, buyer, seller, trip);
                let route = delivery.quote(config);
                write(config, broker, buyer, comptime!(Column::Destination));
                write(config, broker, route.days, comptime!(Column::Days));
                write(config, broker, route.fee, comptime!(Column::Freight));
                write(config, broker, route.carrier, comptime!(Column::Carrier));
            }
        }
    }
}

#[derive(CubeType)]
struct VenueOffer {
    broker: u32,
    seller: u32,
    fee: u32,
    quote: u32,
    capacity: Ticks,
    stock: Ticks,
}

#[cube]
impl VenueOffer {
    fn load(config: &EconomyConfig, broker: u32) -> Self {
        let quote = read(config, broker, comptime!(Column::Ask));
        VenueOffer {
            broker,
            seller: read(config, broker, comptime!(Column::Supplier)),
            fee: commission(quote),
            quote,
            capacity: ticks(read(config, broker, comptime!(Column::Capacity)), 0),
            stock: ticks(
                read(config, broker, comptime!(Column::StockLow)),
                read(config, broker, comptime!(Column::StockHigh)),
            ),
        }
    }

    fn consider(
        &self,
        economy: &EconomyView<'_>,
        control: &[Atomic<u32>],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
    ) -> Candidate {
        let config = economy.ledger.config;
        let trip = economy.actors.distance(buyer.id, self.seller);
        let supply = index::Supply {
            quote: self.quote,
            available: minimum(self.capacity, self.stock),
            offered: true,
            producer: true,
        };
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
        let delivery = railway::DeliveryRequest {
            buyer: buyer.id,
            seller: self.seller,
            trip,
            buyer_access: buyer.access,
        };
        let destination = read(config, self.broker, comptime!(Column::Destination));
        let mut route = railway::FreightRoute::unquoted(config, trip);
        if trip <= config.search_radius {
            if destination < config.actors && economy.actors.distance(destination, buyer.id) == 0 {
                route.days = read(config, self.broker, comptime!(Column::Days));
                route.fee = read(config, self.broker, comptime!(Column::Freight));
                route.carrier = read(config, self.broker, comptime!(Column::Carrier));
            } else {
                route.replace(&delivery.quote(config));
            }
        }
        let shipment = cartage::TransportQuote::on_route(economy, &delivery, route);
        let price = candidates::OfferPrice::delivered(self.quote, &shipment, self.fee);
        request.with_broker_price(economy, control, parameters, &supply, &price)
    }
}

#[cube]
fn preference(buyer: u32, parameters: &EconomyParameters) -> u32 {
    (buyer + parameters.count - parameters.settlement_rotation) % parameters.count
}

#[cube]
pub(super) fn request(input: &mut SearchInput) {
    let id = ABSOLUTE_POS as u32;
    let config = &input.config;
    if id < input.control[SEARCHES_WORD].load() {
        let actor = input.searches[id as usize];
        if actor >= config.first_firm && actor < config.actors {
            let economy = EconomyView::new(&mut input.state, &input.actors, config);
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
            let mut best = ticks(u32::MAX, u32::MAX);
            let mut venue = u32::new(comptime!(i64::from(u32::MAX)));
            let mut quantity = zero();
            for slot in 0..comptime!(VENUES_PER_REGION) {
                let broker = config.price_table
                    [base(config) + (region * comptime!(VENUES_PER_REGION) + slot) as usize]
                    .load();
                if broker != u32::MAX && broker != actor {
                    let offer = VenueOffer::load(config, broker);
                    if offer.seller != actor {
                        let quote =
                            offer.consider(&economy, &input.control, &input.parameters, &buyer);
                        if quote.eligible
                            && (lt(quote.score, best)
                                || (equal(quote.score, best) && broker < venue))
                        {
                            venue = offer.broker;
                            best = quote.score;
                            quantity = quote.quantity;
                        }
                    }
                }
            }
            if venue != u32::MAX {
                let offer = VenueOffer::load(config, venue);
                write(config, actor, venue, comptime!(Column::RequestedVenue));
                write(
                    config,
                    actor,
                    offer.seller,
                    comptime!(Column::RequestedSupplier),
                );
                write(
                    config,
                    actor,
                    quantity.extract(LOW_WORD),
                    comptime!(Column::QuantityLow),
                );
                write(
                    config,
                    actor,
                    quantity.extract(HIGH_WORD),
                    comptime!(Column::QuantityHigh),
                );
                write(
                    config,
                    actor,
                    best.extract(LOW_WORD),
                    comptime!(Column::ScoreLow),
                );
                write(
                    config,
                    actor,
                    best.extract(HIGH_WORD),
                    comptime!(Column::ScoreHigh),
                );
                config.price_table[position(config, venue, comptime!(Column::Award))]
                    .fetch_min(preference(actor, &input.parameters));
            }
        }
    }
}

#[derive(CubeType)]
pub(super) struct CommercialMatch {
    pub(super) broker: u32,
    pub(super) complete: bool,
}

#[cube]
pub(super) fn consider(
    economy: &EconomyView<'_>,
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    buyer: &MatchingBuyer,
    selection: &mut ranking::MatchSelection,
) -> CommercialMatch {
    let config = economy.ledger.config;
    let mut commercial = CommercialMatch {
        broker: u32::MAX,
        complete: false,
    };
    let good = parameters.traded_good();
    if buyer.id >= config.first_firm
        && selection.proposal.peer == NO_ACTOR
        && active_good(config, good)
    {
        let relationship =
            relationships::Relationship::load(&economy.ledger, buyer.id, good, parameters.day);
        let seller = relationship.supplier;
        if seller != NO_ACTOR && (seller < config.first_firm || operating(&economy.ledger, seller))
        {
            let offer = OfferRequest {
                buyer: buyer.id,
                seller,
                trip: economy.actors.distance(buyer.id, seller),
                buyer_access: buyer.access,
                demand: BuyerDemand {
                    wanted: buyer.demand.wanted,
                    purchasing_power: buyer.demand.purchasing_power,
                },
            }
            .evaluate(economy, control, parameters);
            if offer.eligible {
                selection.proposal.peer = seller;
                selection.proposal.quantity = offer.quantity;
                selection.proposal.trip = offer.trip;
                selection.score = offer.score;
                commercial.complete = !lt(offer.quantity, buyer.demand.wanted)
                    && lt(buyer.demand.wanted, relationship.volume)
                    && parameters.matching_round == 0;
            }
        }
        if !commercial.complete {
            let venue = read(config, buyer.id, comptime!(Column::RequestedVenue));
            if venue != u32::MAX
                && read(config, venue, comptime!(Column::Award)) == preference(buyer.id, parameters)
            {
                let seller = read(config, buyer.id, comptime!(Column::RequestedSupplier));
                let score = ticks(
                    read(config, buyer.id, comptime!(Column::ScoreLow)),
                    read(config, buyer.id, comptime!(Column::ScoreHigh)),
                );
                if selection.proposal.peer == NO_ACTOR || lt(score, selection.score) {
                    let quantity = ticks(
                        read(config, buyer.id, comptime!(Column::QuantityLow)),
                        read(config, buyer.id, comptime!(Column::QuantityHigh)),
                    );
                    selection.proposal.peer = seller;
                    selection.proposal.quantity = quantity;
                    selection.proposal.trip = economy.actors.distance(buyer.id, seller);
                    selection.score = score;
                    commercial.broker = venue;
                    commercial.complete =
                        !lt(quantity, buyer.demand.wanted) && parameters.matching_round == 0;
                }
            }
        }
    }
    commercial
}

#[cube]
pub(super) fn mark(config: &EconomyConfig, buyer: u32, seller: u32, broker: u32) {
    if broker != u32::MAX && seller == read(config, buyer, comptime!(Column::RequestedSupplier)) {
        write(config, buyer, broker, comptime!(Column::MatchedVenue));
        write(
            config,
            buyer,
            commission(read(config, broker, comptime!(Column::Ask))),
            comptime!(Column::Fee),
        );
    }
}

#[cube]
fn active_good(config: &EconomyConfig, good: u32) -> bool {
    config.price_table[base(config) + comptime!(MARKET_GOOD)].load() == good
}

#[cube]
pub(in crate::simulation::economy) fn fee(
    config: &EconomyConfig,
    buyer: u32,
    seller: u32,
    good: u32,
    #[comptime] market: MarketFlag,
) -> u32 {
    let mut rate = 0u32;
    if comptime!(
        matches!(config.commercial_networks, CommercialNetworks::Enabled)
            && matches!(
                market,
                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
            )
    ) && buyer >= config.first_firm
        && active_good(config, good)
        && read(config, buyer, comptime!(Column::MatchedVenue)) < config.actors
        && seller == read(config, buyer, comptime!(Column::RequestedSupplier))
    {
        rate = read(config, buyer, comptime!(Column::Fee));
    }
    rate
}

#[cube]
pub(super) fn reserve(input: &mut SearchInput) {
    let config = &input.config;
    let broker = config.first_firm + ABSOLUTE_POS as u32;
    if broker < config.actors {
        let award = read(config, broker, comptime!(Column::Award));
        if award < input.parameters.count {
            let buyer = (award + input.parameters.settlement_rotation) % input.parameters.count;
            if buyer >= config.first_firm
                && read(config, buyer, comptime!(Column::MatchedVenue)) == broker
            {
                let base = buyer as usize * ProposalLayout::WORDS;
                let quantity = ticks(
                    input.proposals[base + ProposalLayout::QUANTITY_LOW],
                    input.proposals[base + ProposalLayout::QUANTITY_HIGH],
                );
                Ledger::new(&mut input.state, config).increase_at(
                    &input.control,
                    relationships::field(config, comptime!(CommercialAccount::BrokerageUnits)),
                    broker,
                    quantity,
                );
            }
        }
    }
}

pub(in crate::simulation) fn finish(simulation: &Simulation, parameters: &EconomyParameters) {
    let device = &simulation.device;
    let groups = device.count(parameters.count as usize);
    complete::launch(
        &device.client,
        groups,
        CubeDim::new_1d(device.workgroup),
        simulation.state.buffer_arg(),
        simulation.config.launch(),
        simulation.work.proposals.buffer_arg(),
        simulation.work.scratch.buffer_arg(),
        simulation.control.buffer_arg(),
        parameters.launch(),
    );
}

#[cube(launch)]
fn complete(
    state: &mut [u32],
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
            let base = buyer as usize * ProposalLayout::WORDS;
            let seller = proposals[base + ProposalLayout::ACTOR];
            let quantity = ticks(
                proposals[base + ProposalLayout::QUANTITY_LOW],
                proposals[base + ProposalLayout::QUANTITY_HIGH],
            );
            let mut ledger = Ledger::new(state, &config);
            let good = parameters.traded_good();
            let settled = status.contains(comptime!(EventStatus::Accepted));
            if settled {
                relationships::Relationship::record(
                    &mut ledger,
                    buyer,
                    seller,
                    good,
                    parameters.day,
                    quantity,
                );
            }
            let rate = fee(&config, buyer, seller, good, comptime!(parameters.market));
            if rate > 0 {
                let broker = read(&config, buyer, comptime!(Column::MatchedVenue));
                if settled {
                    let charge = times(quantity, rate).record(control);
                    ledger.increase(control, Field::Cash, broker, charge);
                    ledger.increase(control, Field::BusinessRevenue, broker, charge);
                    ledger.increase_at(
                        control,
                        relationships::field(&config, comptime!(CommercialAccount::Commission)),
                        broker,
                        charge,
                    );
                } else {
                    let field =
                        relationships::field(&config, comptime!(CommercialAccount::BrokerageUnits));
                    let reserved = ledger.value_at(field, broker);
                    ledger.set_at(field, broker, minus(reserved, quantity));
                }
            }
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
        ledger.set_at(
            relationships::field(&config, comptime!(CommercialAccount::BrokerageUnits)),
            actor,
            zero(),
        );
        ledger.set_at(
            relationships::field(&config, comptime!(CommercialAccount::Commission)),
            actor,
            zero(),
        );
    }
}
