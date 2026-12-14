use super::InputGoods;
use crate::configuration::MarketTables;
use crate::*;

#[cube]
pub fn actor_settlement(
    tables: &mut MarketTables,
    economy: &mut EconomyView<'_>,
    proposals: &mut Words,
    scratch: &mut Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    id: u32,
    #[comptime] posting: Posting,
) {
    let mut actor = parameters.count;
    if id < control[CONSTRUCTED_EVENTS_WORD] {
        actor = scratch.get(SortedOrders::of(parameters).buyer(id));
    }
    if actor < parameters.count {
        let other = proposals.get(proposal_word(actor, ProposalLayout::ACTOR));
        let status = KernelEventStatus::load(
            scratch,
            scratch_slot(ScratchRegion::Statuses, parameters.count, actor),
        );
        let eligible = match comptime!(posting) {
            Posting::CheckActor => other != NO_ACTOR,
            _ => status.contains(comptime!(EventStatus::Accepted)),
        };
        if eligible {
            let status = match comptime!(parameters.market) {
                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
                | MarketFlag::Consumer(_)
                | MarketFlag::Household => buyer_settlement(
                    tables, economy, proposals, control, parameters, actor, other, posting,
                ),
                _ => {
                    let mut event = LocalWords::new(EVENT_WORDS);
                    construct(economy, proposals, &mut event, control, parameters, actor);
                    settle(
                        &mut economy.ledger.words,
                        &event,
                        control,
                        actor,
                        economy.ledger.config.state_stride,
                        posting,
                    )
                }
            };
            status.store(
                scratch,
                scratch_slot(ScratchRegion::Statuses, parameters.count, actor),
            );
        }
    }
}

#[cube]
pub fn buyer_settlement(
    tables: &mut MarketTables,
    economy: &mut EconomyView<'_>,
    proposals: &mut Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
    other: u32,
    #[comptime] posting: Posting,
) -> KernelEventStatus {
    let good = parameters.traded_good();
    let mut quantity = proposal_quantity(proposals, actor);
    if comptime!(posting == Posting::ApplyActor)
        && market::exchange::commercial_input(economy.ledger.config, parameters, actor)
    {
        let missing =
            market::exchange::SellerShortage::missing(economy.ledger.config, tables, actor, other);
        quantity = positive(quantity, missing);
        set_proposal_quantity(proposals, actor, quantity);
    }
    let terms = eligibility::TradeFields::new(&economy.actors, economy.ledger.config, other, good);
    let price = economy.ledger.value_at(terms.price, other);
    let retained = eligibility::reserve(tables, &*economy, other, good);
    plus(retained, quantity).faults.record(control);
    let mut status = KernelEventStatus::new(comptime!(EventStatus::Rejected));
    if eligibility::household_purchase(&economy.actors, actor, comptime!(parameters.market)) {
        let total = times(quantity, price.extract(LOW_WORD)).record(control);
        let cash = economy.ledger.value(Field::Cash, actor);
        let stock = plus(
            economy
                .ledger
                .good_value(GoodAccount::Inventory, good, actor),
            quantity,
        );
        let purchased = plus(economy.ledger.value(Field::Purchased, actor), quantity);
        let faults = stock.faults.union(purchased.faults);
        status.replace(KernelEventStatus::decide(!lt(cash, total), faults, control));
        if comptime!(posting == Posting::ApplyActor)
            && status.contains(comptime!(EventStatus::Accepted))
        {
            economy.ledger.set(Field::Cash, actor, minus(cash, total));
            economy
                .ledger
                .set_good(GoodAccount::Inventory, good, actor, stock.value);
            economy.ledger.set(Field::Purchased, actor, purchased.value);
            if good == good_word(Good::Bread) {
                economy.ledger.set(Field::FoodPrice, actor, price);
            }
        }
    } else {
        status.replace(receive_shipment(
            tables,
            economy,
            control,
            parameters,
            actor,
            other,
            quantity,
            price,
            comptime!(posting),
        ));
    }
    status
}

#[cube]
fn receive_shipment(
    tables: &mut MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
    other: u32,
    quantity: Ticks,
    price: Ticks,
    #[comptime] posting: Posting,
) -> KernelEventStatus {
    let config = economy.ledger.config;
    let good = parameters.traded_good();
    let route = routing::Route::road(routing::travel_days(
        economy.actors.distance(actor, other),
        config.shipment_speed,
    ));
    let trip = economy.actors.distance(actor, other);
    let payment = cartage::FreightPayment::new(&*economy, actor, trip);
    let cost = payment.buyer_cost(quantity, price.extract(LOW_WORD), control);
    let slot = cartage::booking_field(config, good, parameters.day, route.days, trip);
    let cash = economy.ledger.value(Field::Cash, actor);
    let incoming = plus(economy.ledger.value_at(slot, actor), quantity);
    let transit_good = plus(
        economy.ledger.good_value(GoodAccount::Transit, good, actor),
        quantity,
    );
    let transit = plus(economy.ledger.value(Field::Transit, actor), quantity);
    let purchased = plus(economy.ledger.value(Field::Purchased, actor), quantity);
    let mut faults = incoming
        .faults
        .union(transit_good.faults)
        .union(transit.faults)
        .union(purchased.faults);
    let mut waiting = zero();
    let mut payable = zero();
    if trip > 0 {
        let freight = times(quantity, cartage::rate(config, route.days)).record(control);
        let orders = plus(economy.ledger.value(Field::RoadFreight, actor), quantity);
        let fees = plus(economy.ledger.value_at(payment.account, actor), freight);
        faults.insert(orders.faults.union(fees.faults));
        waiting = orders.value;
        payable = fees.value;
    }
    let status = KernelEventStatus::decide(!lt(cash, cost), faults, control);
    if comptime!(posting == Posting::ApplyActor)
        && status.contains(comptime!(EventStatus::Accepted))
    {
        tables.mark_ring_occupancy(actor, good - 1);
        economy.ledger.set(Field::Cash, actor, minus(cash, cost));
        economy.ledger.set_at(slot, actor, incoming.value);
        if trip > 0 {
            economy.ledger.set_at(payment.account, actor, payable);
            economy.ledger.set(Field::RoadFreight, actor, waiting);
        }
        let delivered = cartage::road_price(config, control, price, trip, route.days);
        InputGoods::record_cost(&mut economy.ledger, &economy.actors, actor, good, delivered);
        economy
            .ledger
            .set_good(GoodAccount::Transit, good, actor, transit_good.value);
        economy.ledger.set(Field::Transit, actor, transit.value);
        economy.ledger.set(Field::Purchased, actor, purchased.value);
    }
    status
}

#[derive(CubeType, Clone, Copy)]
pub struct PeerOffer {
    pub actor: u32,
    pub peer: u32,
    pub status: KernelEventStatus,
}

#[derive(CubeType, Clone, Copy)]
pub struct PeerBalances {
    cash: Ticks,
    escrow: Ticks,
    slots: Ticks,
    second_stock: Ticks,
    first_used: Ticks,
    second_used: Ticks,
    stock: Ticks,
    pipeline: Ticks,
    used: Ticks,
    sales: Ticks,
    final_sales: Ticks,
    quote: u32,
    reserve: Ticks,
}

#[cube]
impl PeerBalances {
    pub fn available_stock(&self) -> Ticks {
        positive(self.stock, self.reserve)
    }

    pub fn new(
        tables: &MarketTables,
        economy: &mut EconomyView<'_>,
        parameters: &EconomyParameters,
        peer: u32,
    ) -> Self {
        let mut balances = PeerBalances {
            cash: zero(),
            escrow: zero(),
            slots: zero(),
            second_stock: zero(),
            first_used: zero(),
            second_used: zero(),
            stock: zero(),
            pipeline: zero(),
            used: zero(),
            sales: zero(),
            final_sales: zero(),
            quote: 0,
            reserve: zero(),
        };
        match comptime!(parameters.market) {
            MarketFlag::Labor => {
                balances.cash = economy.ledger.value(Field::Cash, peer);
                balances.escrow = economy.ledger.value(Field::Escrow, peer);
                balances.slots = economy.ledger.value(Field::Slots, peer);
                balances.pipeline = economy.ledger.value(Field::Pipeline, peer);
                balances.quote = economy.ledger.number(Field::Wage, peer);
                balances.used = economy.ledger.value(Field::Used, peer);
                let goods = InputGoods::load(&economy.ledger, peer);
                let first = goods.first;
                let second = goods.second;
                if first > 0 {
                    balances.stock = economy
                        .ledger
                        .good_value(GoodAccount::Inventory, first, peer);
                    balances.first_used = economy.ledger.good_value(GoodAccount::Used, first, peer);
                }
                if second > 0 {
                    balances.second_stock =
                        economy
                            .ledger
                            .good_value(GoodAccount::Inventory, second, peer);
                    balances.second_used =
                        economy.ledger.good_value(GoodAccount::Used, second, peer);
                }
            }
            MarketFlag::Payroll => (),
            _ => {
                let good = parameters.traded_good();
                balances.cash = economy.ledger.value(Field::Cash, peer);
                balances.reserve = eligibility::reserve(tables, &*economy, peer, good);
                let terms = eligibility::TradeFields::new(
                    &economy.actors,
                    economy.ledger.config,
                    peer,
                    good,
                );
                balances.stock = economy.ledger.value_at(terms.stock, peer);
                balances.sales = economy.ledger.value_at(terms.sales, peer);
                balances.final_sales = economy.ledger.value_at(
                    LedgerField::retail(
                        economy.ledger.config,
                        good,
                        comptime!(bad_econ_domain::RetailAccount::SoldFinal),
                    ),
                    peer,
                );
                balances.quote = economy.ledger.number_at(terms.price, peer);
            }
        }
        balances
    }

    pub fn offer(
        &mut self,
        tables: &mut MarketTables,
        economy: &mut EconomyView<'_>,
        proposals: &mut Words,
        control: &mut [u32],
        parameters: &EconomyParameters,
        offer: PeerOffer,
    ) -> KernelEventStatus {
        let ledger = &economy.ledger;
        let config = ledger.config;
        let actor = offer.actor;
        let peer = offer.peer;
        let prior = offer.status;
        let mut quantity = proposal_quantity(proposals, actor);
        if comptime!(parameters.market == MarketFlag::Household) && lt(self.reserve, self.stock) {
            quantity = minimum(quantity, self.available_stock());
            set_proposal_quantity(proposals, actor, quantity);
        }
        let mut valid = prior.contains(comptime!(EventStatus::Accepted));
        let mut faults = KernelFaults::none();
        let mut next_cash = self.cash;
        let mut next_escrow = self.escrow;
        let mut next_slots = self.slots;
        let mut next_stock = self.stock;
        let mut next_second_stock = self.second_stock;
        let mut next_first_used = self.first_used;
        let mut next_second_used = self.second_used;
        let mut next_pipeline = self.pipeline;
        let mut next_used = self.used;
        let mut next_sales = self.sales;
        let mut next_final_sales = self.final_sales;
        match comptime!(parameters.market) {
            MarketFlag::Labor => {
                let mut shifts = employment::shifts(config, quantity);
                let mut rate = self.quote;
                if comptime!(config.bargaining.wages == WageSetting::Bargained) {
                    rate = quantity.extract(LOW_WORD);
                }
                let labor = ledger.number(Field::LaborMinutes, peer);
                let goods = InputGoods::load(ledger, peer);
                let first = goods.first;
                let second = goods.second;
                let unit_input = ledger.value(Field::InputTicks, peer);
                if comptime!(config.household_members == HouseholdMembers::Multiple) {
                    shifts = minimum(ticks(shifts, 0), self.slots).extract(LOW_WORD);
                    shifts = batch::bounded_capacity(self.cash, times32(rate, labor), shifts);
                    shifts = batch::bounded_capacity(
                        self.stock,
                        select(first > 0, unit_input, zero()),
                        shifts,
                    );
                    shifts = batch::bounded_capacity(
                        self.second_stock,
                        select(second > 0, unit_input, zero()),
                        shifts,
                    );
                    proposals.set(proposal_word(actor, ProposalLayout::QUANTITY_HIGH), shifts);
                    valid = valid && shifts > 0;
                }
                let wage = times32(rate, labor * shifts);
                let output = times32(ledger.number(Field::OutputTicks, peer), shifts);
                let escrow = plus(self.escrow, wage);
                let pipeline = plus(self.pipeline, output);
                faults.insert(escrow.faults.union(pipeline.faults));
                valid = valid && !lt(self.cash, wage) && !lt(self.slots, ticks(shifts, 0));
                next_cash = minus(self.cash, wage);
                next_escrow = escrow.value;
                next_slots = minus(self.slots, ticks(shifts, 0));
                next_pipeline = pipeline.value;
                let scaled_input = times(unit_input, shifts);
                faults.insert(scaled_input.faults);
                let input = scaled_input.value;
                let mut total_input = zero();
                if first > 0 {
                    let used = plus(self.first_used, input);
                    faults.insert(used.faults);
                    valid = valid && !lt(self.stock, input);
                    next_stock = minus(self.stock, input);
                    next_first_used = used.value;
                    total_input = input;
                }
                if second > 0 {
                    let used = plus(self.second_used, input);
                    faults.insert(used.faults);
                    valid = valid && !lt(self.second_stock, input);
                    next_second_stock = minus(self.second_stock, input);
                    next_second_used = used.value;
                    total_input = plus(total_input, input).record(control);
                }
                let used = plus(self.used, total_input);
                faults.insert(used.faults);
                next_used = used.value;
            }
            MarketFlag::Payroll => (),
            _ => {
                let available = self.available_stock();
                if market::exchange::commercial_input(config, parameters, actor)
                    && valid
                    && lt(available, quantity)
                {
                    let fill = select(
                        comptime!(
                            config.commercial_networks
                                == bad_econ_domain::enterprise::CommercialNetworks::Enabled
                        ),
                        available,
                        zero(),
                    );
                    market::exchange::SellerShortage {
                        seller: peer,
                        missing: minus(quantity, fill),
                    }
                    .store(config, tables, actor);
                    quantity = fill;
                    valid = !equal(fill, zero());
                }
                let cost = times(quantity, self.quote).record(control);
                let cash = plus(self.cash, cost);
                let sales = plus(self.sales, quantity);
                let final_use = !market::pricing::merchant(ledger, actor);
                let final_sales = plus(self.final_sales, select(final_use, quantity, zero()));
                faults.insert(cash.faults.union(sales.faults).union(final_sales.faults));
                valid = valid && !lt(available, quantity);
                next_cash = cash.value;
                next_stock = minus(self.stock, quantity);
                next_sales = sales.value;
                next_final_sales = final_sales.value;
            }
        }
        let status = KernelEventStatus::decide_after(&prior, valid, faults, control);
        if status.contains(comptime!(EventStatus::Accepted)) {
            self.cash = next_cash;
            self.escrow = next_escrow;
            self.slots = next_slots;
            self.stock = next_stock;
            self.second_stock = next_second_stock;
            self.first_used = next_first_used;
            self.second_used = next_second_used;
            self.pipeline = next_pipeline;
            self.used = next_used;
            self.sales = next_sales;
            self.final_sales = next_final_sales;
        }
        status
    }

    pub fn store(&self, economy: &mut EconomyView<'_>, parameters: &EconomyParameters, peer: u32) {
        match comptime!(parameters.market) {
            MarketFlag::Labor => {
                economy.ledger.set(Field::Cash, peer, self.cash);
                economy.ledger.set(Field::Escrow, peer, self.escrow);
                economy.ledger.set(Field::Slots, peer, self.slots);
                economy.ledger.set(Field::Pipeline, peer, self.pipeline);
                let goods = InputGoods::load(&economy.ledger, peer);
                let first = goods.first;
                let second = goods.second;
                economy.ledger.set(Field::Used, peer, self.used);
                if first > 0 {
                    economy
                        .ledger
                        .set_good(GoodAccount::Inventory, first, peer, self.stock);
                    economy
                        .ledger
                        .set_good(GoodAccount::Used, first, peer, self.first_used);
                }
                if second > 0 {
                    economy.ledger.set_good(
                        GoodAccount::Inventory,
                        second,
                        peer,
                        self.second_stock,
                    );
                    economy
                        .ledger
                        .set_good(GoodAccount::Used, second, peer, self.second_used);
                }
            }
            MarketFlag::Payroll => (),
            _ => {
                let good = parameters.traded_good();
                economy.ledger.set(Field::Cash, peer, self.cash);
                economy.ledger.set_at(
                    eligibility::trade_stock_field(economy.ledger.config, good),
                    peer,
                    self.stock,
                );
                economy.ledger.set_at(
                    eligibility::TradeFields::new(
                        &economy.actors,
                        economy.ledger.config,
                        peer,
                        good,
                    )
                    .sales,
                    peer,
                    self.sales,
                );
                economy.ledger.set_at(
                    LedgerField::retail(
                        economy.ledger.config,
                        good,
                        comptime!(bad_econ_domain::RetailAccount::SoldFinal),
                    ),
                    peer,
                    self.final_sales,
                );
            }
        }
    }
}
