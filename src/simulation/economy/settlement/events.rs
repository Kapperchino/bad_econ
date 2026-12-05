use super::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::simulation::economy::*;
use crate::simulation::storage::codes::field_word;
use crate::simulation::storage::state::good_column;
use crate::simulation::storage::tiles::{LocalWords, WordStore, WordStoreExpand};

#[derive(CubeType, Clone, Copy)]
struct KernelLeg {
    field: u32,
    actor: u32,
    debit: Ticks,
    credit: Ticks,
    authorization: KernelAuthorization,
    guard: Ticks,
}

#[derive(CubeType)]
struct EventBuilder<'a> {
    bundles: &'a mut LocalWords,
    config: &'a EconomyConfig,
    position: usize,
}
#[cube]
impl<'a> EventBuilder<'a> {
    fn new(bundles: &'a mut LocalWords, config: &'a EconomyConfig, event: u32) -> Self {
        let position = event as usize * EVENT_WORDS;
        for slot in 0u32..MAX_LEGS as u32 {
            for word in 0..LEG_WORDS {
                bundles.put(
                    (position + slot as usize * LEG_WORDS + word) as u32,
                    select(word == LegLayout::COORDINATE, EMPTY, 0u32),
                );
            }
        }
        EventBuilder::<'a> {
            bundles,
            config,
            position,
        }
    }
    fn leg(&mut self, leg: KernelLeg) {
        let base = self.position;
        self.bundles.put(
            (base + LegLayout::COORDINATE) as u32,
            self.config.coordinate(leg.field, leg.actor),
        );
        self.bundles.put(
            (base + LegLayout::DEBIT_LOW) as u32,
            leg.debit.extract(LOW_WORD),
        );
        self.bundles.put(
            (base + LegLayout::DEBIT_HIGH) as u32,
            leg.debit.extract(HIGH_WORD),
        );
        self.bundles.put(
            (base + LegLayout::CREDIT_LOW) as u32,
            leg.credit.extract(LOW_WORD),
        );
        self.bundles.put(
            (base + LegLayout::CREDIT_HIGH) as u32,
            leg.credit.extract(HIGH_WORD),
        );
        self.bundles.put(
            (base + LegLayout::AUTHORIZATION) as u32,
            leg.authorization.bits(),
        );
        self.bundles.put(
            (base + LegLayout::GUARD_LOW) as u32,
            leg.guard.extract(LOW_WORD),
        );
        self.bundles.put(
            (base + LegLayout::GUARD_HIGH) as u32,
            leg.guard.extract(HIGH_WORD),
        );
        self.position += LEG_WORDS;
    }

    fn transfer(&mut self, field: u32, actor: u32, debit: Ticks, credit: Ticks) {
        self.leg(KernelLeg {
            field,
            actor,
            debit,
            credit,
            authorization: KernelAuthorization::new(comptime!(AuthorizationFlags::empty())),
            guard: ticks(0u32, 0u32),
        });
    }

    fn guarded(
        &mut self,
        field: u32,
        actor: u32,
        debit: Ticks,
        credit: Ticks,
        guard: Ticks,
        #[comptime] authorization: AuthorizationFlags,
    ) {
        self.leg(KernelLeg {
            field,
            actor,
            debit,
            credit,
            authorization: KernelAuthorization::new(authorization),
            guard,
        });
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::simulation::economy) enum EventStorage {
    Buffer,
    Local,
}

#[cube]
pub(in crate::simulation::economy) fn store_event(
    event: &LocalWords,
    bundles: &mut Words,
    id: u32,
) {
    let base = id * comptime!(EVENT_WORDS as u32);
    for word in 0..comptime!(EVENT_WORDS as u32) {
        bundles.set(base + word, event.word(word));
    }
}

#[cube]
pub(in crate::simulation::economy) fn construct(
    economy: &mut EconomyView<'_>,
    proposals: &mut Words,
    bundles: &mut LocalWords,
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    id: u32,
    #[comptime] storage: EventStorage,
) {
    let config = economy.ledger.config;
    if id < parameters.count {
        let actor = id + parameters.offset;
        let other = proposals.get(proposal_word(actor, ProposalLayout::ACTOR));
        let mut event = EventBuilder::new(bundles, config, 0u32);
        let quantity = ticks(
            proposals.get(proposal_word(actor, ProposalLayout::QUANTITY_LOW)),
            proposals.get(proposal_word(actor, ProposalLayout::QUANTITY_HIGH)),
        );
        let trip = proposals.get(proposal_word(actor, ProposalLayout::DISTANCE));
        let zero = ticks(0u32, 0u32);
        if other != NO_ACTOR {
            if comptime!(storage == EventStorage::Buffer) {
                control[CONSTRUCTED_EVENTS_WORD].fetch_add(1u32);
            }
            match comptime!(parameters.market) {
                MarketFlag::Labor => {
                    let shifts = employment::shifts(config, quantity);
                    let labor = economy.ledger.number(Field::LaborMinutes, other);
                    let mut offered_wage = economy.ledger.number(Field::Wage, other);
                    if comptime!(config.bargaining.enabled == Feature::Enabled) {
                        offered_wage = quantity.extract(LOW_WORD);
                    }
                    let wage = times32(offered_wage, labor * shifts);
                    event.transfer(field_word(Field::Cash), other, wage, zero);
                    event.transfer(field_word(Field::Escrow), other, zero, wage);
                    event.transfer(field_word(Field::Slots), other, ticks(shifts, 0u32), zero);
                    event.transfer(
                        field_word(Field::Time),
                        actor,
                        ticks(
                            (labor + ceildiv(trip, config.commute_speed) * COMMUTE_LEGS) * shifts,
                            0u32,
                        ),
                        zero,
                    );
                    event.transfer(
                        field_word(Field::Employer),
                        actor,
                        zero,
                        ticks(other + 1u32, 0u32),
                    );
                    event.transfer(field_word(Field::Due), actor, zero, wage);
                    event.guarded(
                        field_word(Field::Employed),
                        actor,
                        zero,
                        ticks(shifts, 0u32),
                        zero,
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                    event.transfer(
                        field_word(Field::Hours),
                        actor,
                        zero,
                        ticks(labor * shifts, 0u32),
                    );
                    event.transfer(
                        field_word(Field::Pipeline),
                        other,
                        zero,
                        ticks(
                            economy.ledger.number(Field::OutputTicks, other) * shifts,
                            0u32,
                        ),
                    );
                    event.guarded(
                        field_word(Field::Wage),
                        other,
                        zero,
                        zero,
                        economy.ledger.value(Field::Wage, other),
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                    let mut total_used = zero;
                    for input in 0u32..INPUT_SLOTS {
                        let good = economy.ledger.number_at(input_good_field(input), other);
                        if good > 0 {
                            let amount =
                                times(economy.ledger.value(Field::InputTicks, other), shifts)
                                    .record(control);
                            event.transfer(good, other, amount, zero);
                            event.transfer(
                                good_column(GoodAccount::Used, good),
                                other,
                                zero,
                                amount,
                            );
                            total_used = plus(total_used, amount).record(control);
                        }
                    }
                    event.transfer(field_word(Field::Used), other, zero, total_used);
                }
                MarketFlag::Payroll => {
                    let mut net = quantity;
                    let prior = economy.ledger.value(Field::GrossIncome, actor);
                    event.guarded(
                        field_word(Field::GrossIncome),
                        actor,
                        zero,
                        quantity,
                        prior,
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                    if comptime!(config.payroll == Feature::Enabled) {
                        let accrued = plus(prior, quantity).record(control);
                        let members = employment::payroll_members(&economy.actors, config, actor);
                        let before = PayrollAccrual::new(prior, members, config, control);
                        let after = PayrollAccrual::new(accrued, members, config, control);
                        net = minus(after.net, before.net);
                        event.guarded(
                            field_word(Field::PayrollReserve),
                            actor,
                            before.reserve,
                            after.reserve,
                            before.reserve,
                            comptime!(AuthorizationFlags::EQUAL),
                        );
                        event.transfer(
                            field_word(Field::TaxTreasury),
                            actor,
                            zero,
                            minus(after.tax, before.tax),
                        );
                        event.transfer(
                            field_word(Field::ChargeTreasury),
                            actor,
                            zero,
                            minus(after.charge, before.charge),
                        );
                    }
                    event.transfer(field_word(Field::Escrow), other, quantity, zero);
                    event.transfer(field_word(Field::Due), actor, quantity, zero);
                    event.transfer(field_word(Field::Cash), actor, zero, net);
                    event.guarded(
                        field_word(Field::Employer),
                        actor,
                        zero,
                        zero,
                        ticks(other + 1u32, 0u32),
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                }
                MarketFlag::Distribution => {
                    event.transfer(field_word(Field::Cash), actor, quantity, zero);
                    event.transfer(field_word(Field::Cash), other, zero, quantity);
                }
                MarketFlag::Input(InputMarket::Construction) => {
                    let price = economy.ledger.number(Field::Price, other);
                    let cost = times(quantity, price).record(control);
                    event.transfer(field_word(Field::Cash), actor, cost, zero);
                    event.transfer(field_word(Field::Cash), other, zero, cost);
                    event.transfer(field_word(Field::Pipeline), other, quantity, zero);
                    event.transfer(field_word(Field::Construction), actor, zero, quantity);
                    event.transfer(field_word(Field::Sales), other, zero, quantity);
                    event.transfer(field_word(Field::Purchased), actor, zero, quantity);
                    if economy.actors.kind(actor).produces(Good::Housing) {
                        event.transfer(
                            field_word(Field::FirstInputCost),
                            actor,
                            economy.ledger.value(Field::FirstInputCost, actor),
                            ticks(price, 0),
                        );
                    }
                }
                _ => {
                    let good = parameters.traded_good();
                    let terms = household_production::TradeFields::new(
                        &economy.actors,
                        config,
                        other,
                        good,
                    );
                    let price = economy.ledger.value_at(terms.price, other);
                    let cost = times(quantity, price.extract(LOW_WORD)).record(control);
                    let retained = household_production::reserve(&*economy, other, good);
                    event.guarded(
                        good,
                        other,
                        quantity,
                        zero,
                        plus(retained, quantity).record(control),
                        comptime!(AuthorizationFlags::AT_LEAST),
                    );
                    if market_is_purchase_for_household(
                        &economy.actors,
                        actor,
                        comptime!(parameters.market),
                    ) {
                        event.transfer(field_word(Field::Cash), actor, cost, zero);
                        event.transfer(field_word(Field::Cash), other, zero, cost);
                        event.transfer(good, actor, zero, quantity);
                        if good == good_word(Good::Bread) {
                            event.transfer(
                                field_word(Field::FoodPrice),
                                actor,
                                economy.ledger.value(Field::FoodPrice, actor),
                                price,
                            );
                        }
                    } else {
                        let trip = economy.actors.distance(actor, other);
                        let payment = cartage::FreightPayment::new(&*economy, actor, other, trip);
                        let freight = times(quantity, payment.seller_rate).record(control);
                        let payment_due =
                            plus(cost, times(quantity, payment.buyer_rate).record(control))
                                .record(control);
                        let route =
                            railway::FreightRoute::by_road(&economy.actors, config, actor, other);
                        let slot =
                            cartage::booking_field(config, good, parameters.day, route.days, trip);
                        if trip > 0 {
                            event.transfer(
                                payment.account,
                                actor,
                                zero,
                                times(quantity, cartage::rate(config, route.days)).record(control),
                            );
                            event.transfer(field_word(Field::RoadFreight), actor, zero, quantity);
                        }
                        if payment.seller_rate > 0 {
                            event.transfer(
                                field_word(Field::OutboundFreight),
                                other,
                                zero,
                                freight,
                            );
                        }
                        event.transfer(field_word(Field::Cash), actor, payment_due, zero);
                        event.transfer(
                            field_word(Field::Cash),
                            other,
                            positive(freight, cost),
                            positive(cost, freight),
                        );
                        config.mark_ring_occupancy(actor, good - 1);
                        event.transfer(slot, actor, zero, quantity);
                        let delivered = cartage::road_price(
                            config,
                            control,
                            economy.ledger.value_at(terms.price, other),
                            trip,
                            route.days,
                        );
                        let delivered = select(
                            payment.seller_rate > 0,
                            economy.ledger.value_at(terms.price, other),
                            delivered,
                        );
                        for input in 0u32..INPUT_SLOTS {
                            if economy.ledger.number_at(input_good_field(input), actor) == good {
                                let cost_field = input_cost_field(input);
                                event.transfer(
                                    cost_field,
                                    actor,
                                    economy.ledger.value_at(cost_field, actor),
                                    delivered,
                                );
                            }
                        }
                        if pricing::merchant(&economy.ledger, actor) {
                            let cost_field = pricing::cost_field(
                                config,
                                economy.actors.kind(actor).output(),
                                good,
                            );
                            event.transfer(
                                cost_field,
                                actor,
                                economy.ledger.value_at(cost_field, actor),
                                delivered,
                            );
                        }
                        event.transfer(
                            good_column(GoodAccount::Transit, good),
                            actor,
                            zero,
                            quantity,
                        );
                        event.transfer(field_word(Field::Transit), actor, zero, quantity);
                    }
                    event.transfer(terms.sales, other, zero, quantity);
                    event.transfer(field_word(Field::Purchased), actor, zero, quantity);
                    event.guarded(
                        terms.price,
                        other,
                        zero,
                        zero,
                        economy.ledger.value_at(terms.price, other),
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                }
            }
        }
    }
}
