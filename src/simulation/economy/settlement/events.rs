use super::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::simulation::economy::*;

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
    bundles: &'a mut [u32],
    config: &'a EconomyConfig,
    position: usize,
}
#[cube]
impl<'a> EventBuilder<'a> {
    fn new(bundles: &'a mut [u32], config: &'a EconomyConfig, event: u32) -> Self {
        let position = event as usize * EVENT_WORDS;
        for slot in 0u32..MAX_LEGS as u32 {
            for word in 0..LEG_WORDS {
                bundles[position + slot as usize * LEG_WORDS + word] =
                    select(word == LegLayout::COORDINATE, EMPTY, 0u32);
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
        self.bundles[base + LegLayout::COORDINATE] = self.config.coordinate(leg.field, leg.actor);
        self.bundles[base + LegLayout::DEBIT_LOW] = leg.debit.extract(LOW_WORD);
        self.bundles[base + LegLayout::DEBIT_HIGH] = leg.debit.extract(HIGH_WORD);
        self.bundles[base + LegLayout::CREDIT_LOW] = leg.credit.extract(LOW_WORD);
        self.bundles[base + LegLayout::CREDIT_HIGH] = leg.credit.extract(HIGH_WORD);
        self.bundles[base + LegLayout::AUTHORIZATION] = leg.authorization.bits();
        self.bundles[base + LegLayout::GUARD_LOW] = leg.guard.extract(LOW_WORD);
        self.bundles[base + LegLayout::GUARD_HIGH] = leg.guard.extract(HIGH_WORD);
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
pub(in crate::simulation::economy) fn construct(
    economy: &mut EconomyView<'_>,
    proposals: &mut [u32],
    bundles: &mut [u32],
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    id: u32,
    #[comptime] storage: EventStorage,
) {
    let config = economy.ledger.config;
    if id < parameters.count {
        let actor = id + parameters.offset;
        let other = proposals[actor as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR];
        let event_id = match comptime!(storage) {
            EventStorage::Buffer => id,
            EventStorage::Local => 0,
        };
        let mut event = EventBuilder::new(bundles, config, event_id);
        let quantity = ticks(
            proposals[actor as usize * ProposalLayout::WORDS + ProposalLayout::QUANTITY_LOW],
            proposals[actor as usize * ProposalLayout::WORDS + ProposalLayout::QUANTITY_HIGH],
        );
        let trip = proposals[actor as usize * ProposalLayout::WORDS + ProposalLayout::DISTANCE];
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
                    event.transfer(comptime!(Field::Cash as u32), other, wage, zero);
                    event.transfer(comptime!(Field::Escrow as u32), other, zero, wage);
                    event.transfer(
                        comptime!(Field::Slots as u32),
                        other,
                        ticks(shifts, 0u32),
                        zero,
                    );
                    event.transfer(
                        comptime!(Field::Time as u32),
                        actor,
                        ticks(
                            (labor + ceildiv(trip, config.commute_speed) * COMMUTE_LEGS) * shifts,
                            0u32,
                        ),
                        zero,
                    );
                    event.transfer(
                        comptime!(Field::Employer as u32),
                        actor,
                        zero,
                        ticks(other + 1u32, 0u32),
                    );
                    event.transfer(comptime!(Field::Due as u32), actor, zero, wage);
                    event.guarded(
                        comptime!(Field::Employed as u32),
                        actor,
                        zero,
                        ticks(shifts, 0u32),
                        zero,
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                    event.transfer(
                        comptime!(Field::Hours as u32),
                        actor,
                        zero,
                        ticks(labor * shifts, 0u32),
                    );
                    event.transfer(
                        comptime!(Field::Pipeline as u32),
                        other,
                        zero,
                        ticks(
                            economy.ledger.number(Field::OutputTicks, other) * shifts,
                            0u32,
                        ),
                    );
                    event.guarded(
                        comptime!(Field::Wage as u32),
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
                            event.transfer(USED_FIELDS as u32 + good - 1, other, zero, amount);
                            total_used = plus(total_used, amount).record(control);
                        }
                    }
                    event.transfer(comptime!(Field::Used as u32), other, zero, total_used);
                }
                MarketFlag::Payroll => {
                    let mut net = quantity;
                    let prior = economy.ledger.value(Field::GrossIncome, actor);
                    event.guarded(
                        comptime!(Field::GrossIncome as u32),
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
                            comptime!(Field::PayrollReserve as u32),
                            actor,
                            before.reserve,
                            after.reserve,
                            before.reserve,
                            comptime!(AuthorizationFlags::EQUAL),
                        );
                        event.transfer(
                            comptime!(Field::TaxTreasury as u32),
                            actor,
                            zero,
                            minus(after.tax, before.tax),
                        );
                        event.transfer(
                            comptime!(Field::ChargeTreasury as u32),
                            actor,
                            zero,
                            minus(after.charge, before.charge),
                        );
                    }
                    event.transfer(comptime!(Field::Escrow as u32), other, quantity, zero);
                    event.transfer(comptime!(Field::Due as u32), actor, quantity, zero);
                    event.transfer(comptime!(Field::Cash as u32), actor, zero, net);
                    event.guarded(
                        comptime!(Field::Employer as u32),
                        actor,
                        zero,
                        zero,
                        ticks(other + 1u32, 0u32),
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                }
                MarketFlag::Distribution => {
                    event.transfer(comptime!(Field::Cash as u32), actor, quantity, zero);
                    event.transfer(comptime!(Field::Cash as u32), other, zero, quantity);
                }
                MarketFlag::Input(InputMarket::Construction) => {
                    let price = economy.ledger.number(Field::Price, other);
                    let cost = times(quantity, price).record(control);
                    event.transfer(comptime!(Field::Cash as u32), actor, cost, zero);
                    event.transfer(comptime!(Field::Cash as u32), other, zero, cost);
                    event.transfer(comptime!(Field::Pipeline as u32), other, quantity, zero);
                    event.transfer(comptime!(Field::Construction as u32), actor, zero, quantity);
                    event.transfer(comptime!(Field::Sales as u32), other, zero, quantity);
                    event.transfer(comptime!(Field::Purchased as u32), actor, zero, quantity);
                    if economy.actors.kind(actor).output() == comptime!(Good::Housing as u32) {
                        event.transfer(
                            comptime!(Field::FirstInputCost as u32),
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
                        event.transfer(comptime!(Field::Cash as u32), actor, cost, zero);
                        event.transfer(comptime!(Field::Cash as u32), other, zero, cost);
                        event.transfer(good, actor, zero, quantity);
                        if good == comptime!(Good::Bread as u32) {
                            event.transfer(
                                comptime!(Field::FoodPrice as u32),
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
                            event.transfer(
                                comptime!(Field::RoadFreight as u32),
                                actor,
                                zero,
                                quantity,
                            );
                        }
                        if payment.seller_rate > 0 {
                            event.transfer(
                                comptime!(Field::OutboundFreight as u32),
                                other,
                                zero,
                                freight,
                            );
                        }
                        event.transfer(comptime!(Field::Cash as u32), actor, payment_due, zero);
                        event.transfer(
                            comptime!(Field::Cash as u32),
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
                        event.transfer(TRANSIT_FIELDS as u32 + good - 1, actor, zero, quantity);
                        event.transfer(comptime!(Field::Transit as u32), actor, zero, quantity);
                    }
                    event.transfer(terms.sales, other, zero, quantity);
                    event.transfer(comptime!(Field::Purchased as u32), actor, zero, quantity);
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
