use super::{INPUT_SLOTS, input_good_field};

use crate::*;
use bad_econ_compute::storage::tiles::{LocalWords, WordStore, WordStoreExpand};

#[derive(CubeType, Clone, Copy)]
struct KernelLeg {
    field: LedgerField,
    actor: u32,
    debit: Ticks,
    credit: Ticks,
    authorization: KernelAuthorization,
    guard: Ticks,
}

#[derive(CubeType)]
struct EventBuilder<'a> {
    bundles: &'a mut LocalWords,
    position: usize,
}
#[cube]
impl<'a> EventBuilder<'a> {
    fn new(bundles: &'a mut LocalWords, event: u32) -> Self {
        let position = event as usize * EVENT_WORDS;
        for slot in 0u32..MAX_LEGS as u32 {
            for word in 0..LEG_WORDS {
                bundles.put(
                    (position + slot as usize * LEG_WORDS + word) as u32,
                    select(word == LegLayout::COORDINATE, EMPTY, 0u32),
                );
            }
        }
        EventBuilder::<'a> { bundles, position }
    }
    fn leg(&mut self, leg: KernelLeg) {
        let base = self.position;
        self.bundles.put(
            (base + LegLayout::COORDINATE) as u32,
            leg.field.posted(leg.actor),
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

    fn transfer(&mut self, field: LedgerField, actor: u32, debit: Ticks, credit: Ticks) {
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
        field: LedgerField,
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

#[cube]
pub fn construct(
    economy: &mut EconomyView<'_>,
    proposals: &mut Words,
    bundles: &mut LocalWords,
    control: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
) {
    let config = economy.ledger.config;
    if actor < parameters.count {
        let other = proposals.get(proposal_word(actor, ProposalLayout::ACTOR));
        let mut event = EventBuilder::new(bundles, 0u32);
        let quantity = proposal_quantity(proposals, actor);
        let trip = proposals.get(proposal_word(actor, ProposalLayout::DISTANCE));
        let zero = ticks(0u32, 0u32);
        if other != NO_ACTOR {
            match comptime!(parameters.market) {
                MarketFlag::Labor => {
                    let shifts = employment::shifts(config, quantity);
                    let labor = economy.ledger.number(Field::LaborMinutes, other);
                    let mut offered_wage = economy.ledger.number(Field::Wage, other);
                    if comptime!(config.bargaining.wages == WageSetting::Bargained) {
                        offered_wage = quantity.extract(LOW_WORD);
                    }
                    let wage = times32(offered_wage, labor * shifts);
                    event.transfer(LedgerField::of(config, Field::Cash), other, wage, zero);
                    event.transfer(LedgerField::of(config, Field::Escrow), other, zero, wage);
                    event.transfer(
                        LedgerField::of(config, Field::Slots),
                        other,
                        ticks(shifts, 0u32),
                        zero,
                    );
                    event.transfer(
                        LedgerField::of(config, Field::Time),
                        actor,
                        ticks(
                            (labor + ceildiv(trip, config.commute_speed) * COMMUTE_LEGS) * shifts,
                            0u32,
                        ),
                        zero,
                    );
                    event.transfer(
                        LedgerField::of(config, Field::Employer),
                        actor,
                        zero,
                        ticks(other + 1u32, 0u32),
                    );
                    event.transfer(LedgerField::of(config, Field::Due), actor, zero, wage);
                    event.guarded(
                        LedgerField::of(config, Field::Employed),
                        actor,
                        zero,
                        ticks(shifts, 0u32),
                        zero,
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                    event.transfer(
                        LedgerField::of(config, Field::Hours),
                        actor,
                        zero,
                        ticks(labor * shifts, 0u32),
                    );
                    event.transfer(
                        LedgerField::of(config, Field::Pipeline),
                        other,
                        zero,
                        ticks(
                            economy.ledger.number(Field::OutputTicks, other) * shifts,
                            0u32,
                        ),
                    );
                    event.guarded(
                        LedgerField::of(config, Field::Wage),
                        other,
                        zero,
                        zero,
                        economy.ledger.value(Field::Wage, other),
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                    let mut total_used = zero;
                    for input in 0u32..INPUT_SLOTS {
                        let good = economy
                            .ledger
                            .number_at(input_good_field(config, input), other);
                        if good > 0 {
                            let amount =
                                times(economy.ledger.value(Field::InputTicks, other), shifts)
                                    .record(control);
                            event.transfer(
                                LedgerField::good(config, GoodAccount::Inventory, good),
                                other,
                                amount,
                                zero,
                            );
                            event.transfer(
                                LedgerField::good(config, GoodAccount::Used, good),
                                other,
                                zero,
                                amount,
                            );
                            total_used = plus(total_used, amount).record(control);
                        }
                    }
                    event.transfer(
                        LedgerField::of(config, Field::Used),
                        other,
                        zero,
                        total_used,
                    );
                }
                MarketFlag::Payroll => {
                    let mut net = quantity;
                    let prior = economy.ledger.value(Field::GrossIncome, actor);
                    event.guarded(
                        LedgerField::of(config, Field::GrossIncome),
                        actor,
                        zero,
                        quantity,
                        prior,
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                    if comptime!(config.payroll == PayrollTax::Withheld) {
                        let accrued = plus(prior, quantity).record(control);
                        let members = employment::payroll_members(&economy.actors, config, actor);
                        let before = PayrollAccrual::new(prior, members, config, control);
                        let after = PayrollAccrual::new(accrued, members, config, control);
                        net = minus(after.net, before.net);
                        event.guarded(
                            LedgerField::of(config, Field::PayrollReserve),
                            actor,
                            before.reserve,
                            after.reserve,
                            before.reserve,
                            comptime!(AuthorizationFlags::EQUAL),
                        );
                        event.transfer(
                            LedgerField::of(config, Field::TaxTreasury),
                            actor,
                            zero,
                            minus(after.tax, before.tax),
                        );
                        event.transfer(
                            LedgerField::of(config, Field::ChargeTreasury),
                            actor,
                            zero,
                            minus(after.charge, before.charge),
                        );
                    }
                    event.transfer(
                        LedgerField::of(config, Field::Escrow),
                        other,
                        quantity,
                        zero,
                    );
                    event.transfer(LedgerField::of(config, Field::Due), actor, quantity, zero);
                    event.transfer(LedgerField::of(config, Field::Cash), actor, zero, net);
                    event.guarded(
                        LedgerField::of(config, Field::Employer),
                        actor,
                        zero,
                        zero,
                        ticks(other + 1u32, 0u32),
                        comptime!(AuthorizationFlags::EQUAL),
                    );
                }
                MarketFlag::Input(InputMarket::Construction) => {
                    let price = economy.ledger.number(Field::Price, other);
                    let cost = times(quantity, price).record(control);
                    event.transfer(LedgerField::of(config, Field::Cash), actor, cost, zero);
                    event.transfer(LedgerField::of(config, Field::Cash), other, zero, cost);
                    event.transfer(
                        LedgerField::of(config, Field::Pipeline),
                        other,
                        quantity,
                        zero,
                    );
                    event.transfer(
                        LedgerField::of(config, Field::Construction),
                        actor,
                        zero,
                        quantity,
                    );
                    event.transfer(LedgerField::of(config, Field::Sales), other, zero, quantity);
                    event.transfer(
                        LedgerField::of(config, Field::Purchased),
                        actor,
                        zero,
                        quantity,
                    );
                    if economy.actors.kind(actor).produces(Good::Housing) {
                        event.transfer(
                            LedgerField::of(config, Field::FirstInputCost),
                            actor,
                            economy.ledger.value(Field::FirstInputCost, actor),
                            ticks(price, 0),
                        );
                    }
                }
                _ => (),
            }
        }
    }
}

#[cube]
fn leg_word(slot: u32) -> u32 {
    slot * LEG_WORDS as u32
}

#[cube]
pub fn apply(balances: &mut Words, event: &LocalWords, control: &mut [u32]) -> KernelEventStatus {
    settle(balances, event, control, 0, 1, comptime!(Posting::All))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Posting {
    All,
    CheckActor,
    ApplyActor,
}

#[cube]
pub fn settle(
    balances: &mut Words,
    event: &LocalWords,
    control: &mut [u32],
    actor: u32,
    actors: u32,
    #[comptime] posting: Posting,
) -> KernelEventStatus {
    let mut valid = true;
    let mut faults = KernelFaults::none();
    let mut after = Array::<u32>::new(MAX_LEGS * TICK_WORDS);
    for slot in 0..MAX_LEGS as u32 {
        let base = leg_word(slot);
        let cell = event.word(base + comptime!(LegLayout::COORDINATE as u32));
        let relevant = comptime!(posting == Posting::All) || cell % actors == actor;
        if cell != EMPTY && relevant {
            if cell < balances.len() / TICK_WORDS as u32 {
                let balance = read_ticks(balances, cell);
                let debit = ticks(
                    event.word(base + comptime!(LegLayout::DEBIT_LOW as u32)),
                    event.word(base + comptime!(LegLayout::DEBIT_HIGH as u32)),
                );
                let credit = ticks(
                    event.word(base + comptime!(LegLayout::CREDIT_LOW as u32)),
                    event.word(base + comptime!(LegLayout::CREDIT_HIGH as u32)),
                );
                let guard = ticks(
                    event.word(base + comptime!(LegLayout::GUARD_LOW as u32)),
                    event.word(base + comptime!(LegLayout::GUARD_HIGH as u32)),
                );
                let funded = !lt(balance, debit);
                valid = valid && funded;
                let authorization = KernelAuthorization::load(
                    event.word(base + comptime!(LegLayout::AUTHORIZATION as u32)),
                );
                valid = valid && authorization.permits(balance, guard);
                if funded {
                    let proposed = plus(minus(balance, debit), credit);
                    after[(slot * TICK_WORDS as u32) as usize] = proposed.value.extract(LOW_WORD);
                    after[(slot * TICK_WORDS as u32 + 1) as usize] =
                        proposed.value.extract(HIGH_WORD);
                    faults.insert(proposed.faults);
                }
            } else {
                faults.insert(KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)));
            }
        }
    }
    let status = KernelEventStatus::decide(valid, faults, control);
    if comptime!(posting != Posting::CheckActor)
        && status.contains(comptime!(EventStatus::Accepted))
    {
        for slot in 0..MAX_LEGS as u32 {
            let cell = event.word(leg_word(slot) + comptime!(LegLayout::COORDINATE as u32));
            let relevant = comptime!(posting == Posting::All) || cell % actors == actor;
            if cell != EMPTY && relevant {
                store(
                    balances,
                    cell,
                    ticks(
                        after[(slot * TICK_WORDS as u32) as usize],
                        after[(slot * TICK_WORDS as u32 + 1) as usize],
                    ),
                );
            }
        }
    }
    status
}
