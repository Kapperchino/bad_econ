use super::InputGoods;
use crate::*;

#[cube]
pub fn actor_settlement(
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
            Posting::ApplyActor => status.contains(comptime!(EventStatus::Accepted)),
        };
        if eligible {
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
            .store(
                scratch,
                scratch_slot(ScratchRegion::Statuses, parameters.count, actor),
            );
        }
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct PeerOffer {
    pub actor: u32,
    pub peer: u32,
    pub status: KernelEventStatus,
}

#[derive(CubeType, Clone, Copy)]
pub struct EmployerBalances {
    cash: Ticks,
    escrow: Ticks,
    slots: Ticks,
    second_stock: Ticks,
    first_used: Ticks,
    second_used: Ticks,
    stock: Ticks,
    pipeline: Ticks,
    used: Ticks,
    wage: u32,
}

#[cube]
impl EmployerBalances {
    pub fn new(economy: &mut EconomyView<'_>, peer: u32) -> Self {
        let mut balances = EmployerBalances {
            cash: zero(),
            escrow: zero(),
            slots: zero(),
            second_stock: zero(),
            first_used: zero(),
            second_used: zero(),
            stock: zero(),
            pipeline: zero(),
            used: zero(),
            wage: 0,
        };
        balances.cash = economy.ledger.value(Field::Cash, peer);
        balances.escrow = economy.ledger.value(Field::Escrow, peer);
        balances.slots = economy.ledger.value(Field::Slots, peer);
        balances.pipeline = economy.ledger.value(Field::Pipeline, peer);
        balances.wage = economy.ledger.number(Field::Wage, peer);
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
            balances.second_stock = economy
                .ledger
                .good_value(GoodAccount::Inventory, second, peer);
            balances.second_used = economy.ledger.good_value(GoodAccount::Used, second, peer);
        }
        balances
    }

    pub fn offer(
        &mut self,
        economy: &mut EconomyView<'_>,
        proposals: &mut Words,
        control: &mut [u32],
        offer: PeerOffer,
    ) -> KernelEventStatus {
        let ledger = &economy.ledger;
        let config = ledger.config;
        let actor = offer.actor;
        let peer = offer.peer;
        let prior = offer.status;
        let quantity = proposal_quantity(proposals, actor);
        let mut valid = prior.contains(comptime!(EventStatus::Accepted));
        let mut faults = KernelFaults::none();
        let mut next_stock = self.stock;
        let mut next_second_stock = self.second_stock;
        let mut next_first_used = self.first_used;
        let mut next_second_used = self.second_used;
        let mut shifts = employment::shifts(config, quantity);
        let mut rate = self.wage;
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
            shifts =
                batch::bounded_capacity(self.stock, select(first > 0, unit_input, zero()), shifts);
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
        let next_cash = minus(self.cash, wage);
        let next_escrow = escrow.value;
        let next_slots = minus(self.slots, ticks(shifts, 0));
        let next_pipeline = pipeline.value;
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
        let next_used = used.value;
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
        }
        status
    }

    pub fn store(&self, economy: &mut EconomyView<'_>, peer: u32) {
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
            economy
                .ledger
                .set_good(GoodAccount::Inventory, second, peer, self.second_stock);
            economy
                .ledger
                .set_good(GoodAccount::Used, second, peer, self.second_used);
        }
    }
}
