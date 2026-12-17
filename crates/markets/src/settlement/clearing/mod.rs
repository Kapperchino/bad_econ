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
    crew_shifts: Ticks,
    wage: u32,
}

#[cube]
impl EmployerBalances {
    pub fn new(economy: &mut EconomyView<'_>, peer: u32) -> Self {
        EmployerBalances {
            cash: economy.ledger.value(Field::Cash, peer),
            escrow: economy.ledger.value(Field::Escrow, peer),
            slots: economy.ledger.value(Field::Slots, peer),
            crew_shifts: economy.ledger.value(Field::CrewShifts, peer),
            wage: economy.ledger.number(Field::Wage, peer),
        }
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
        let mut shifts = employment::shifts(config, quantity);
        let mut rate = self.wage;
        if comptime!(config.bargaining.wages == WageSetting::Bargained) {
            rate = quantity.extract(LOW_WORD);
        }
        let labor = ledger.number(Field::LaborMinutes, peer);
        if comptime!(config.household_members == HouseholdMembers::Multiple) {
            shifts = minimum(ticks(shifts, 0), self.slots).extract(LOW_WORD);
            shifts = batch::bounded_capacity(self.cash, times32(rate, labor), shifts);
            proposals.set(proposal_word(actor, ProposalLayout::QUANTITY_HIGH), shifts);
            valid = valid && shifts > 0;
        }
        let wage = times32(rate, labor * shifts);
        let escrow = plus(self.escrow, wage);
        let crew_shifts = plus(self.crew_shifts, ticks(shifts, 0));
        faults.insert(escrow.faults.union(crew_shifts.faults));
        valid = valid && !lt(self.cash, wage) && !lt(self.slots, ticks(shifts, 0));
        let status = KernelEventStatus::decide_after(&prior, valid, faults, control);
        if status.contains(comptime!(EventStatus::Accepted)) {
            self.cash = minus(self.cash, wage);
            self.escrow = escrow.value;
            self.slots = minus(self.slots, ticks(shifts, 0));
            self.crew_shifts = crew_shifts.value;
        }
        status
    }

    pub fn store(&self, economy: &mut EconomyView<'_>, peer: u32) {
        economy.ledger.set(Field::Cash, peer, self.cash);
        economy.ledger.set(Field::Escrow, peer, self.escrow);
        economy.ledger.set(Field::Slots, peer, self.slots);
        economy
            .ledger
            .set(Field::CrewShifts, peer, self.crew_shifts);
    }
}
