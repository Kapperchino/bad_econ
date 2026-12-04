use super::staple_feedback::{FeedbackRecord, StapleJournal, StapleOrder, unfilled_offset};
use crate::domain::enterprise::FoodAccess;
use crate::simulation::economy::{search::SearchColumn, settlement::SortedOrders, *};
use crate::simulation::storage::{codes::code_word, rows::Columns};

#[allow(
    clippy::collapsible_if,
    reason = "Guard the storage read before indexing a partial workgroup"
)]
#[cube]
pub(in crate::simulation::economy) fn record_feedback(
    economy: &mut EconomyView<'_>,
    requests: &[u32],
    proposals: &mut [u32],
    outcomes: &mut [u32],
    feedback: &[Atomic<u32>],
    parameters: &EconomyParameters,
    id: u32,
) {
    let count = match comptime!(parameters.discovery) {
        Discovery::Indexed => feedback[orders::FEEDBACK_EVENTS_WORD].load(),
        #[cfg(test)]
        _ => parameters.count,
    };
    if id < count && feedback[orders::FEEDBACK_LATCHED_FAULTS_WORD].load() == 0 {
        let source = feedback[orders::FEEDBACK_SOURCE_WORD].load();
        let index = match comptime!(parameters.discovery) {
            Discovery::Indexed => {
                if source == code_word::<orders::FeedbackSource>(orders::FeedbackSource::Searches) {
                    requests[id as usize]
                } else {
                    outcomes[SortedOrders::of(parameters).buyer(id)]
                }
            }
            #[cfg(test)]
            _ => id,
        };
        let actor = parameters.offset + index;
        let firm = proposals[actor as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR];
        let status = KernelEventStatus::load(outcomes, parameters.status_start + index);
        let tracked = comptime!(
            parameters.discovery == Discovery::Indexed
                && economy.ledger.config.separate_stores == Feature::Enabled
                && matches!(
                    parameters.market,
                    MarketFlag::Household | MarketFlag::Input(InputMarket::Flour)
                )
        );
        let observed = tracked
            && firm != NO_ACTOR
            && economy.actors.kind(actor).is_household()
            && pricing::merchant(&economy.ledger, firm);
        if observed && feedback[crate::simulation::storage::flags::FAULT_WORD].load() == 0 {
            observe_staple(
                &*economy,
                requests,
                &*proposals,
                feedback,
                parameters,
                actor,
                firm,
                &status,
            );
        }
        let ledger = &mut economy.ledger;
        let mut unfilled = zero();
        let terminal =
            source != code_word::<orders::FeedbackSource>(orders::FeedbackSource::ObserveStaples);
        if terminal
            && firm != NO_ACTOR
            && status.contains(comptime!(EventStatus::Accepted))
            && market::search::exchange::commercial_input(ledger.config, parameters, actor)
        {
            unfilled = market::search::exchange::unfilled_units(ledger.config, actor, firm);
        }
        if terminal && firm != NO_ACTOR && status.contains(comptime!(EventStatus::Rejected)) {
            let at = actor as usize * ProposalLayout::WORDS;
            unfilled = ticks(
                proposals[at + ProposalLayout::QUANTITY_LOW],
                proposals[at + ProposalLayout::QUANTITY_HIGH],
            );

            if comptime!(parameters.market == MarketFlag::Household)
                && ledger.code::<FoodAccess>(actor).is(FoodAccess::Satisfied)
            {
                ledger.set_code(actor, Code::<FoodAccess>::of(FoodAccess::MatchingFailure));
            }
        }
        if !equal(unfilled, zero()) {
            add_count(feedback, unfilled_offset(firm), unfilled);
            if observed {
                let journal = StapleJournal::new(ledger.config.actors);
                add_count(feedback, journal.terminal_offset(firm), unfilled);
            }
        }
    }
}

#[cube]
fn observe_staple(
    economy: &EconomyView<'_>,
    requests: &[u32],
    proposals: &[u32],
    feedback: &[Atomic<u32>],
    parameters: &EconomyParameters,
    actor: u32,
    seller: u32,
    status: &KernelEventStatus,
) {
    if status.contains(comptime!(EventStatus::Accepted))
        || status.contains(comptime!(EventStatus::Rejected))
    {
        let actors = economy.ledger.config.actors;
        let terms = household_production::TradeFields::new(
            &economy.actors,
            economy.ledger.config,
            seller,
            parameters.traded_good(),
        );
        let price = economy.ledger.number_at(terms.price, seller);
        let demand = Columns::<SearchColumn>::new(requests, actors);
        let wanted = ticks(
            demand.get(SearchColumn::WantedLow, actor),
            demand.get(SearchColumn::WantedHigh, actor),
        );
        let budget = ticks(
            demand.get(SearchColumn::PowerLow, actor),
            demand.get(SearchColumn::PowerHigh, actor),
        );
        let at = actor as usize * ProposalLayout::WORDS;
        let filled = select(
            status.contains(comptime!(EventStatus::Accepted)),
            ticks(
                proposals[at + ProposalLayout::QUANTITY_LOW],
                proposals[at + ProposalLayout::QUANTITY_HIGH],
            ),
            zero(),
        );
        let cash = economy.ledger.value(Field::Cash, actor);
        let authorized = plus(cash, times(filled, price).record(feedback)).record(feedback);
        let funded = minimum(wanted, divide(minimum(budget, authorized), max(price, 1)));
        if price > 0 && !equal(funded, zero()) {
            StapleJournal::new(actors).observe(
                feedback,
                &StapleOrder {
                    actor,
                    seller,
                    funded,
                    filled,
                },
            );
        }
    }
}

#[cube]
pub(super) fn add_count(feedback: &[Atomic<u32>], base: u32, amount: Ticks) {
    let count = FeedbackRecord::at(base);
    let quantity = amount.extract(LOW_WORD);
    let old = feedback[count.word(LOW_WORD)].fetch_add(quantity);
    let carry = u32::cast_from(quantity > u32::MAX - old);
    let high = amount.extract(HIGH_WORD);
    let prior = feedback[count.word(HIGH_WORD)].fetch_add(high + carry);
    if high > u32::MAX - carry || high + carry > u32::MAX - prior {
        KernelFaults::new(comptime!(FaultFlags::DEMAND_OVERFLOW)).record(feedback);
    }
}

#[cube]
pub(in crate::simulation::economy) fn apply_feedback(
    ledger: &mut Ledger<'_>,
    feedback: &[Atomic<u32>],
    id: u32,
) {
    let config = ledger.config;
    if id < config.actors {
        let unfilled = FeedbackRecord::at(unfilled_offset(id)).count(feedback);
        ledger.set(Field::Unfilled, id, unfilled);
    }
}
