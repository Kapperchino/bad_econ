use super::*;
use bad_econ_compute::system::{Partitioning, active_walk};

#[system(raw)]
#[access(writes(
    Actor::cash,
    Actor::charge_treasury,
    Actor::due,
    Actor::employer,
    Actor::escrow,
    Actor::gross_income,
    Actor::payroll_reserve,
    Actor::tax_treasury
))]
pub fn settle_payroll_orders(
    mut books: Books,
    mut control: Control,
    input: Config<SettlementInput>,
    space: &Partitioning,
) {
    let mut input = input.value;
    input.parameters.refresh(&mut books.config);
    let active = orders::job_count(&control.words, RANGE_SLOTS_WORD);
    for group in active_walk(space, active) {
        for unit in &group {
            let members = Members::of(space, &unit);
            let mut economy = EconomyView::of(&books);
            let jobs = orders::job_count(&control.words, RANGE_SLOTS_WORD);
            let job = members.group;
            if job < jobs {
                let count = input.parameters.count;
                let source = input.parameters.sort_source;
                let range = JobRange::load(&input.scratch, count, source, job);
                let start = range.start;
                let length = range.length;
                let peer = range.peer;
                let balance = economy.ledger.value(Field::Escrow, peer);
                let mut escrow = Shared::<[u64]>::new_slice(1usize);
                if members.unit == 0 {
                    escrow[0usize] = native(balance);
                }
                sync_cube();
                let mut cursor = start;
                while cursor < start + length {
                    let index = cursor + members.unit;
                    let mut actor = 0u32;
                    let mut quantity = 0u64;
                    let mut event = LocalWords::new(EVENT_WORDS);
                    let mut status = KernelEventStatus::new(comptime!(EventStatus::Inactive));
                    if index < start + length {
                        actor = input
                            .scratch
                            .get(SortedOrders::new(source, count).buyer(index));
                        construct(
                            &mut economy,
                            &mut input.proposals,
                            &mut event,
                            &mut control.words,
                            &input.parameters,
                            actor,
                        );
                        status.replace(settle(
                            &mut economy.ledger.words,
                            &event,
                            &mut control.words,
                            actor,
                            books.config.state_stride,
                            comptime!(Posting::CheckActor),
                        ));
                        quantity = native(proposal_quantity(&input.proposals, actor));
                    }
                    let eligible = status.contains(comptime!(EventStatus::Accepted));
                    let total = parallel::sum_wide(select(eligible, quantity, 0u64), &members);
                    let funded = total.overflow == 0 && total.value <= escrow[0usize];
                    sync_cube();
                    if funded {
                        if members.unit == 0 {
                            escrow[0usize] -= total.value;
                        }
                    } else {
                        for lane in 0..members.width {
                            if members.unit == lane && eligible {
                                let affordable = quantity <= escrow[0usize];
                                escrow[0usize] -= select(affordable, quantity, 0u64);
                                if !affordable {
                                    status.set(comptime!(EventStatus::Rejected));
                                }
                            }
                            sync_cube();
                        }
                    }
                    if status.contains(comptime!(EventStatus::Accepted)) {
                        status.replace(settle(
                            &mut economy.ledger.words,
                            &event,
                            &mut control.words,
                            actor,
                            books.config.state_stride,
                            comptime!(Posting::ApplyActor),
                        ));
                    }
                    if index < start + length {
                        status.store(
                            &mut input.scratch,
                            scratch_slot(ScratchRegion::Statuses, count, actor),
                        );
                    }
                    sync_storage();
                    cursor += members.width;
                }
                if members.unit == 0 {
                    economy.ledger.set(
                        Field::Escrow,
                        peer,
                        ticks(
                            u32::cast_from(escrow[0usize]),
                            u32::cast_from(escrow[0usize] >> 32),
                        ),
                    );
                    range.complete(&mut input.scratch, count, job);
                }
                sync_cube();
            }
        }
        sync_cube();
    }
}
