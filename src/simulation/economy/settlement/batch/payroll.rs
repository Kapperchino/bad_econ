use super::*;
use crate::simulation::scheduler::settle;
use crate::simulation::system::{Kernel, Partitioning, active_walk};

pub(in crate::simulation) struct PayrollSettlement;

#[cube]
impl Kernel for PayrollSettlement {
    type Input = SettlementInput;

    fn execute(input: SettlementInput, space: &Partitioning) {
        let mut input = SettlementTiles::of(input);
        let tables = &mut input.tables;
        input.parameters.refresh(&mut input.config);
        let active = orders::job_count(&input.control, RANGE_SLOTS_WORD);
        for group in active_walk(space, active) {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                let jobs = orders::job_count(&input.control, RANGE_SLOTS_WORD);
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
                                tables,
                                &mut economy,
                                &mut input.proposals,
                                &mut event,
                                &mut input.control,
                                &input.parameters,
                                actor,
                            );
                            status.replace(settle::<LocalWords>(
                                &mut economy.ledger.words,
                                &event,
                                &mut input.control,
                                0,
                                actor + input.parameters.offset,
                                input.config.state_stride,
                                comptime!(Posting::CheckActor),
                            ));
                            let base = proposal_word(actor + input.parameters.offset, 0usize);
                            quantity = u64::cast_from(
                                input
                                    .proposals
                                    .get(base + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                            ) | (u64::cast_from(
                                input
                                    .proposals
                                    .get(base + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                            ) << 32);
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
                            status.replace(settle::<LocalWords>(
                                &mut economy.ledger.words,
                                &event,
                                &mut input.control,
                                0,
                                actor + input.parameters.offset,
                                input.config.state_stride,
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Experiment, Market, Scenario};
    use crate::simulation::system::Tiling;
    use crate::simulation::{Simulation, encode};
    use anyhow::Result;

    struct PayrollCase {
        escrow: u64,
        amounts: Vec<u64>,
        cash: u64,
        gross: u64,
    }

    #[test]
    fn cooperative_payroll_preserves_ordered_funding_wide_balances_and_faults_on_gpu() -> Result<()>
    {
        let scenario = Scenario::baseline(257, 42, Experiment::Baseline)?;
        let initial = scenario.initial()?;
        let count = initial.actors.len();
        let peer = 257;
        let cases = [
            PayrollCase {
                escrow: 1_000_000,
                amounts: (0..257).map(|index| (index % 13 + 1) * 17).collect(),
                cash: 0,
                gross: 0,
            },
            PayrollCase {
                escrow: 23,
                amounts: vec![29, 11, 17, 5, 9, 3, 4, 0, 1],
                cash: 0,
                gross: 0,
            },
            PayrollCase {
                escrow: u64::MAX,
                amounts: vec![u64::MAX - 31, 32, 17, 14, 1],
                cash: 0,
                gross: 0,
            },
            PayrollCase {
                escrow: u64::from(u32::MAX) * 65,
                amounts: vec![u64::from(u32::MAX); 65],
                cash: 100,
                gross: 0,
            },
            PayrollCase {
                escrow: 17,
                amounts: vec![29, 11, 7, 5, 3, 1],
                cash: u64::MAX - 5,
                gross: u64::MAX - 7,
            },
        ];
        let workgroup = 64;
        let device = crate::simulation::tests::device(workgroup)?;
        let mut actual = Simulation::new(scenario.clone(), device.clone())?;
        let mut expected = Simulation::new(scenario.clone(), device.clone())?;
        for payroll in [Feature::Disabled, Feature::Enabled] {
            for simulation in [&mut actual, &mut expected] {
                simulation.economy.config.payroll = payroll;
                simulation.economy.config.tax_base_rate = 100;
                simulation.economy.config.employee_charge = 50;
            }
            for (case_index, case) in cases.iter().enumerate() {
                let mut state = initial.clone();
                state.set(Field::Escrow, peer, case.escrow);
                let mut proposals = vec![0; count * ProposalLayout::WORDS];
                let mut scratch = vec![0; actual.market.work.scratch.meta.num_elements()];
                for (actor, &amount) in case.amounts.iter().enumerate() {
                    state.set(Field::Due, actor, amount);
                    state.set(Field::Employer, actor, peer as u64 + 1);
                    state.set(Field::Cash, actor, case.cash);
                    state.set(Field::GrossIncome, actor, case.gross);
                    state.set(Field::PayrollReserve, actor, 0);
                    let base = actor * ProposalLayout::WORDS;
                    proposals[base + ProposalLayout::ACTOR] = peer as u32;
                    proposals[base + ProposalLayout::QUANTITY_LOW] = amount as u32;
                    proposals[base + ProposalLayout::QUANTITY_HIGH] = (amount >> 32) as u32;
                    scratch[actor] = peer as u32;
                    scratch[count + actor] = actor as u32;
                }
                scratch[6 * count] = case.amounts.len() as u32;
                let mut control = vec![0; actual.economy.control.meta.num_elements()];
                control[CONSTRUCTED_EVENTS_WORD] = case.amounts.len() as u32;
                control[RANGE_SLOTS_WORD] = 1;
                for simulation in [&actual, &expected] {
                    device.write(
                        &simulation.economy.state,
                        bytemuck::cast_slice(&encode(&state.values)),
                    );
                    device.write(&simulation.market.work.proposals, &proposals);
                    device.write(&simulation.market.work.scratch, &scratch);
                    device.write(&simulation.economy.control, &control);
                }
                let parameters =
                    actual.parameters(Phase::WorkPayment, Market::Payroll, 0, count)?;
                EconomySystem::launch_tiled(&device, Tiling::whole(ITEMS, 1, workgroup), |_| {
                    EconomyInputLaunch {
                        state: expected.economy.state.buffer_arg(),
                        actors: expected.economy.actors.buffer_arg(),
                        config: expected.economy.config.launch(),
                        tables: expected.economy.config.tables(),
                        spatial: expected.economy.spatial.buffer_arg(),
                        proposals: expected.market.work.proposals.buffer_arg(),
                        bundles: expected.market.work.scratch.buffer_arg(),
                        control: expected.economy.control.buffer_arg(),
                        parameters: parameters.launch(),
                        stage: EconomyStage::GroupExecute,
                    }
                });
                PayrollSettlement::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, workgroup as usize, workgroup),
                    |_| SettlementInputLaunch::for_market(&actual, &parameters),
                );
                for (name, actual, expected) in [
                    ("state", &actual.economy.state, &expected.economy.state),
                    (
                        "statuses",
                        &actual.market.work.scratch,
                        &expected.market.work.scratch,
                    ),
                    ("faults", &actual.economy.control, &expected.economy.control),
                ] {
                    let actual = device.read(actual)?;
                    let expected = device.read(expected)?;
                    for (word, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                        assert_eq!(
                            actual, expected,
                            "{name} word {word}: workgroup {workgroup}, case {case_index}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
