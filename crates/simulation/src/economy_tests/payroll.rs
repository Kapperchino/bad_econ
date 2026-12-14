use bad_econ_compute::{system, system::Config};
use bad_econ_economy::prelude::*;
use bad_econ_economy::settlement::batch::payroll::*;
use bad_econ_economy::settlement::batch::*;
use bad_econ_world::{
    host::{Books, Control},
    tables::actor,
};

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_economy::scratch::ScratchRegion;

    use bad_econ_compute::system::Tiling;
    use bad_econ_domain::{Experiment, Market, Scenario};

    #[system(threads)]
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
    fn pay_in_turn(
        mut books: Books,
        mut control: Control,
        input: Config<SettlementInput>,
        members: Members,
    ) {
        let mut input = input.value;
        input.parameters.refresh(&mut books.config);
        if members.item == 0 {
            let mut economy = EconomyView::of(&books);
            let count = input.parameters.count;
            let orders = control.words[CONSTRUCTED_EVENTS_WORD];
            let mut event = LocalWords::new(EVENT_WORDS);
            for order in 0..orders {
                let actor = input
                    .scratch
                    .get(SortedOrders::of(&input.parameters).buyer(order));
                construct(
                    &mut economy,
                    &mut input.proposals,
                    &mut event,
                    &mut control.words,
                    &input.parameters,
                    actor,
                );
                settle(
                    &mut economy.ledger.words,
                    &event,
                    &mut control.words,
                    0,
                    1,
                    comptime!(Posting::ApplyActor),
                )
                .store(
                    &mut input.scratch,
                    scratch_slot(ScratchRegion::Statuses, count, actor),
                );
            }
            input
                .scratch
                .set(scratch_slot(ScratchRegion::Evidence, count, 0), orders);
        }
    }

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
        let device = bad_econ_compute::testing::device(workgroup)?;
        let mut actual = Simulation::new(scenario.clone(), device.clone())?;
        let mut expected = Simulation::new(scenario.clone(), device.clone())?;
        for payroll in [PayrollTax::Untaxed, PayrollTax::Withheld] {
            for simulation in [&mut actual, &mut expected] {
                simulation.world.economy.config.payroll = payroll;
                simulation.world.economy.config.tax_base_rate = 100;
                simulation.world.economy.config.employee_charge = 50;
            }
            for (case_index, case) in cases.iter().enumerate() {
                let mut state = initial.clone();
                state.set(Field::Escrow, peer, case.escrow);
                let mut proposals = vec![0; count * ProposalLayout::WORDS];
                let mut scratch = vec![
                    0;
                    actual
                        .subsystems
                        .economy
                        .market
                        .work
                        .scratch
                        .meta
                        .num_elements()
                ];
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
                    scratch[ScratchRegion::Peers.start(count) + actor] = peer as u32;
                    scratch[ScratchRegion::Buyers.start(count) + actor] = actor as u32;
                }
                scratch[ScratchRegion::RangeLengths.start(count)] = case.amounts.len() as u32;
                let mut control = vec![0; actual.world.economy.control.meta.num_elements()];
                control[CONSTRUCTED_EVENTS_WORD] = case.amounts.len() as u32;
                control[RANGE_SLOTS_WORD] = 1;
                for simulation in [&actual, &expected] {
                    simulation.world.write_state(&state.values);
                    device.write(
                        &simulation.subsystems.economy.market.work.proposals,
                        &proposals,
                    );
                    device.write(&simulation.subsystems.economy.market.work.scratch, &scratch);
                    device.write(&simulation.world.economy.control, &control);
                }
                let parameters = actual.markets_ref().context().first_round_parameters(
                    Phase::WorkPayment,
                    Market::Payroll,
                    count,
                )?;
                expected.world.hosted()?.dispatch::<_, SettlementInput>(
                    pay_in_turn,
                    Tiling::whole(ITEMS, 1, workgroup),
                    |_| {
                        SettlementInputLaunch::for_market(
                            &expected.subsystems.economy.market,
                            &parameters,
                        )
                    },
                );
                actual.world.hosted()?.dispatch::<_, SettlementInput>(
                    settle_payroll_orders,
                    Tiling::whole(ITEMS, workgroup as usize, workgroup),
                    |_| {
                        SettlementInputLaunch::for_market(
                            &actual.subsystems.economy.market,
                            &parameters,
                        )
                    },
                );
                for (name, actual, expected) in [
                    (
                        "state",
                        &actual.world.economy.state,
                        &expected.world.economy.state,
                    ),
                    (
                        "statuses",
                        &actual.subsystems.economy.market.work.scratch,
                        &expected.subsystems.economy.market.work.scratch,
                    ),
                    (
                        "faults",
                        &actual.world.economy.control,
                        &expected.world.economy.control,
                    ),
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
