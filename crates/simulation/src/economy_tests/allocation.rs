use bad_econ_economy::market::search::exchange::allocation::allocate_grouped;
use bad_econ_economy::market::search::exchange::allocation::*;
use bad_econ_economy::market::search::exchange::layout::*;
use bad_econ_economy::market::search::stage::SearchBuyers;
use bad_econ_economy::prelude::*;

#[cfg(test)]
#[test]
fn seeded_segmented_allocation_handles_wide_prefixes_and_partial_fills_on_gpu() -> anyhow::Result<()>
{
    use bad_econ_domain::{Experiment, Market, Phase, Scenario};
    let scenario = Scenario::industrial(20_000, 42, Experiment::Baseline)?;
    let device = bad_econ_compute::testing::device(64)?;
    let first = scenario.population_rows();
    let firms = scenario.actors() - first;
    assert!(firms > 128);
    let simulation = crate::Simulation::new(scenario, device.clone())?;
    let config = &simulation.world.economy.config;
    let table = PriceTable::of(config);
    let region = bad_econ_compute::gpu::tensor::word_slice(
        &config.price_table,
        table.first_row(),
        firms.next_multiple_of(FIRM_LANES) * FirmRow::WORDS,
    );
    let mut rows = device.read(&region)?;
    let brokers = [0usize, 1];
    let wanted = 4_000_000_000u32;
    let capacities = [wanted + 45, wanted + 47];
    for buyer in 2..firms {
        let at = |column: Column| firm_word(buyer, column as usize);
        rows[at(Column::Matched)] = config.broker_directory.actors[buyer % 2];
        rows[at(Column::Ask)] = 80;
        rows[at(Column::PriceTarget)] = wanted;
        rows[at(Column::UnitScore)] = 82;
        rows[at(Column::RequestQuantity)] = wanted;
    }
    device.write(&region, &rows);
    let mut parameters = simulation.markets_ref().context().first_round_parameters(
        Phase::ProvisionPurchase,
        Market::Input(Good::Tools),
        first + firms,
    )?;
    for (active_end, group) in [
        (firms, SearchBuyers::Prepared),
        (82, SearchBuyers::Prepared),
        (firms, SearchBuyers::BrokerRetries),
        (82, SearchBuyers::BrokerRetries),
        (63, SearchBuyers::Prepared),
        (66, SearchBuyers::Prepared),
        (63, SearchBuyers::BrokerRetries),
        (66, SearchBuyers::BrokerRetries),
    ] {
        let rotation = 69.min(active_end - 3);
        parameters.settlement_rotation = (first + rotation) as u32;
        device.write(&region, &rows);
        for broker in brokers {
            let offset = BrokerTable::of(config).row(broker as u32);
            let mut fields = [0; BrokerField::COUNT];
            fields[BrokerField::Capacity as usize] = capacities[broker];
            fields[BrokerField::LaborMinutes as usize] = 1;
            fields[BrokerField::Output as usize] = 1;
            fields[BrokerField::RequestCount as usize] = ((active_end - 1 - broker) / 2) as u32;
            device.write(
                &bad_econ_compute::gpu::tensor::word_slice(
                    &config.broker_table,
                    offset,
                    BrokerField::COUNT,
                ),
                &fields,
            );
        }
        let queue: Vec<_> = (2..active_end).rev().map(|i| (i + first) as u32).collect();
        device.write(
            &bad_econ_compute::gpu::tensor::word_slice(
                &config.price_table,
                table.queue(),
                queue.len(),
            ),
            &queue,
        );
        device.write(
            &bad_econ_compute::gpu::tensor::word_slice(
                &config.price_table,
                table.counter(RequestQueue::of(group).count),
                3,
            ),
            &[queue.len() as u32, 0, 0],
        );
        allocate_grouped(&simulation.world.hosted()?, &parameters, group);
        let allocated = device.read(&region)?;
        let mut remaining = capacities.map(|units| units - 15);
        for buyer in (rotation..active_end).chain(2..rotation) {
            let amount = wanted.min(remaining[buyer % 2].saturating_sub(1));
            assert_eq!(
                allocated[firm_word(buyer, Column::QuantityLow as usize)],
                amount,
                "buyer {buyer}"
            );
            remaining[buyer % 2] -= amount + u32::from(amount > 0);
        }
        assert_eq!(remaining, [0; 2]);
    }
    Ok(())
}
