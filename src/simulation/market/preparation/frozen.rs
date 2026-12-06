use super::*;
use crate::simulation::gpu::tensor::copy;
use anyhow::{Context, anyhow};
use cubecl::profile::TimingMethod;

#[derive(Clone, Copy, Debug)]
enum Allocator {
    Radix,
    Grouped,
}

impl OrderSearch<'_> {
    pub(super) fn compare_allocators(&self, simulation: &Simulation) -> Result<()> {
        let device = &simulation.device;
        let config = &simulation.economy.config;
        config
            .commercial_orders
            .request_mask(simulation.gpu(), &self.round.parameters);
        let prices = device.empty(config.price_table.meta.num_elements());
        let brokers = device.empty(config.broker_table.meta.num_elements());
        copy(device, &config.price_table, &prices);
        copy(device, &config.broker_table, &brokers);
        let mut expected = None;
        for trial in 0..5 {
            let order = match trial % 2 {
                0 => [Allocator::Radix, Allocator::Grouped],
                _ => [Allocator::Grouped, Allocator::Radix],
            };
            for stage in order {
                copy(device, &prices, &config.price_table);
                copy(device, &brokers, &config.broker_table);
                device.sync()?;
                let window = device.client.profile_start()?;
                match stage {
                    Allocator::Radix => config
                        .commercial_orders
                        .allocate(simulation.gpu(), &self.round.parameters),
                    Allocator::Grouped => config.commercial_orders.allocate_grouped(
                        simulation.gpu(),
                        &self.round.parameters,
                        SearchBuyers::Prepared,
                    ),
                }
                let duration = device.client.profile_end(window)?;
                match duration.timing_method() {
                    TimingMethod::Device => (),
                    TimingMethod::System => {
                        Err(anyhow!("allocation comparison requires GPU timestamps"))?
                    }
                }
                let elapsed = pollster::block_on(duration.resolve())
                    .context("missing allocation GPU timestamps")?;
                let result = search::exchange::allocation_results(simulation)?;
                if expected.get_or_insert_with(|| result.clone()) != &result {
                    Err(anyhow!(
                        "allocator grants diverged for {:?} round {}",
                        self.round.market,
                        self.round.index
                    ))?;
                }
                if trial > 0 {
                    eprintln!(
                        "ALLOCATION day={} market={:?} round={} trial={trial} stage={stage:?} ns={}",
                        simulation.clock.day + 1,
                        self.round.market,
                        self.round.index,
                        elapsed.duration().as_nanos()
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn search_brokers(
        &self,
        simulation: &Simulation,
        indexed: SearchStage,
    ) -> Result<()> {
        if matches!(self.round.profile, MarketProfile::Frozen) {
            let scanned = match indexed {
                SearchStage::RequestBroker => SearchStage::ScanBrokerRelationships,
                SearchStage::DiscoverBrokers => SearchStage::ScanRegionalBrokers,
                _ => unreachable!(),
            };
            let device = &simulation.device;
            let prices = &simulation.economy.config.price_table;
            let saved = device.empty(prices.meta.num_elements());
            copy(device, prices, &saved);
            let control = device.read(&simulation.economy.control)?;
            let mut expected = None;
            let mut expected_control = None;
            for trial in 0..5 {
                let stages = match trial % 2 {
                    0 => [indexed, scanned],
                    _ => [scanned, indexed],
                };
                for stage in stages {
                    copy(device, &saved, prices);
                    device.write(&simulation.economy.control, &control);
                    device.sync()?;
                    let window = device.client.profile_start()?;
                    self.dispatch(simulation, stage);
                    let duration = device.client.profile_end(window)?;
                    let method = duration.timing_method();
                    let elapsed = pollster::block_on(duration.resolve())
                        .context("missing frozen search GPU timestamps")?;
                    let result = device.read(prices)?;
                    let flags = device.read(&simulation.economy.control)?;
                    (expected.get_or_insert_with(|| result.clone()) == &result
                        && expected_control.get_or_insert_with(|| flags.clone()) == &flags)
                        .then_some(())
                        .with_context(|| {
                            format!(
                                "frozen search results diverged for {:?} round {} at {stage:?}",
                                self.round.market, self.round.index
                            )
                        })?;
                    match method {
                        TimingMethod::Device => (),
                        TimingMethod::System => {
                            Err(anyhow!("frozen search requires device timestamps"))?
                        }
                    }
                    if trial > 0 {
                        eprintln!(
                            "FROZEN day={} market={:?} round={} trial={trial} stage={stage:?} ns={}",
                            simulation.clock.day + 1,
                            self.round.market,
                            self.round.index,
                            elapsed.duration().as_nanos()
                        );
                    }
                }
            }
        } else {
            self.launch(simulation, indexed);
        }
        Ok(())
    }
}
