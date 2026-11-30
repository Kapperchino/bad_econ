use super::*;
use crate::simulation::{gpu::tensor::copy, runtime::profiling::MarketProfile};
use anyhow::{Context, anyhow};
use cubecl::profile::TimingMethod;

impl OrderSearch<'_> {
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
            let prices = &simulation.config.price_table;
            let saved = device.empty(prices.meta.num_elements());
            copy(device, prices, &saved);
            let control = device.read(&simulation.control)?;
            let mut expected = None;
            let mut expected_control = None;
            for trial in 0..5 {
                let stages = match trial % 2 {
                    0 => [indexed, scanned],
                    _ => [scanned, indexed],
                };
                for stage in stages {
                    copy(device, &saved, prices);
                    device.write(&simulation.control, &control);
                    device.sync()?;
                    let window = device.client.profile_start()?;
                    self.dispatch(simulation, stage);
                    let duration = device.client.profile_end(window)?;
                    let method = duration.timing_method();
                    let elapsed = pollster::block_on(duration.resolve())
                        .context("missing frozen search GPU timestamps")?;
                    let result = device.read(prices)?;
                    let flags = device.read(&simulation.control)?;
                    match expected.get_or_insert_with(|| result.clone()) == &result
                        && expected_control.get_or_insert_with(|| flags.clone()) == &flags
                    {
                        true => (),
                        false => Err(anyhow!(
                            "frozen search results diverged for {:?} round {} at {stage:?}",
                            self.round.market,
                            self.round.index
                        ))?,
                    }
                    match method {
                        TimingMethod::Device => (),
                        TimingMethod::System => {
                            Err(anyhow!("frozen search requires device timestamps"))?
                        }
                    }
                    if trial > 0 {
                        eprintln!(
                            "FROZEN day={} market={:?} round={} trial={trial} stage={stage:?} ns={}",
                            simulation.day + 1,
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
