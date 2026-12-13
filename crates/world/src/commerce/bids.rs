use super::directory::BrokerDirectory;
use crate::configuration;
use bad_econ_compute::Device;
use bad_econ_domain::{ActorRows, enterprise::CommercialNetworks};
use burn_wgpu::CubeTensor;

pub const MAILBOX_START: usize =
    configuration::HARVEST_CALENDAR_START + bad_econ_domain::calendar::DAYS_PER_YEAR as usize;

pub struct ProducerBids {
    pub firms: CubeTensor,
    pub collection: CubeTensor,
    pub count: usize,
}

impl ProducerBids {
    pub fn new(
        device: &Device,
        actors: &ActorRows,
        networks: CommercialNetworks,
        brokers: &BrokerDirectory,
        ring: u32,
    ) -> Self {
        let firms = match networks {
            CommercialNetworks::Enabled | CommercialNetworks::Information => brokers.actors.clone(),
            CommercialNetworks::Disabled | CommercialNetworks::Relationships => {
                actors.firm_indices().map(|firm| firm as u32).collect()
            }
        };
        let count = firms.len();
        Self {
            firms: device.record_tensor(&firms),
            collection: device.tensor(&vec![0; 2 * count.max(1) * ring as usize]),
            count,
        }
    }
}
