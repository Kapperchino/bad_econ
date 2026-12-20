use super::directory::BrokerDirectory;
use crate::tables::{Dealer, DealerMirror};
use bad_econ_compute::Device;
use bad_econ_core::world::TableStore;
use bad_econ_domain::{ActorRows, enterprise::CommercialNetworks};

pub fn dealers(
    device: &Device,
    actors: &ActorRows,
    networks: CommercialNetworks,
    brokers: &BrokerDirectory,
) -> TableStore {
    let firms = match networks {
        CommercialNetworks::Enabled | CommercialNetworks::Information => brokers.actors.to_vec(),
        CommercialNetworks::Disabled | CommercialNetworks::Relationships => {
            actors.firm_indices().map(|firm| firm as u32).collect()
        }
    };
    TableStore::filled::<Dealer, DealerMirror, _>(device, firms, |dealers, row, firm| {
        dealers.set_firm(row, firm);
    })
}
