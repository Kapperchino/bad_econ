use crate::regions;
use bad_econ_compute::Device;
use bad_econ_domain::{
    ActorRows, Field, State,
    enterprise::{CommercialNetworks, EnterpriseModel},
};
use burn_wgpu::CubeTensor;
use std::sync::Arc;

#[derive(Clone, PartialEq, Eq)]
pub struct BrokerDirectory {
    pub actors: Arc<[u32]>,
}

impl BrokerDirectory {
    pub fn len(&self) -> usize {
        self.actors.len()
    }

    pub(crate) fn new(state: &State, map: u32, networks: CommercialNetworks) -> Self {
        let members = match networks {
            CommercialNetworks::Relationships | CommercialNetworks::Disabled => Vec::new(),
            CommercialNetworks::Information | CommercialNetworks::Enabled => state
                .actors
                .firm_indices()
                .filter(|&actor| {
                    state.get(Field::EnterpriseModel, actor) == EnterpriseModel::Distributor as u64
                })
                .map(|actor| actor as u32)
                .collect(),
        };
        Self::from_members(&state.actors, map, members)
    }

    pub(crate) fn updated(&self, rows: &ActorRows, map: u32, additions: &[u32]) -> Self {
        Self::from_members(
            rows,
            map,
            self.actors.iter().chain(additions).copied().collect(),
        )
    }

    fn from_members(rows: &ActorRows, map: u32, mut actors: Vec<u32>) -> Self {
        let side = regions::SIDE as u32;
        actors.sort_unstable_by_key(|&id| {
            let site = rows.at(id as usize).position;
            (site.y * side / map * side + site.x * side / map, id)
        });
        Self {
            actors: actors.into(),
        }
    }

    pub(crate) fn buffer(&self, device: &Device) -> CubeTensor {
        device.record_tensor(&self.actors)
    }
}
