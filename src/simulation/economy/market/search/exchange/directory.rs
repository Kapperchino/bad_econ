use super::*;
use crate::domain::{ActorRows, State, enterprise::EnterpriseModel};
use std::sync::Arc;

#[derive(Clone, PartialEq, Eq)]
pub(in crate::simulation) struct BrokerDirectory {
    pub actors: Arc<[u32]>,
    starts: Arc<[u32]>,
}

impl BrokerDirectory {
    pub(in crate::simulation) fn new(
        state: &State,
        map: u32,
        networks: CommercialNetworks,
    ) -> Self {
        let members = match networks {
            CommercialNetworks::Disabled => Vec::new(),
            CommercialNetworks::Enabled => state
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

    pub(in crate::simulation) fn updated(
        &self,
        rows: &ActorRows,
        map: u32,
        additions: &[u32],
    ) -> Self {
        let occupied_regions_match = || {
            self.starts.windows(2).enumerate().all(|(region, bounds)| {
                self.actors[bounds[0] as usize..bounds[1] as usize]
                    .iter()
                    .all(|&id| Self::region(rows, map, id) == region)
            })
        };
        match additions.is_empty() && occupied_regions_match() {
            true => self.clone(),
            false => Self::from_members(
                rows,
                map,
                self.actors.iter().chain(additions).copied().collect(),
            ),
        }
    }

    fn region(rows: &ActorRows, map: u32, id: u32) -> usize {
        let side = crate::domain::wholesale::SIDE as u32;
        let p = rows.at(id as usize).position;
        ((p.y * side / map) * side + p.x * side / map) as usize
    }

    fn from_members(rows: &ActorRows, map: u32, mut actors: Vec<u32>) -> Self {
        let region = |id| Self::region(rows, map, id);
        actors.sort_unstable_by_key(|&id| (region(id), id));
        let mut starts = vec![0; REGIONS + 1];
        for &id in &actors {
            starts[region(id) + 1] += 1;
        }
        for cell in 0..REGIONS {
            starts[cell + 1] += starts[cell];
        }
        Self {
            actors: actors.into(),
            starts: starts.into(),
        }
    }

    pub(in crate::simulation) fn extra_words(&self) -> usize {
        self.actors.len() * (1 + BROKER_WORDS) + self.actors.len().div_ceil(32)
    }

    pub(in crate::simulation) fn initialize(
        &self,
        words: &mut [u32],
        first: usize,
        brokers: &mut [u32],
    ) {
        words[REGION_STARTS..HEADER].copy_from_slice(&self.starts);
        brokers[..self.actors.len()].copy_from_slice(&self.actors);
        for (slot, &actor) in self.actors.iter().enumerate() {
            words[HEADER + (actor as usize - first) * FIRM_WORDS + Column::BrokerSlot as usize] =
                slot as u32;
        }
    }
}
