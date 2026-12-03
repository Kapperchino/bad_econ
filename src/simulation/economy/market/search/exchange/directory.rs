use super::*;
use crate::domain::{ActorRows, State, enterprise::EnterpriseModel};
use std::sync::Arc;

#[cube]
pub(in crate::simulation) fn broker_map_words(firms: usize) -> usize {
    (firms + 255) / 256 * 256
}

#[cube]
pub(super) fn region_offsets(config: &EconomyConfig) -> usize {
    active_brokers(config) + 2 * ceildiv(config.brokers, 32) as usize
}

#[cube]
pub(super) fn members(config: &EconomyConfig) -> usize {
    region_offsets(config) + comptime!(REGIONS + 1)
}

#[cube]
pub(super) fn masks(config: &EconomyConfig) -> usize {
    members(config) + config.brokers as usize
}

#[cube]
pub(super) fn index(input: &SearchInput) {
    let config = &input.config;
    if grid_cube() == 0 && config.brokers > 0 {
        let brokers = &config.commercial().brokers;
        let active = active_brokers(config);
        let words = ceildiv(config.brokers, 32);
        let ranks = active + words as usize;
        let list = members(config);
        let mut total = 0u32;
        let mut block = 0u32;
        while block < words {
            let word = block + UNIT_POS;
            let mut mask = 0u32;
            if word < words {
                mask = brokers[active + word as usize].load();
            }
            let count = mask.count_ones();
            let scan = parallel::scan_prefix(count, comptime!(input.parameters.scan));
            let mut rank = total + scan.inclusive - count;
            if word < words {
                brokers[ranks + word as usize].store(rank);
            }
            while mask != 0 {
                let slot = word * 32 + mask.trailing_zeros();
                let broker = broker_at(config, slot);
                brokers[list + rank as usize].store(broker);
                brokers[masks(config) + rank as usize].store(broker_value(
                    config,
                    broker,
                    comptime!(BrokerField::EligibleListings),
                ));
                mask &= mask - 1;
                rank += 1;
            }
            total += scan.total;
            block += CUBE_DIM;
            sync_cube();
        }
        sync_storage();
        let mut region = UNIT_POS;
        while region <= comptime!(REGIONS as u32) {
            let end = brokers
                [broker_map_words((config.actors - config.first_firm) as usize) + region as usize]
                .load();
            let mut offset = total;
            if end < config.brokers {
                let word = (end / 32) as usize;
                let mask = brokers[active + word].load();
                offset =
                    brokers[ranks + word].load() + (mask & ((1u32 << (end % 32)) - 1)).count_ones();
            }
            brokers[region_offsets(config) + region as usize].store(offset);
            region += CUBE_DIM;
        }
    }
}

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

    pub(in crate::simulation) fn buffer(
        &self,
        device: &crate::simulation::Device,
        first: usize,
        firms: usize,
    ) -> burn_wgpu::CubeTensor {
        let length = broker_map_words(firms)
            + REGIONS
            + 1
            + self.actors.len() * (1 + BROKER_WORDS)
            + 2 * self.actors.len().div_ceil(32)
            + REGIONS
            + 1
            + 2 * self.actors.len();
        let buffer = device.empty(length);
        device.clear(&buffer);
        self.write_members(device, &buffer, first, firms);
        buffer
    }

    pub(in crate::simulation) fn write_members(
        &self,
        device: &crate::simulation::Device,
        buffer: &burn_wgpu::CubeTensor,
        first: usize,
        firms: usize,
    ) {
        let regions = broker_map_words(firms);
        let directory = regions + REGIONS + 1;
        let mut words = vec![u32::MAX; directory + self.actors.len()];
        words[regions..directory].copy_from_slice(&self.starts);
        words[directory..].copy_from_slice(&self.actors);
        for (slot, &actor) in self.actors.iter().enumerate() {
            words[actor as usize - first] = slot as u32;
        }
        device.write(buffer, &words);
    }
}
