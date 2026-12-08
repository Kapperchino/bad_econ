use super::*;
use bad_econ_compute::parallel::bits::SetBits;
use bad_econ_domain::{ActorRows, State, enterprise::EnterpriseModel};
use std::sync::Arc;

#[derive(CubeType)]
pub(crate) struct DirectoryIndex<'a> {
    config: &'a EconomyConfig,
    tables: MarketTables,
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> DirectoryIndex<'a> {
    pub(crate) fn of(input: &'a SearchInput) -> Self {
        DirectoryIndex::<'a> {
            config: &input.config,
            tables: input.tables.clone(),
            parameters: &input.parameters,
        }
    }

    pub(super) fn index(&mut self, members: &Members) {
        if members.group == 0 && self.config.brokers > 0 {
            let total = self.rank_brokers(members);
            sync_storage();
            self.offset_regions(total, members);
        }
    }

    fn rank_brokers(&mut self, members: &Members) -> u32 {
        let config = self.config;
        let tables = &mut self.tables;
        let table = BrokerTable::new(config);
        let words = ceildiv(config.brokers, u32::BITS);
        let ranks = table.ranks();
        let list = table.members();
        let mut total = 0u32;
        let mut block = 0u32;
        while block < words {
            let word = block + members.unit;
            let mut mask = 0u32;
            if word < words {
                mask = active_mask(config, tables, word);
            }
            let count = mask.count_ones();
            let scan = parallel::scan_prefix(count, comptime!(self.parameters.scan), members);
            let mut rank = total + scan.inclusive - count;
            if word < words {
                tables.commercial_mut().brokers[ranks + word as usize] = rank;
            }
            let mut bits = SetBits::new(mask);
            while bits.any() {
                let slot = word * 32 + bits.take_lowest();
                let broker = Broker::at(config, tables, slot).actor;
                tables.commercial_mut().brokers[list + rank as usize] = broker;
                let eligible = Broker::of(config, tables, broker)
                    .get(tables, comptime!(BrokerField::EligibleListings));
                tables.commercial_mut().brokers[table.masks() + rank as usize] = eligible;
                rank += 1;
            }
            total += scan.total;
            block += members.width;
            sync_cube();
        }
        total
    }

    fn offset_regions(&mut self, total: u32, members: &Members) {
        let config = self.config;
        let tables = &mut self.tables;
        let table = BrokerTable::new(config);
        let ranks = table.ranks();
        let mut region = members.unit;
        while region <= comptime!(REGIONS as u32) {
            let end = tables.commercial().brokers[table.region_starts() + region as usize];
            let mut offset = total;
            if end < config.brokers {
                let word = end / 32;
                let mask = active_mask(config, tables, word);
                offset = tables.commercial().brokers[ranks + word as usize]
                    + (mask & ((1u32 << (end % 32)) - 1)).count_ones();
            }
            tables.commercial_mut().brokers[table.region_offsets() + region as usize] = offset;
            region += members.width;
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct BrokerDirectory {
    pub actors: Arc<[u32]>,
    starts: Arc<[u32]>,
}

impl BrokerDirectory {
    #[allow(clippy::len_without_is_empty)]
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
        let side = regions::SIDE as u32;
        let p = rows.at(id as usize).position;
        ((p.y * side / map) * side + p.x * side / map) as usize
    }

    fn from_members(rows: &ActorRows, map: u32, mut actors: Vec<u32>) -> Self {
        let region = |id| Self::region(rows, map, id);
        actors.sort_unstable_by_key(|&id| (region(id), id));
        let counts = actors.iter().fold([0u32; REGIONS], |mut counts, &id| {
            counts[region(id)] += 1;
            counts
        });
        let starts = std::iter::once(0)
            .chain(counts.iter().scan(0, |total, &count| {
                *total += count;
                Some(*total)
            }))
            .collect();
        Self {
            actors: actors.into(),
            starts,
        }
    }

    pub(crate) fn buffer(
        &self,
        device: &bad_econ_compute::Device,
        first: usize,
        firms: usize,
    ) -> burn_wgpu::CubeTensor {
        let buffer = device.empty(broker_words(firms, self.len()));
        device.clear(&buffer);
        self.write_members(device, &buffer, first, firms);
        buffer
    }

    pub(crate) fn write_members(
        &self,
        device: &bad_econ_compute::Device,
        buffer: &burn_wgpu::CubeTensor,
        first: usize,
        firms: usize,
    ) {
        let table = BrokerTable::sized(firms, self.len());
        let directory = table.directory();
        let mut words = vec![u32::MAX; directory + self.len()];
        words[table.region_starts()..directory].copy_from_slice(&self.starts);
        words[directory..].copy_from_slice(&self.actors);
        for (slot, &actor) in self.actors.iter().enumerate() {
            words[actor as usize - first] = slot as u32;
        }
        device.write(buffer, &words);
    }
}
