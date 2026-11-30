use super::*;
use crate::simulation::{
    Device, DeviceEconomy,
    economy::market::sorting::{MarketSort, SortKeys},
    parallel::{self, ScanHierarchy},
};
use burn_wgpu::CubeTensor;

const SMALL_BATCH: u32 = 32;

pub(in crate::simulation) struct BrokerOrders {
    scratch: CubeTensor,
    prefixes: CubeTensor,
    control: CubeTensor,
    dispatches: CubeTensor,
}

impl BrokerOrders {
    pub(in crate::simulation) fn new(
        device: &Device,
        networks: CommercialNetworks,
        firms: usize,
    ) -> Self {
        let count = match networks {
            CommercialNetworks::Enabled => firms.max(1),
            CommercialNetworks::Disabled => 1,
        };
        Self {
            scratch: device.empty(orders::scratch_words(count)),
            prefixes: device.empty(ScanHierarchy::new(0, count, device.workgroup, 2).end),
            control: device.tensor(&[0; CONTROL_WORDS + 12]),
            dispatches: orders::SearchBuffers::dispatch_buffer(device),
        }
    }

    pub(in crate::simulation) fn buffers(&self) -> impl Iterator<Item = &CubeTensor> + Clone {
        [
            &self.scratch,
            &self.prefixes,
            &self.control,
            &self.dispatches,
        ]
        .into_iter()
    }

    pub(in crate::simulation) fn discovery_dispatch(
        &self,
        device: &Device,
        config: &Configuration,
    ) -> crate::simulation::system::Dispatch {
        prepare_discovery::launch(
            &device.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            config.launch(),
            self.dispatches.buffer_arg(),
            device.workgroup,
        );
        orders::dispatch(
            &self.dispatches,
            0,
            (config.actors - config.first_firm).div_ceil(device.workgroup) as usize,
        )
    }

    pub(in crate::simulation) fn allocate(
        &self,
        gpu: DeviceEconomy<'_>,
        parameters: &EconomyParameters,
    ) {
        let device = gpu.device;
        let firms = (gpu.config.actors - gpu.config.first_firm) as usize;
        if firms > 0 {
            let groups = device.count(firms);
            let dim = CubeDim::new_1d(device.workgroup);
            request_flags::launch(
                &device.client,
                device.count(firms.div_ceil(32)),
                dim,
                gpu.config.launch(),
                self.prefixes.buffer_arg(),
                parameters.launch(),
            );
            parallel::scan(device, &self.prefixes, 0, firms.div_ceil(32));
            encode_orders::launch(
                &device.client,
                device.count(firms.div_ceil(32)),
                dim,
                gpu.config.launch(),
                self.scratch.buffer_arg(),
                self.prefixes.buffer_arg(),
                self.control.buffer_arg(),
                parameters.launch(),
            );
            orders::prepare_dispatch(device, &self.control, &self.dispatches, firms);
            let source = MarketSort::encode_keys(
                device,
                &self.scratch,
                &self.control,
                &self.dispatches,
                &EconomyParameters {
                    clock: crate::simulation::economy::parameters::MarketClock::Scalars,
                    count: firms as u32,
                    sort_count: firms as u32,
                    sort_source: 0,
                    ..*parameters
                },
                SortKeys::Actors,
            );
            request_amounts::launch(
                &device.client,
                groups.clone(),
                dim,
                gpu.config.launch(),
                self.scratch.buffer_arg(),
                self.prefixes.buffer_arg(),
                self.control.buffer_arg(),
                source,
            );
            let hierarchy = ScanHierarchy::new(0, firms, device.workgroup, 2);
            for level in &hierarchy.levels {
                scan_amounts::launch(
                    &device.client,
                    device.count(level.count),
                    dim,
                    self.prefixes.buffer_arg(),
                    self.control.buffer_arg(),
                    level.offset as u32,
                    level.count as u32,
                );
            }
            for level in hierarchy.offset_levels().iter().rev() {
                add_amount_offsets::launch(
                    &device.client,
                    device.count(level.count),
                    dim,
                    self.prefixes.buffer_arg(),
                    self.control.buffer_arg(),
                    level.offset as u32,
                    level.count as u32,
                );
            }
            accept_orders::launch(
                &device.client,
                groups,
                dim,
                gpu.config.launch(),
                self.scratch.buffer_arg(),
                self.prefixes.buffer_arg(),
                self.control.buffer_arg(),
                source,
            );
        }
    }
}

#[cube(launch)]
fn prepare_discovery(config: EconomyConfig, dispatches: &mut [u32], workgroup: u32) {
    let count = config.price_table[base(&config) + comptime!(DISCOVERY_COUNT)].load();
    orders::store_dispatch(dispatches, 0, ceildiv(count, workgroup));
}

#[cube]
fn rotated_buyer(config: &EconomyConfig, parameters: &EconomyParameters, slot: u32) -> u32 {
    let firms = config.actors - config.first_firm;
    let start = max(parameters.settlement_rotation, config.first_firm) - config.first_firm;
    config.first_firm + (slot + start) % firms
}

#[cube(launch)]
fn request_flags(mut config: EconomyConfig, flags: &mut [u32], mut parameters: EconomyParameters) {
    parameters.refresh(&mut config);
    let word = ABSOLUTE_POS as u32;
    if word < ceildiv(config.actors - config.first_firm, 32) {
        let at = request_mask(&config) + word as usize;
        let mut mask = config.price_table[at].load();
        let mut large = mask;
        while mask != 0 {
            let bit = mask.trailing_zeros();
            mask &= mask - 1;
            let buyer = rotated_buyer(&config, &parameters, word * 32 + bit);
            let broker = read(&config, buyer, comptime!(Column::Matched));
            let requests = broker_value(&config, broker, comptime!(BrokerField::RequestCount));
            if requests <= comptime!(SMALL_BATCH) {
                let initial = broker_value(&config, broker, comptime!(BrokerField::RequestHead));
                let priority =
                    (buyer + parameters.count - parameters.settlement_rotation) % parameters.count;
                let mut prior = 0u64;
                let mut peer = initial;
                while peer < config.actors {
                    let other = (peer + parameters.count - parameters.settlement_rotation)
                        % parameters.count;
                    if other < priority {
                        prior +=
                            u64::cast_from(read(&config, peer, comptime!(Column::RequestQuantity)));
                    }
                    peer = read(&config, peer, comptime!(Column::RequestNext));
                }
                let available = u64::cast_from(broker_value(
                    &config,
                    broker,
                    comptime!(BrokerField::Capacity),
                ));
                let accepted = min(
                    u64::cast_from(read(&config, buyer, comptime!(Column::RequestQuantity))),
                    available - min(available, prior),
                );
                apply(&config, buyer, broker, accepted as u32);
                large &= !(1u32 << bit);
            }
        }
        config.price_table[at].store(large);
        flags[word as usize] = large.count_ones();
    }
}

#[cube(launch)]
fn encode_orders(
    mut config: EconomyConfig,
    scratch: &mut [u32],
    prefix: &[u32],
    control: &[Atomic<u32>],
    mut parameters: EconomyParameters,
) {
    parameters.refresh(&mut config);
    let word = ABSOLUTE_POS as u32;
    let firms = config.actors - config.first_firm;
    if word < ceildiv(firms, 32) {
        let mut mask = config.price_table[request_mask(&config) + word as usize].load();
        let end = prefix[word as usize];
        let mut pos = end - mask.count_ones();
        while mask != 0 {
            let bit = mask.trailing_zeros();
            mask &= mask - 1;
            let buyer = rotated_buyer(&config, &parameters, word * 32 + bit);
            scratch[pos as usize] =
                read(&config, buyer, comptime!(Column::Matched)) - config.first_firm;
            scratch[(firms + pos) as usize] = buyer;
            pos += 1;
        }
        if word + 1 == ceildiv(firms, 32) {
            control[CONSTRUCTED_EVENTS_WORD].store(end);
        }
    }
}

#[cube(launch)]
fn request_amounts(
    config: EconomyConfig,
    scratch: &[u32],
    sums: &mut [u32],
    control: &[Atomic<u32>],
    source: u32,
) {
    let slot = ABSOLUTE_POS as u32;
    let firms = config.actors - config.first_firm;
    if slot < firms && control[CONSTRUCTED_EVENTS_WORD].load() > 0 {
        let mut value = 0u32;
        if slot < control[CONSTRUCTED_EVENTS_WORD].load() {
            let buyer = scratch[(source + firms + slot) as usize];
            value = read(&config, buyer, comptime!(Column::RequestQuantity));
        }
        sums[2 * slot as usize] = value;
        sums[2 * slot as usize + 1] = 0;
    }
}

#[cube]
fn load_sum(sums: &[u32], index: u32) -> u64 {
    let index = 2 * index as usize;
    u64::cast_from(sums[index]) | (u64::cast_from(sums[index + 1]) << 32)
}

#[cube]
fn store_sum(sums: &mut [u32], index: u32, value: u64) {
    let index = 2 * index as usize;
    sums[index] = value as u32;
    sums[index + 1] = (value >> 32) as u32;
}

#[cube(launch)]
fn scan_amounts(sums: &mut [u32], control: &[Atomic<u32>], offset: u32, count: u32) {
    if control[CONSTRUCTED_EVENTS_WORD].load() > 0 {
        let slot = ABSOLUTE_POS as u32;
        let mut value = 0u64;
        if slot < count {
            value = load_sum(&*sums, offset / 2 + slot);
        }
        let prefix = parallel::prefix_sum::<u64>(value);
        if slot < count {
            store_sum(sums, offset / 2 + slot, prefix.inclusive);
        }
        if UNIT_POS == 0 && CUBE_POS < ceildiv(count, CUBE_DIM) as usize {
            store_sum(sums, offset / 2 + count + CUBE_POS as u32, prefix.total);
        }
    }
}

#[cube(launch)]
fn add_amount_offsets(sums: &mut [u32], control: &[Atomic<u32>], offset: u32, count: u32) {
    if control[CONSTRUCTED_EVENTS_WORD].load() > 0 {
        let slot = ABSOLUTE_POS as u32;
        let block = slot / CUBE_DIM;
        if slot < count && block > 0 {
            let start = offset / 2;
            let value =
                load_sum(&*sums, start + slot) + load_sum(&*sums, start + count + block - 1);
            store_sum(sums, start + slot, value);
        }
    }
}

#[cube(launch)]
fn accept_orders(
    config: EconomyConfig,
    scratch: &[u32],
    sums: &[u32],
    control: &[Atomic<u32>],
    source: u32,
) {
    let slot = ABSOLUTE_POS as u32;
    if slot < control[CONSTRUCTED_EVENTS_WORD].load() {
        let key = scratch[(source + slot) as usize];
        let buyer = scratch[(source + config.actors - config.first_firm + slot) as usize];
        let broker = config.first_firm + key;
        let mut first = slot;
        if slot > 0 && scratch[(source + slot - 1) as usize] == key {
            let mut lower = 0u32;
            while lower < first {
                let mid = lower + (first - lower) / 2;
                let preceding = scratch[(source + mid) as usize] < key;
                lower = select(preceding, mid + 1, lower);
                first = select(preceding, first, mid);
            }
        }
        let mut before = 0u64;
        if first < slot {
            before = load_sum(sums, slot - 1);
            if first > 0 {
                before -= load_sum(sums, first - 1);
            }
        }
        let capacity = broker_value(&config, broker, comptime!(BrokerField::Capacity));
        let accepted = min(
            u64::cast_from(read(&config, buyer, comptime!(Column::RequestQuantity))),
            u64::cast_from(capacity) - min(before, u64::cast_from(capacity)),
        ) as u32;
        apply(&config, buyer, broker, accepted);
    }
}

#[cfg(test)]
#[test]
fn seeded_segmented_allocation_handles_wide_prefixes_and_partial_fills_on_gpu() -> anyhow::Result<()>
{
    use crate::domain::{Experiment, Market, Phase, Scenario, wholesale};
    let scenario = Scenario::industrial(20_000, 42, Experiment::Baseline)?;
    let device = crate::simulation::tests::device(64)?;
    let first = scenario.population_rows();
    let firms = scenario.actors() - first;
    assert!(firms > 128);
    let simulation = Simulation::new(scenario, device.clone())?;
    let config = &simulation.config;
    let base = wholesale::TRIP_FARES
        + wholesale::fare_words(config.search_radius)
        + wholesale::quote_words(firms);
    let region = crate::simulation::gpu::tensor::word_slice(
        &config.price_table,
        base + HEADER,
        firms * FIRM_WORDS,
    );
    let mut rows = device.read(&region)?;
    let brokers = [0usize, 1];
    let wanted = 4_000_000_000u32;
    let capacities = [wanted + 45, wanted + 47];
    for broker in brokers {
        let count = config.broker_directory.actors.len();
        let offset = config.price_table.meta.num_elements() - (count - broker) * BROKER_WORDS;
        let mut fields = [0; BROKER_HEADER];
        fields[BrokerField::Capacity as usize] = capacities[broker];
        fields[BrokerField::RequestCount as usize] = ((firms - broker) / 2) as u32;
        device.write(
            &crate::simulation::gpu::tensor::word_slice(&config.price_table, offset, BROKER_HEADER),
            &fields,
        );
    }
    for buyer in 2..firms {
        let row = &mut rows[buyer * FIRM_WORDS..][..FIRM_WORDS];
        row[Column::Matched as usize] = config.broker_directory.actors[buyer % 2];
        row[Column::Ask as usize] = 80;
        row[Column::PriceTarget as usize] = wanted;
        row[Column::UnitScore as usize] = 82;
        row[Column::RequestQuantity as usize] = wanted;
    }
    device.write(&region, &rows);
    let mut parameters = simulation.parameters(
        Phase::ProvisionPurchase,
        Market::Input(Good::Tools),
        0,
        first + firms,
    )?;
    parameters.settlement_rotation = (first + 69) as u32;
    let mut mask = vec![0; firms.div_ceil(32)];
    for buyer in 2..firms {
        let priority = (buyer + firms - 69) % firms;
        mask[priority / 32] |= 1u32 << (priority % 32);
    }
    device.write(
        &crate::simulation::gpu::tensor::word_slice(
            &config.price_table,
            base + HEADER + (FIRM_WORDS + 1) * firms.next_multiple_of(256),
            mask.len(),
        ),
        &mask,
    );
    config
        .commercial_orders
        .allocate(simulation.gpu(), &parameters);
    let allocated = device.read(&region)?;
    let mut remaining = capacities;
    for buyer in (69..firms).chain(2..69) {
        let amount = wanted.min(remaining[buyer % 2]);
        assert_eq!(
            allocated[buyer * FIRM_WORDS + Column::QuantityLow as usize],
            amount,
            "buyer {buyer}"
        );
        remaining[buyer % 2] -= amount;
    }
    assert_eq!(remaining, [0; 2]);
    Ok(())
}
