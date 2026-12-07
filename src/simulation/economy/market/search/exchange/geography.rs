use super::*;
use crate::ledger::TickLayout;
use crate::simulation::gpu::random::mix;
use crate::simulation::storage::rows::word_layout;
use crate::simulation::system::{Kernel, Partitioning};

const EPOCH_DAYS: u32 = 30;

#[cube]
pub(super) fn weight(searches: &Words, actors: u32, buyer: u32) -> u32 {
    let wanted = BuyerDemand::load(searches, actors, buyer).wanted;
    select(
        wanted.extract(HIGH_WORD) > 0,
        u32::MAX,
        wanted.extract(LOW_WORD),
    )
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct Sample {
    pub(super) buyer: u32,
    pub(super) weight: u32,
    pub(super) log: u32,
}

#[cube]
fn salt(broker: u32, good: u32, seed: u32, day: u32) -> u32 {
    mix(broker ^ mix(good ^ mix(seed ^ (day / comptime!(EPOCH_DAYS)))))
}

#[cube]
impl Sample {
    pub(super) fn empty() -> Self {
        Sample {
            buyer: NO_ACTOR,
            weight: 0,
            log: 1,
        }
    }

    pub(super) fn new(buyer: u32, weight: u32, salt: u32) -> Self {
        let draw = max(mix(salt ^ buyer), 1);
        let exponent = draw.leading_zeros();
        let mut mantissa = (draw << exponent) >> 16;
        let mut fraction = 0u32;
        #[unroll]
        for _ in 0..12u32 {
            let squared = (mantissa * mantissa) >> 15;
            let bit = u32::cast_from(squared >= 65536);
            mantissa = squared >> bit;
            fraction = (fraction << 1) | bit;
        }
        Sample {
            buyer,
            weight,
            log: ((exponent + 1) << 12) - fraction,
        }
    }

    pub(super) fn precedes(&self, other: &Sample) -> bool {
        let left = times32(self.log, other.weight);
        let right = times32(other.log, self.weight);
        lt(left, right) || (equal(left, right) && self.buyer < other.buyer)
    }
}

#[cube]
fn customer_zone(actors: &ActorTable, config: &EconomyConfig, actor: u32) -> u32 {
    let cell = observation::histogram_region(actors, config, actor);
    let side = comptime!(crate::domain::wholesale::SIDE as u32);
    (cell % side) / (side / 2) + 2 * ((cell / side) / (side / 2))
}

pub(super) const LOCATE_LANES: u32 = 256;
pub(super) const LOCATE_GROUPS: u32 = 64;
const LOCATE_ENTRIES: u32 = 1024;
const ABSENT_KEY: u32 = u32::MAX;

word_layout!(struct CustomerTally {
    total: TickLayout => TOTAL,
    buyer: u32 => BUYER,
    weight: u32 => WEIGHT,
    log: u32 => LOG,
});

pub(super) fn tally_words(keys: usize, groups: usize) -> usize {
    groups.max(1) * keys.max(1) * CustomerTally::WORDS
}

pub(super) fn tally_groups(words: usize, keys: usize) -> usize {
    (words / (keys.max(1) * CustomerTally::WORDS)).clamp(1, LOCATE_GROUPS as usize)
}

#[cube]
fn locate_chunk(count: u32, groups: u32) -> u32 {
    ceildiv(ceildiv(count, groups), comptime!(LOCATE_LANES)) * comptime!(LOCATE_LANES)
}

#[derive(CubeType, Clone, Copy)]
struct CustomerTallies {
    keys: u32,
}

#[cube]
impl CustomerTallies {
    fn offset(&self, table: u32, key: u32) -> u32 {
        (table * self.keys + key) * comptime!(CustomerTally::WORDS as u32)
    }

    fn clear(&self, words: &mut Words, table: u32, key: u32) {
        let at = self.offset(table, key);
        words.set(
            at + comptime!((CustomerTally::TOTAL + TickLayout::LOW) as u32),
            0u32,
        );
        words.set(
            at + comptime!((CustomerTally::TOTAL + TickLayout::HIGH) as u32),
            0u32,
        );
        words.set(at + comptime!(CustomerTally::BUYER as u32), NO_ACTOR);
        words.set(at + comptime!(CustomerTally::WEIGHT as u32), 0u32);
        words.set(at + comptime!(CustomerTally::LOG as u32), 1u32);
    }

    fn total(&self, words: &Words, table: u32, key: u32) -> u64 {
        let at = self.offset(table, key);
        u64::cast_from(words.get(at + comptime!((CustomerTally::TOTAL + TickLayout::LOW) as u32)))
            | (u64::cast_from(
                words.get(at + comptime!((CustomerTally::TOTAL + TickLayout::HIGH) as u32)),
            ) << 32)
    }

    fn best(&self, words: &Words, table: u32, key: u32) -> Sample {
        let at = self.offset(table, key);
        Sample {
            buyer: words.get(at + comptime!(CustomerTally::BUYER as u32)),
            weight: words.get(at + comptime!(CustomerTally::WEIGHT as u32)),
            log: words.get(at + comptime!(CustomerTally::LOG as u32)),
        }
    }

    fn record(&self, words: &mut Words, table: u32, key: u32, candidate: &Sample) {
        let at = self.offset(table, key);
        let total = self.total(words, table, key) + u64::cast_from(candidate.weight);
        words.set(
            at + comptime!((CustomerTally::TOTAL + TickLayout::LOW) as u32),
            total as u32,
        );
        words.set(
            at + comptime!((CustomerTally::TOTAL + TickLayout::HIGH) as u32),
            (total >> 32) as u32,
        );
        if candidate.precedes(&self.best(words, table, key)) {
            words.set(at + comptime!(CustomerTally::BUYER as u32), candidate.buyer);
            words.set(
                at + comptime!(CustomerTally::WEIGHT as u32),
                candidate.weight,
            );
            words.set(at + comptime!(CustomerTally::LOG as u32), candidate.log);
        }
    }
}

#[derive(CubeType, Clone, Copy)]
struct Customer {
    buyer: u32,
    zone: u32,
    weight: u32,
    brokers: u32,
}

#[cube]
impl Customer {
    fn locate(
        actors: &ActorTable,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        searches: &Words,
        parameters: &EconomyParameters,
        slot: u32,
        end: u32,
    ) -> Customer {
        let good = parameters.traded_good();
        let code = relationships::code(good, comptime!(Connection::Broker));
        let mut customer = Customer {
            buyer: NO_ACTOR,
            zone: 0u32,
            weight: 0u32,
            brokers: 0u32,
        };
        if slot < end {
            let actor = queued_buyer(searches, config.actors, slot, JobQueue::Searches);
            if actor >= config.first_firm && actor < config.actors {
                refresh_topology(config, tables, actor);
                let mut mask = topology(config, tables, actor, code);
                customer.buyer = actor;
                customer.zone = customer_zone(actors, config, actor);
                customer.weight = weight(searches, config.actors, actor);
                while customer.weight > 0 && mask != 0 {
                    let index = mask.trailing_zeros();
                    mask &= mask - 1;
                    let member =
                        Relationship::at(config, tables, actor, parameters.day, index, good);
                    if member.code == code
                        && member.peer >= config.first_firm
                        && broker_slot(config, tables, member.peer) < config.brokers
                        && topology(config, tables, member.peer, code) != 0
                        && broker_value(
                            config,
                            tables,
                            member.peer,
                            comptime!(BrokerField::QuotedUnits),
                        ) > 0
                    {
                        customer.brokers |= 1u32 << index;
                    }
                }
            }
        }
        customer
    }

    fn next_key(
        &mut self,
        config: &EconomyConfig,
        tables: &MarketTables,
        parameters: &EconomyParameters,
        keys: u32,
    ) -> u32 {
        let mut key = ABSENT_KEY.runtime();
        if self.brokers != 0 {
            let index = self.brokers.trailing_zeros();
            self.brokers &= self.brokers - 1;
            let member = Relationship::at(
                config,
                tables,
                self.buyer,
                parameters.day,
                index,
                parameters.traded_good(),
            );
            let slot = broker_slot(config, tables, member.peer) * comptime!(CUSTOMER_ZONES as u32)
                + self.zone;
            key = select(slot < keys, slot, ABSENT_KEY.runtime());
        }
        key
    }
}

#[cube]
fn owns(key: u32, members: &Members) -> bool {
    key != ABSENT_KEY && key % members.width == members.unit
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct LocateInput {
    pub actors: Box<[u32]>,
    pub config: EconomySettings,
    pub tables: MarketTables,
    pub searches: Box<[u32]>,
    pub control: Box<[u32]>,
    pub tallies: Box<[u32]>,
    pub keys: u32,
    pub groups: u32,
    pub parameters: EconomyParameters,
}

pub(super) struct LocateCustomers;

#[cube]
impl Kernel for LocateCustomers {
    type Input = LocateInput;

    fn execute(mut input: LocateInput, space: &Partitioning) {
        let mut config = EconomyConfig::of(input.config);
        let mut parameters = input.parameters;
        parameters.refresh(&mut config);
        let actors = ActorTable::buffer(&input.actors);
        let searches = Words::buffer(&input.searches);
        let mut tallies = Words::buffer(&input.tallies);
        let table = CustomerTallies { keys: input.keys };
        let good = parameters.traded_good();
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let count = input.control[SEARCHES_WORD];
                let chunk = locate_chunk(count, input.groups);
                let start = min(members.group * chunk, count);
                let end = min(start + chunk, count);
                let mut key = select(start < end, members.unit, input.keys);
                while key < input.keys {
                    table.clear(&mut tallies, members.group, key);
                    key += members.width;
                }
                let mut offered = Shared::<[u32]>::new_slice(comptime!(LOCATE_ENTRIES as usize));
                let mut owners = Shared::<[u32]>::new_slice(comptime!(LOCATE_ENTRIES as usize));
                let mut buyers = Shared::<[u32]>::new_slice(comptime!(LOCATE_LANES as usize));
                let mut weights = Shared::<[u32]>::new_slice(comptime!(LOCATE_LANES as usize));
                let mut block = start;
                while block < end {
                    let customer = Customer::locate(
                        &actors,
                        &config,
                        &mut input.tables,
                        &searches,
                        &parameters,
                        block + members.unit,
                        end,
                    );
                    let entries = customer.brokers.count_ones();
                    let placed = parallel::prefix_sum::<u32>(entries, &members);
                    buyers[members.unit as usize] = customer.buyer;
                    weights[members.unit as usize] = customer.weight;
                    let mut begin = 0u32;
                    while begin < placed.total {
                        let stop = min(begin + comptime!(LOCATE_ENTRIES), placed.total);
                        let mut walker = Customer {
                            buyer: customer.buyer,
                            zone: customer.zone,
                            weight: customer.weight,
                            brokers: customer.brokers,
                        };
                        let mut position = placed.inclusive - entries;
                        while walker.brokers != 0 {
                            let key =
                                walker.next_key(&config, &input.tables, &parameters, input.keys);
                            if position >= begin && position < stop {
                                offered[(position - begin) as usize] = key;
                                owners[(position - begin) as usize] = members.unit;
                            }
                            position += 1;
                        }
                        sync_cube();
                        for entry in 0..stop - begin {
                            let owned = offered[entry as usize];
                            if owns(owned, &members) {
                                let lane = owners[entry as usize] as usize;
                                let broker = broker_at(
                                    &config,
                                    &input.tables,
                                    owned / comptime!(CUSTOMER_ZONES as u32),
                                );
                                let candidate = Sample::new(
                                    buyers[lane],
                                    weights[lane],
                                    salt(broker, good, config.checkout_seed, parameters.day),
                                );
                                table.record(&mut tallies, members.group, owned, &candidate);
                            }
                        }
                        sync_cube();
                        begin = stop;
                    }
                    block += members.width;
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct FoldCustomersInput {
    pub config: EconomySettings,
    pub tables: MarketTables,
    pub control: Box<[u32]>,
    pub tallies: Box<[u32]>,
    pub keys: u32,
    pub groups: u32,
    pub parameters: EconomyParameters,
}

pub(super) struct FoldCustomers;

#[cube]
impl Kernel for FoldCustomers {
    type Input = FoldCustomersInput;

    fn execute(mut input: FoldCustomersInput, space: &Partitioning) {
        let tables = &mut input.tables;
        let mut config = EconomyConfig::of(input.config);
        let mut parameters = input.parameters;
        parameters.refresh(&mut config);
        let tallies = Words::buffer(&input.tallies);
        let table = CustomerTallies { keys: input.keys };
        for group in space {
            for unit in &group {
                let key = Members::of(space, &unit).item;
                if key < input.keys {
                    let count = input.control[SEARCHES_WORD];
                    let active = ceildiv(count, locate_chunk(count, input.groups));
                    let mut total = 0u64;
                    let mut best = Sample::empty();
                    for tally in 0..active {
                        total += table.total(&tallies, tally, key);
                        let candidate = table.best(&tallies, tally, key);
                        if candidate.precedes(&best) {
                            best.buyer = candidate.buyer;
                            best.log = candidate.log;
                            best.weight = candidate.weight;
                        }
                    }
                    if best.buyer != NO_ACTOR {
                        let broker =
                            broker_at(&config, tables, key / comptime!(CUSTOMER_ZONES as u32));
                        let at = CustomerZones::of(broker_row(&config, tables, broker))
                            .zone((key % comptime!(CUSTOMER_ZONES as u32)) as usize);
                        let customers = &mut tables.commercial_mut().brokers;
                        customers[at] = total as u32;
                        customers[at + comptime!(CustomerZone::DEMAND + 1)] = (total >> 32) as u32;
                        customers[at + comptime!(CustomerZone::BUYER)] = best.buyer;
                    }
                }
            }
        }
    }
}

#[cube]
pub(super) fn merge(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    searches: &Words,
    broker: u32,
    good: u32,
    day: u32,
) {
    let zones = CustomerZones::of(broker_row(config, tables, broker));
    let salt = salt(broker, good, config.checkout_seed, day);
    for zone in 0..comptime!(CUSTOMER_ZONES) {
        merge_shards(config, tables, searches, zones.zone(zone), salt);
    }
}

#[cube]
pub(super) fn merge_zone(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    searches: &Words,
    broker: u32,
    good: u32,
    day: u32,
    zone: u32,
) {
    let at = CustomerZones::of(broker_row(config, tables, broker)).zone(zone as usize);
    merge_shards(
        config,
        tables,
        searches,
        at,
        salt(broker, good, config.checkout_seed, day),
    );
}

#[cube]
fn merge_shards(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    searches: &Words,
    at: usize,
    salt: u32,
) {
    let customers = &mut tables.commercial_mut().brokers;
    let mut total = 0u64;
    let mut best = Sample::empty();
    for shard in 0..comptime!(CUSTOMER_SHARDS) {
        let from = at + shard * comptime!(CustomerZone::WORDS * CUSTOMER_ZONES);
        let buyer = customers[from + comptime!(CustomerZone::BUYER)];
        if buyer < config.actors {
            total += native(load_tick_pair(
                &*customers,
                from,
                comptime!(CustomerZone::DEMAND),
            ));
            let candidate = Sample::new(buyer, weight(searches, config.actors, buyer), salt);
            if candidate.precedes(&best) {
                best.buyer = candidate.buyer;
                best.log = candidate.log;
                best.weight = candidate.weight;
            }
        }
    }
    customers[at] = total as u32;
    customers[at + comptime!(CustomerZone::DEMAND + 1)] = (total >> 32) as u32;
    customers[at + comptime!(CustomerZone::BUYER)] = best.buyer;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(CubeType, CubeLaunch)]
    struct SamplePairsInput {
        results: Box<[u32]>,
        seed: u32,
        good: u32,
        day: u32,
    }

    #[derive(CubeType)]
    struct SamplePairsTiles {
        results: Words,
        seed: u32,
        good: u32,
        day: u32,
    }

    #[cube]
    impl SamplePairsTiles {
        fn of(input: SamplePairsInput) -> SamplePairsTiles {
            SamplePairsTiles {
                results: Words::buffer(&input.results),
                seed: input.seed,
                good: input.good,
                day: input.day,
            }
        }
    }

    struct SamplePairs;

    #[cube]
    impl Kernel for SamplePairs {
        type Input = SamplePairsInput;

        fn execute(input: SamplePairsInput, space: &Partitioning) {
            let mut input = SamplePairsTiles::of(input);
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let id = members.item;
                    let at = id * 4;
                    if at < input.results.len() {
                        let salt = salt(id % 17, input.good, input.seed, input.day);
                        let weight = select(id % 3 == 0, u32::MAX, id + 1);
                        let left = Sample::new(id, weight, salt);
                        let right = Sample::new(id + 4096, select(id % 5 == 0, 1, weight), salt);
                        let tie = Sample {
                            buyer: right.buyer,
                            log: left.log,
                            weight: left.weight,
                        };
                        input.results.set(at, left.log);
                        input.results.set(
                            at + 1,
                            select(left.precedes(&right), left.buyer, right.buyer),
                        );
                        input.results.set(
                            at + 2,
                            select(right.precedes(&left), right.buyer, left.buyer),
                        );
                        input.results.set(
                            at + 3,
                            u32::cast_from(left.precedes(&tie) && !tie.precedes(&left)),
                        );
                    }
                }
            }
        }
    }

    fn samples(
        device: &crate::simulation::Device,
        seed: u32,
        good: u32,
        day: u32,
    ) -> anyhow::Result<Vec<u32>> {
        let output = device.empty(4096 * 4);
        SamplePairs::launch_tiled(device, Tiling::whole(ITEMS, 4096, device.workgroup), |_| {
            SamplePairsInputLaunch {
                results: output.buffer_arg(),
                seed,
                good,
                day,
            }
        });
        device.read(&output)
    }

    #[test]
    fn integer_sampling_respects_market_epochs_and_ties_on_gpu() -> anyhow::Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let reference = samples(&device, 42, 3, 0)?;
        assert_eq!(reference, samples(&device, 42, 3, 29)?);
        for (seed, good, day) in [(42, 3, 30), (42, 4, 0), (43, 3, 0)] {
            let changed = samples(&device, seed, good, day)?;
            assert!(
                reference
                    .chunks_exact(4)
                    .zip(changed.chunks_exact(4))
                    .any(|(a, b)| a[1] != b[1])
            );
        }
        for row in reference.chunks_exact(4) {
            assert!((1..=32 * 4096).contains(&row[0]));
            assert_eq!(row[1], row[2]);
            assert_eq!(row[3], 1);
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sampling_matches_native_metal_and_wgsl_on_gpu() -> anyhow::Result<()> {
        use cubecl::wgpu::WgpuDeviceKind;
        let native = crate::simulation::tests::device(64)?;
        let adapter = cubecl::Device::metal_msl(WgpuDeviceKind::DefaultDevice)?;
        let client = adapter.client();
        assert_eq!(client.name(), "wgpu<wgsl-metal>");
        let wgsl = crate::simulation::Device {
            name: client.name().into(),
            capabilities: crate::simulation::capabilities::Capabilities::new(
                crate::simulation::capabilities::Backend::Wgpu,
                &client,
            ),
            cube: adapter,
            client,
            ..native.clone()
        };
        for (seed, good, day) in [(0, 1, 0), (42, 3, 29), (42, 3, 30), (u32::MAX, 12, 1000)] {
            let expected = samples(&native, seed, good, day)?;
            assert!(
                expected
                    .chunks_exact(4)
                    .all(|row| row[0] > 0 && row[3] == 1)
            );
            assert_eq!(expected, samples(&wgsl, seed, good, day)?);
        }
        eprintln!(
            "Verified 16384 weighted pairs on {} and {}",
            native.name, wgsl.name
        );
        Ok(())
    }
}
