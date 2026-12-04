use super::*;
use crate::simulation::gpu::random::mix;

const EPOCH_DAYS: u32 = 30;

#[cube]
pub(super) fn weight(searches: &[u32], actors: u32, buyer: u32) -> u32 {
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
fn market_salt(input: &SearchInput, broker: u32) -> u32 {
    salt(
        broker,
        input.parameters.traded_good(),
        input.config.checkout_seed,
        input.parameters.day,
    )
}

#[cube]
pub(super) fn record(input: &SearchInput, broker: u32, buyer: u32, zone: u32, demand: u32) {
    let shard = buyer % comptime!(CUSTOMER_SHARDS as u32);
    let at = broker_row(&input.config, broker)
        + comptime!(BrokerRow::CUSTOMERS)
        + comptime!(CustomerZone::WORDS)
            * (zone as usize + shard as usize * comptime!(CUSTOMER_ZONES));
    let customers = &input.config.commercial().brokers;
    let low = customers[at].fetch_add(demand);
    if low > u32::MAX - demand {
        customers[at + comptime!(CustomerZone::DEMAND + 1)].fetch_add(1);
    }
    let salt = market_salt(input, broker);
    let candidate = Sample::new(buyer, demand, salt);
    let mut selecting = true;
    while selecting {
        let previous = customers[at + comptime!(CustomerZone::BUYER)].load();
        selecting = previous == NO_ACTOR;
        if previous < input.config.actors {
            selecting = candidate.precedes(&Sample::new(
                previous,
                weight(&input.searches, input.config.actors, previous),
                salt,
            ));
        }
        if selecting {
            customers[at + comptime!(CustomerZone::BUYER)].compare_exchange_weak(previous, buyer);
        }
    }
}

#[cube]
pub(super) fn merge(config: &EconomyConfig, searches: &[u32], broker: u32, good: u32, day: u32) {
    let zones = broker_row(config, broker) + comptime!(BrokerRow::CUSTOMERS);
    let salt = salt(broker, good, config.checkout_seed, day);
    for zone in 0..comptime!(CUSTOMER_ZONES) {
        merge_shards(
            config,
            searches,
            zones + zone * comptime!(CustomerZone::WORDS),
            salt,
        );
    }
}

#[cube]
pub(super) fn merge_zone(
    config: &EconomyConfig,
    searches: &[u32],
    broker: u32,
    good: u32,
    day: u32,
    zone: u32,
) {
    let at = broker_row(config, broker)
        + comptime!(BrokerRow::CUSTOMERS)
        + zone as usize * comptime!(CustomerZone::WORDS);
    merge_shards(
        config,
        searches,
        at,
        salt(broker, good, config.checkout_seed, day),
    );
}

#[cube]
fn merge_shards(config: &EconomyConfig, searches: &[u32], at: usize, salt: u32) {
    let customers = &config.commercial().brokers;
    let mut total = 0u64;
    let mut best = Sample::empty();
    for shard in 0..comptime!(CUSTOMER_SHARDS) {
        let from = at + shard * comptime!(CustomerZone::WORDS * CUSTOMER_ZONES);
        let buyer = customers[from + comptime!(CustomerZone::BUYER)].load();
        if buyer < config.actors {
            total += native(load_tick_pair(
                customers,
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
    customers[at].store(total as u32);
    customers[at + comptime!(CustomerZone::DEMAND + 1)].store((total >> 32) as u32);
    customers[at + comptime!(CustomerZone::BUYER)].store(best.buyer);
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

    struct SamplePairs;

    #[cube]
    impl Kernel for SamplePairs {
        type Input = SamplePairsInput;

        fn execute(mut input: SamplePairsInput) {
            let id = grid_position() as u32;
            let at = id as usize * 4;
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
                input.results[at] = left.log;
                input.results[at + 1] = select(left.precedes(&right), left.buyer, right.buyer);
                input.results[at + 2] = select(right.precedes(&left), right.buyer, left.buyer);
                input.results[at + 3] = u32::cast_from(left.precedes(&tie) && !tie.precedes(&left));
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
        SamplePairs::launch_elements(
            &device,
            4096,
            SamplePairsInputLaunch {
                results: output.buffer_arg(),
                seed,
                good,
                day,
            },
        );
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
            capabilities: crate::simulation::capabilities::Capabilities::new(&adapter, &client),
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
