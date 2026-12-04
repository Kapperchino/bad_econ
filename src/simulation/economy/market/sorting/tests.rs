use super::*;
use crate::{
    domain::Phase,
    simulation::{
        economy::parameters::Discovery,
        gpu::control::ControlWords,
        storage::flags::{CONSTRUCTED_EVENTS_WORD, FAULT_WORD, MarketFlag},
    },
};
use anyhow::Result;

struct SortBuffers {
    scratch: CubeTensor,
    control: CubeTensor,
    dispatches: CubeTensor,
}

impl SortBuffers {
    fn new(device: &Device, capacity: usize) -> Self {
        Self {
            scratch: device.empty(orders::scratch_words(capacity)),
            control: device.empty(orders::SEARCH_CONTROL_WORDS),
            dispatches: device
                .client
                .memory_dedicated_allocation(144, |_| device.empty(36)),
        }
    }

    fn reset(&self, device: &Device, case: &SortCase) -> Vec<u32> {
        let mut words = vec![u32::MAX; self.scratch.meta.shape()[0]];
        for index in 0..case.active {
            let hash = (index as u32)
                .wrapping_mul(747_796_405)
                .wrapping_add(2_891_336_453);
            words[index] = ((hash >> 13) ^ hash) % case.capacity as u32;
            words[case.capacity + index] = index as u32;
        }
        let mut control = orders::search_control([
            (CONSTRUCTED_EVENTS_WORD, case.active as u32),
            (
                FAULT_WORD,
                match case.fault {
                    Fault::Clear | Fault::Pending => 0,
                    Fault::Latched => 1,
                },
            ),
        ]);
        device.write(&self.scratch, &words);
        device.write(&self.control, &control);
        orders::prepare_dispatch(device, &self.control, &self.dispatches, case.capacity);
        if let Fault::Pending = case.fault {
            control[FAULT_WORD] = 1;
            device.write(&self.control, &control);
        }
        words
    }

    fn reset_keys(&self, device: &Device, case: &SortCase, keys: SortKeys) -> Vec<u32> {
        let mut words = self.reset(device, case);
        let span = keys.span(case.capacity as u32).max(1);
        for key in &mut words[..case.active] {
            *key = keys.base() + *key % span;
        }
        if let Some(last) = words[..case.active].last_mut() {
            *last = keys.base() + span - 1;
        }
        device.write(&self.scratch, &words);
        words
    }
}

#[derive(Clone, Copy)]
enum Fault {
    Clear,
    Latched,
    Pending,
}

struct SortCase {
    capacity: usize,
    active: usize,
    scan: parallel::ScanMode,
    fault: Fault,
}

#[test]
fn byte_radix_matches_nibble_stability_parity_faults_and_restored_dispatches_on_gpu() -> Result<()>
{
    let device = crate::simulation::tests::device(64)?;
    let capacity = 1_010_003;
    let nibble = SortBuffers::new(&device, capacity);
    let byte = SortBuffers::new(&device, capacity);
    for keys in [
        SortKeys::Actors,
        SortKeys::Firms {
            households: 1_000_000,
        },
        SortKeys::Firms {
            households: capacity as u32 - 16_385,
        },
        SortKeys::Firms {
            households: capacity as u32 - 20_480,
        },
        SortKeys::Firms {
            households: capacity as u32 - 20_481,
        },
        SortKeys::Firms {
            households: capacity as u32 - 257,
        },
    ] {
        for scan in [parallel::ScanMode::new(&device), parallel::ScanMode::Shared] {
            for fault in [Fault::Clear, Fault::Latched, Fault::Pending] {
                for active in [0, 1, 257, capacity - 1] {
                    let case = SortCase {
                        capacity,
                        active,
                        scan,
                        fault,
                    };
                    let input = nibble.reset_keys(&device, &case, keys);
                    byte.reset_keys(&device, &case, keys);
                    let dispatches = device.read(&byte.dispatches)?;
                    let parameters = case.parameters();
                    let nibble_source = sort_radix(
                        &device,
                        &nibble.scratch,
                        &nibble.control,
                        &nibble.dispatches,
                        &parameters,
                        keys,
                        Radix::Nibble,
                    ) as usize;
                    let byte_source = sort_radix(
                        &device,
                        &byte.scratch,
                        &byte.control,
                        &byte.dispatches,
                        &parameters,
                        keys,
                        Radix::Byte,
                    ) as usize;
                    assert_eq!(device.read(&byte.dispatches)?, dispatches);
                    assert_eq!(device.read(&byte.control)?, device.read(&nibble.control)?);
                    let nibble_words = device.read(&nibble.scratch)?;
                    let byte_words = device.read(&byte.scratch)?;
                    match fault {
                        Fault::Clear => {
                            let mut order = (0..active).collect::<Vec<_>>();
                            order.sort_by_key(|&index| input[index]);
                            let expected_keys =
                                order.iter().map(|&index| input[index]).collect::<Vec<_>>();
                            let expected_items =
                                order.iter().map(|&index| index as u32).collect::<Vec<_>>();
                            for (words, source) in
                                [(&nibble_words, nibble_source), (&byte_words, byte_source)]
                            {
                                assert_eq!(words[source..source + active], expected_keys);
                                assert_eq!(
                                    words[source + capacity..source + capacity + active],
                                    expected_items
                                );
                                assert_eq!(words[words.len() - 16..], [u32::MAX; 16]);
                            }
                            if keys.span(capacity as u32) == 257 {
                                assert_ne!(nibble_source, byte_source);
                            }
                        }
                        Fault::Latched | Fault::Pending => {
                            assert_eq!(nibble_words, input);
                            assert_eq!(byte_words, input);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn actor_and_firm_sorts_alternate_keyspaces_on_gpu() -> Result<()> {
    let device = crate::simulation::tests::device(64)?;
    let households = 4099;
    let capacity = households + 257;
    let buffers = SortBuffers::new(&device, capacity);
    for keys in [
        SortKeys::Actors,
        SortKeys::Firms {
            households: households as u32,
        },
        SortKeys::Actors,
        SortKeys::Firms {
            households: households as u32,
        },
    ] {
        let case = SortCase {
            capacity,
            active: 257,
            scan: parallel::ScanMode::new(&device),
            fault: Fault::Clear,
        };
        let mut input = buffers.reset(&device, &case);
        for key in &mut input[..case.active] {
            *key = households as u32 + *key % 257;
        }
        device.write(&buffers.scratch, &input);
        let source = sort_keys(
            &device,
            &buffers.scratch,
            &buffers.control,
            &buffers.dispatches,
            &case.parameters(),
            keys,
        ) as usize;
        let words = device.read(&buffers.scratch)?;
        let mut order = (0..case.active).collect::<Vec<_>>();
        order.sort_by_key(|&index| input[index]);
        assert_eq!(
            words[source..source + case.active],
            order.iter().map(|&index| input[index]).collect::<Vec<_>>()
        );
        assert_eq!(
            words[source + capacity..source + capacity + case.active],
            order.iter().map(|&index| index as u32).collect::<Vec<_>>()
        );
    }
    Ok(())
}

impl SortCase {
    fn parameters(&self) -> EconomyParameters {
        EconomyParameters {
            clock: crate::simulation::economy::parameters::MarketClock::Scalars,
            commercial_metrics: crate::simulation::economy::configuration::Feature::Disabled,
            scan: self.scan,
            empty_orders: crate::simulation::economy::parameters::EmptyOrderMode::Settle,
            day: self.active as u32,
            matching_round: 0,
            settlement_rotation: self.active as u32,
            phase: Phase::Opening,
            market: MarketFlag::Labor,
            good: 0,
            discovery: Discovery::Indexed,
            offset: 0,
            count: self.capacity as u32,
            status_start: 0,
            sort_source: 0,
            sort_width: 0,
            sort_count: 0,
        }
    }

    fn check(&self, device: &Device, actual: &SortBuffers, expected: &SortBuffers) -> Result<()> {
        let input = actual.reset(device, self);
        expected.reset(device, self);
        let parameters = self.parameters();
        encode(
            device,
            &expected.scratch,
            &expected.control,
            &expected.dispatches,
            &parameters,
            parallel::HistogramScan::Complete,
        );
        let source = sort_keys(
            device,
            &actual.scratch,
            &actual.control,
            &actual.dispatches,
            &parameters,
            SortKeys::Actors,
        ) as usize;
        assert_eq!(
            device.read(&actual.control)?,
            device.read(&expected.control)?
        );
        let actual = device.read(&actual.scratch)?;
        let expected = device.read(&expected.scratch)?;
        let reference_source =
            SortPlan::with_radix(&parameters, SortKeys::Actors, Radix::Nibble).output() as usize;
        match self.fault {
            Fault::Clear => {
                let mut order = (0..self.active).collect::<Vec<_>>();
                order.sort_by_key(|&index| input[index]);
                let expected_keys = order.iter().map(|&index| input[index]).collect::<Vec<_>>();
                let expected_items = order.iter().map(|&index| index as u32).collect::<Vec<_>>();
                assert_eq!(actual[source..source + self.active], expected_keys);
                assert_eq!(
                    expected[reference_source..reference_source + self.active],
                    expected_keys
                );
                assert_eq!(
                    actual[source + self.capacity..source + self.capacity + self.active],
                    expected_items
                );
                assert_eq!(
                    expected[reference_source + self.capacity
                        ..reference_source + self.capacity + self.active],
                    expected_items
                );
            }
            Fault::Latched | Fault::Pending => {
                assert_eq!(actual, input);
                assert_eq!(expected, input);
            }
        }
        Ok(())
    }
}

#[test]
fn sort_preserves_dynamic_counts_and_faults_on_gpu() -> Result<()> {
    for workgroup in [32, 256] {
        let device = crate::simulation::tests::device(workgroup)?;
        let capacity = 65554;
        let actual = SortBuffers::new(&device, capacity);
        let expected = SortBuffers::new(&device, capacity);
        for scan in [parallel::ScanMode::Shared, parallel::ScanMode::new(&device)] {
            for active in [65537, 0, 1, 33, 257, capacity] {
                SortCase {
                    capacity,
                    active,
                    scan,
                    fault: Fault::Clear,
                }
                .check(&device, &actual, &expected)?;
            }
            for fault in [Fault::Latched, Fault::Pending] {
                for active in [0, 257] {
                    SortCase {
                        capacity,
                        active,
                        scan,
                        fault,
                    }
                    .check(&device, &actual, &expected)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn input_tile_preserves_seller_ranges_and_rotated_buyer_priority_on_gpu() -> Result<()> {
    use crate::simulation::{
        economy::market::search::INPUT_BUYERS_FIELD,
        storage::{flags::EventStatus, layout::ProposalLayout},
    };
    let device = crate::simulation::tests::device(64)?;
    let capacity = 2 * INPUT_TILE + 1;
    let buffers = SortBuffers::new(&device, capacity);
    let mut proposals = vec![0; capacity * ProposalLayout::WORDS];
    for (buyer, proposal) in proposals
        .chunks_exact_mut(ProposalLayout::WORDS)
        .enumerate()
    {
        proposal[ProposalLayout::ACTOR] = (buyer % 13) as u32;
    }
    let proposals = device.tensor(&proposals);
    for orders in [1, 127, 128, 129, INPUT_TILE - 1, INPUT_TILE] {
        let case = SortCase {
            capacity,
            active: orders,
            scan: parallel::ScanMode::new(&device),
            fault: Fault::Clear,
        };
        let mut parameters = case.parameters();
        parameters.settlement_rotation = 2079;
        let mut jobs = vec![0; (INPUT_BUYERS_FIELD as usize + 1) * capacity];
        let buyers = &mut jobs[INPUT_BUYERS_FIELD as usize * capacity..][..orders];
        for (slot, buyer) in buyers.iter_mut().enumerate() {
            *buyer = ((orders - slot) * 2) as u32;
        }
        let mut expected = buyers.to_vec();
        expected.sort_by_key(|&buyer| {
            (
                buyer % 13,
                (buyer + capacity as u32 - parameters.settlement_rotation) % capacity as u32,
            )
        });
        buffers.reset(&device, &case);
        let mut clock = vec![0; crate::domain::Good::COUNT + 2];
        clock[crate::domain::Good::COUNT + 1] = parameters.settlement_rotation;
        sort_input_tile(
            &device,
            &device.tensor(&jobs),
            &proposals,
            &buffers.scratch,
            &buffers.control,
            &device.tensor(&clock),
            parameters.count,
        );
        let actual = device.read(&buffers.scratch)?;
        for (slot, &buyer) in expected.iter().enumerate() {
            assert_eq!(actual[slot], buyer % 13);
            assert_eq!(actual[capacity + slot], buyer);
            assert_eq!(
                actual[ScratchRegion::Statuses.start(capacity) + buyer as usize],
                EventStatus::Inactive as u32
            );
            let first = slot == 0 || expected[slot - 1] % 13 != buyer % 13;
            assert_eq!(
                actual[ScratchRegion::RangeStarts.start(capacity) + slot],
                if first { slot as u32 } else { u32::MAX }
            );
            if first {
                let length = expected[slot..].partition_point(|next| next % 13 == buyer % 13);
                assert_eq!(
                    actual[ScratchRegion::RangeLengths.start(capacity) + slot],
                    length as u32
                );
            }
        }
        assert_eq!(
            ControlWords::single(&device, &buffers.control, orders::RANGE_SLOTS_WORD)?,
            orders as u32
        );
    }
    Ok(())
}
