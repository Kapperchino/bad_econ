use super::*;
use crate::economy::flags::MarketFlag;
use crate::economy::{flags, scratch};
use anyhow::Result;
use bad_econ_compute::{gpu::control::ControlWords, storage::flags::FAULT_WORD};
use bad_econ_domain::Phase;

struct SortBuffers {
    scratch: CubeTensor,
    control: CubeTensor,
    dispatches: CubeTensor,
}

impl SortBuffers {
    fn new(device: &Device, capacity: usize) -> Self {
        Self {
            scratch: device.empty(scratch::scratch_words(capacity)),
            control: device.empty(orders::tests::SEARCH_CONTROL_WORDS),
            dispatches: orders::SearchBuffers::dispatch_buffer(device),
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
        let mut control = orders::tests::search_control([
            orders::tests::ControlWord {
                word: CONSTRUCTED_EVENTS_WORD,
                value: case.active as u32,
            },
            orders::tests::ControlWord {
                word: FAULT_WORD,
                value: match case.fault {
                    Fault::Clear | Fault::Pending => 0,
                    Fault::Latched => 1,
                },
            },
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

struct StableOrder {
    keys: Vec<u32>,
    items: Vec<u32>,
}

impl StableOrder {
    fn new(input: &[u32], active: usize) -> Self {
        let mut order = (0..active).collect::<Vec<_>>();
        order.sort_by_key(|&index| input[index]);
        Self {
            keys: order.iter().map(|&index| input[index]).collect(),
            items: order.iter().map(|&index| index as u32).collect(),
        }
    }
}

#[test]
fn radix_sorts_preserve_stability_faults_and_restored_dispatches_on_gpu() -> Result<()> {
    let device = bad_econ_compute::testing::device(64)?;
    for capacity in [65_535, 1_010_003] {
        let buffers = SortBuffers::new(&device, capacity);
        for keys in [
            SortKeys::Actors,
            SortKeys::Firms {
                households: capacity as u32 - 10_003,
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
                        let input = buffers.reset_keys(&device, &case, keys);
                        let dispatches = device.read(&buffers.dispatches)?;
                        let source = sort_keys(
                            &device,
                            &buffers.scratch,
                            &buffers.control,
                            &buffers.dispatches,
                            &case.parameters(),
                            keys,
                        ) as usize;
                        assert_eq!(device.read(&buffers.dispatches)?, dispatches);
                        let words = device.read(&buffers.scratch)?;
                        match fault {
                            Fault::Clear => {
                                let expected = StableOrder::new(&input, active);
                                assert_eq!(words[source..source + active], expected.keys);
                                assert_eq!(
                                    words[source + capacity..source + capacity + active],
                                    expected.items
                                );
                                assert_eq!(words[words.len() - 16..], [u32::MAX; 16]);
                            }
                            Fault::Latched | Fault::Pending => assert_eq!(words, input),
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
    let device = bad_econ_compute::testing::device(64)?;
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
        let expected = StableOrder::new(&input, case.active);
        assert_eq!(words[source..source + case.active], expected.keys);
        assert_eq!(
            words[source + capacity..source + capacity + case.active],
            expected.items
        );
    }
    Ok(())
}

#[test]
fn bounded_sorts_prepare_dispatches_for_their_own_histogram_span_on_gpu() -> Result<()> {
    let device = bad_econ_compute::testing::device(64)?;
    let case = SortCase {
        capacity: 21_046,
        active: 3_333,
        scan: parallel::ScanMode::new(&device),
        fault: Fault::Clear,
    };
    let keys = SortKeys::Firms { households: 11_046 };
    let buffers = SortBuffers::new(&device, case.capacity);
    let input = buffers.reset_keys(&device, &case, keys);
    let source = sort_keys(
        &device,
        &buffers.scratch,
        &buffers.control,
        &buffers.dispatches,
        &EconomyParameters {
            sort_count: 4_096,
            ..case.parameters()
        },
        keys,
    ) as usize;
    let words = device.read(&buffers.scratch)?;
    let expected = StableOrder::new(&input, case.active);
    assert_eq!(words[source..source + case.active], expected.keys);
    assert_eq!(
        words[source + case.capacity..source + case.capacity + case.active],
        expected.items
    );
    Ok(())
}

impl SortCase {
    fn parameters(&self) -> EconomyParameters {
        EconomyParameters {
            day: self.active as u32,
            settlement_rotation: self.active as u32,
            count: self.capacity as u32,
            ..EconomyParameters::new(self.scan, Phase::Opening, MarketFlag::Labor)
        }
    }

    fn check(&self, device: &Device, buffers: &SortBuffers) -> Result<()> {
        let input = buffers.reset(device, self);
        let source = sort_keys(
            device,
            &buffers.scratch,
            &buffers.control,
            &buffers.dispatches,
            &self.parameters(),
            SortKeys::Actors,
        ) as usize;
        let actual = device.read(&buffers.scratch)?;
        match self.fault {
            Fault::Clear => {
                let order = StableOrder::new(&input, self.active);
                assert_eq!(actual[source..source + self.active], order.keys);
                assert_eq!(
                    actual[source + self.capacity..source + self.capacity + self.active],
                    order.items
                );
            }
            Fault::Latched | Fault::Pending => assert_eq!(actual, input),
        }
        Ok(())
    }
}

#[test]
fn sort_preserves_dynamic_counts_and_faults_on_gpu() -> Result<()> {
    for workgroup in [32, 256] {
        let device = bad_econ_compute::testing::device(workgroup)?;
        let capacity = 65554;
        let buffers = SortBuffers::new(&device, capacity);
        for scan in [parallel::ScanMode::Shared, parallel::ScanMode::new(&device)] {
            for active in [65537, 0, 1, 33, 257, capacity] {
                SortCase {
                    capacity,
                    active,
                    scan,
                    fault: Fault::Clear,
                }
                .check(&device, &buffers)?;
            }
            for fault in [Fault::Latched, Fault::Pending] {
                for active in [0, 257] {
                    SortCase {
                        capacity,
                        active,
                        scan,
                        fault,
                    }
                    .check(&device, &buffers)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn input_tile_preserves_seller_ranges_and_rotated_buyer_priority_on_gpu() -> Result<()> {
    let device = bad_econ_compute::testing::device(64)?;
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
        let mut jobs = vec![0; (InputColumn::InputBuyers as usize + 1) * capacity];
        let buyers = &mut jobs[InputColumn::InputBuyers as usize * capacity..][..orders];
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
        let mut clock = vec![0; Good::COUNT + 2];
        clock[Good::COUNT + 1] = parameters.settlement_rotation;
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
            ControlWords::single(&device, &buffers.control, flags::RANGE_SLOTS_WORD)?,
            orders as u32
        );
    }
    Ok(())
}
