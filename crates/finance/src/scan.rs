use super::{systems::GroupOutcome, *};
pub use bad_econ_compute::storage::{flags::FaultFlags, tiles::Words};
use bad_econ_compute::system::{AsBufferArg, LANE, Members, Tiling};
pub use bad_econ_compute::{
    parallel::{
        ScanHierarchy, ScanLevel, ScanMode,
        workgroup::{TickTree, WorkgroupTree},
    },
    storage::flags::KernelFaults,
};
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::EconomyHost;

pub(super) struct Scan {
    shape: ScanShape,
    mode: ScanMode,
    faults: CubeTensor,
}

struct ScanShape {
    hierarchy: ScanHierarchy,
    channels: usize,
    width: u32,
}

#[derive(Clone, Copy)]
enum ScanStep {
    Blocks,
    Offsets,
}

struct ScanPass<'a> {
    step: ScanStep,
    level: &'a ScanLevel,
    first_fault: usize,
}

impl ScanShape {
    fn groups(&self, step: ScanStep, level: &ScanLevel) -> usize {
        match step {
            ScanStep::Blocks => level.blocks * self.channels,
            ScanStep::Offsets => (level.count * self.channels).div_ceil(self.width as usize),
        }
    }

    fn passes(&self) -> impl Iterator<Item = ScanPass<'_>> {
        self.hierarchy
            .levels
            .iter()
            .map(|level| (ScanStep::Blocks, level))
            .chain(
                self.hierarchy
                    .offset_levels()
                    .iter()
                    .rev()
                    .map(|level| (ScanStep::Offsets, level)),
            )
            .scan(0usize, |first_fault, (step, level)| {
                let pass = ScanPass {
                    step,
                    level,
                    first_fault: *first_fault,
                };
                *first_fault += self.groups(step, level);
                Some(pass)
            })
    }

    fn fault_words(&self) -> usize {
        self.passes()
            .map(|pass| self.groups(pass.step, pass.level))
            .sum()
    }
}

impl Scan {
    pub(super) fn new(device: &Device, count: usize, channels: usize) -> Self {
        let shape = ScanShape {
            hierarchy: ScanHierarchy::new(0, count, device.workgroup(), channels),
            channels,
            width: device.workgroup(),
        };
        Self {
            faults: device.empty(shape.fault_words().max(1)),
            shape,
            mode: ScanMode::new(device),
        }
    }

    pub(super) fn words(&self) -> usize {
        self.shape.hierarchy.end.max(1) * TICK_WORDS
    }

    pub(super) fn run(&self, host: &EconomyHost<'_>, buffer: &CubeTensor) -> Result<FaultFlags> {
        self.shape.passes().for_each(|pass| {
            let tiling = Tiling::over(
                LANE,
                self.shape.groups(pass.step, pass.level) * self.shape.width as usize,
                self.shape.width,
            );
            let level = TickLevelLaunch {
                buffer: buffer.buffer_arg(),
                faults: self.faults.buffer_arg(),
                first_fault: pass.first_fault as u32,
                offset: pass.level.offset as u32,
                count: pass.level.count as u32,
                channels: self.shape.channels as u32,
            };
            match pass.step {
                ScanStep::Blocks => {
                    host.dispatch::<_, TickBlocks>(scan_tick_blocks, tiling, |_| TickBlocksLaunch {
                        level,
                        mode: self.mode,
                    })
                }
                ScanStep::Offsets => {
                    host.dispatch::<_, TickLevel>(add_preceding_blocks, tiling, |_| level)
                }
            }
        });
        FaultFlags::new(
            host.device()
                .read_range(&self.faults, 0, self.shape.fault_words())?
                .into_iter()
                .fold(0, |bits, word| bits | word),
        )
    }
}

#[derive(CubeType, CubeLaunch)]
struct TickLevel {
    buffer: Words,
    faults: Words,
    first_fault: u32,
    offset: u32,
    count: u32,
    channels: u32,
}

#[derive(CubeType, CubeLaunch)]
struct TickBlocks {
    level: TickLevel,
    #[cube(comptime)]
    mode: ScanMode,
}

#[system(threads)]
fn scan_tick_blocks(mut blocks: Config<TickBlocks>, members: Members) {
    let mode = comptime!(blocks.value.mode);
    let level = &mut blocks.value.level;
    let blocks = ceildiv(level.count, members.width);
    let channel = members.group / blocks;
    let block = members.group % blocks;
    let id = block * members.width + members.unit;
    let slot = (level.offset + channel * level.count + id) * TICK_WORDS as u32;
    let mut value = zero();
    if channel < level.channels && id < level.count {
        value = level.buffer.amount(slot);
    }
    let prefix = TickPrefix::scan(value, mode, &members);
    let folded = GroupOutcome::fold(prefix.faults.bits(), 0u32, &members);
    if members.unit == 0 {
        level
            .faults
            .set(level.first_fault + members.group, folded.faults);
    }
    if channel < level.channels && id < level.count {
        level.buffer.set_amount(slot, prefix.inclusive);
    }
    if channel < level.channels && members.unit == 0 {
        level.buffer.set_amount(
            (level.offset + level.count * level.channels + channel * blocks + block)
                * TICK_WORDS as u32,
            prefix.total,
        );
    }
}

#[system(threads)]
fn add_preceding_blocks(mut level: Config<TickLevel>, members: Members) {
    let level = &mut level.value;
    let id = members.item;
    let channel = id / level.count;
    let block = (id % level.count) / members.width;
    let mut bits = 0u32;
    if channel < level.channels && block > 0 {
        let preceding = level.offset
            + level.count * level.channels
            + channel * ceildiv(level.count, members.width)
            + block
            - 1;
        let slot = (level.offset + id) * TICK_WORDS as u32;
        let sum = plus(
            level.buffer.amount(slot),
            level.buffer.amount(preceding * TICK_WORDS as u32),
        );
        bits = sum.faults.bits();
        level.buffer.set_amount(slot, sum.value);
    }
    let folded = GroupOutcome::fold(bits, 0u32, &members);
    if members.unit == 0 {
        level
            .faults
            .set(level.first_fault + members.group, folded.faults);
    }
}

#[derive(CubeType)]
struct TickPrefix {
    inclusive: Ticks,
    total: Ticks,
    faults: KernelFaults,
}

#[cube]
impl TickPrefix {
    fn scan(value: Ticks, #[comptime] mode: ScanMode, members: &Members) -> TickPrefix {
        match mode {
            ScanMode::Shared => Self::shared(value, members),
            ScanMode::Plane => Self::plane(value, members),
        }
    }

    fn shared(value: Ticks, members: &Members) -> TickPrefix {
        let mut tree = TickTree::new(value, members);
        WorkgroupTree::inclusive_scan::<TickTree>(&mut tree, members);
        TickPrefix {
            inclusive: tree.values[members.unit as usize],
            total: tree.values[members.width as usize - 1],
            faults: tree.faults,
        }
    }

    fn plane(value: Ticks, members: &Members) -> TickPrefix {
        let mut inclusive = value;
        let mut faults = KernelFaults::none();
        let mut stride = 1u32;
        while stride < PLANE_DIM {
            let preceding = plane_shuffle_up(inclusive, stride);
            if UNIT_POS_PLANE >= stride {
                let sum = plus(inclusive, preceding);
                inclusive = sum.value;
                faults.insert(sum.faults);
            }
            stride *= 2;
        }
        let plane = members.unit / PLANE_DIM;
        let mut planes = WorkgroupTree::planes::<Ticks>();
        if UNIT_POS_PLANE == min(PLANE_DIM, members.width - plane * PLANE_DIM) - 1 {
            planes[plane as usize] = inclusive;
        }
        sync_cube();
        let mut preceding = zero();
        let mut total = zero();
        for index in 0..ceildiv(members.width, PLANE_DIM) {
            let count = planes[index as usize];
            let sum = plus(total, count);
            total = sum.value;
            faults.insert(sum.faults);
            if index < plane {
                preceding = total;
            }
        }
        let sum = plus(inclusive, preceding);
        faults.insert(sum.faults);
        TickPrefix {
            inclusive: sum.value,
            total,
            faults,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_compute::storage::{flags::CONTROL_WORDS, layout::encode};
    use bad_econ_domain::{Experiment, Scenario};
    use bad_econ_world::{
        buffers::DeviceEconomy, configuration::Configuration, layout::ActorMetadataRows,
    };

    struct Economy {
        device: Device,
        config: Configuration,
        state: CubeTensor,
        actors: CubeTensor,
        control: CubeTensor,
    }

    impl Economy {
        fn new(workgroup: u32) -> Result<Self> {
            let device = bad_econ_compute::testing::device(workgroup)?;
            let scenario = Scenario::baseline(4, 42, Experiment::Baseline)?;
            let initial = scenario.initial()?;
            Ok(Self {
                config: Configuration::new(
                    &device,
                    &scenario,
                    &initial,
                    &bad_econ_routing::Transports,
                ),
                state: device.tensor(bytemuck::cast_slice(&encode(&initial.values))),
                actors: device
                    .tensor(&ActorMetadataRows::from_actors(&scenario, &initial.actors).words()),
                control: device.empty(CONTROL_WORDS),
                device,
            })
        }

        fn host(&self) -> EconomyHost<'_> {
            DeviceEconomy {
                device: &self.device,
                state: &self.state,
                actors: &self.actors,
                config: &self.config,
            }
            .hosted(&self.control, 0)
        }
    }

    fn check_scan(economy: &Economy, input: &[u64], channels: usize, mode: ScanMode) -> Result<()> {
        let device = &economy.device;
        let count = input.len() / channels;
        let mut plan = Scan::new(device, count, channels);
        plan.mode = mode;
        let mut words = vec![u32::MAX; plan.words() + 16];
        for (value, words) in input.iter().zip(words.chunks_exact_mut(TICK_WORDS)) {
            words.copy_from_slice(&[*value as u32, (value >> 32) as u32]);
        }
        let buffer = device.tensor(&words);
        let faults = plan.run(&economy.host(), &buffer)?;
        let actual = device.read(&buffer)?;
        let mut expected_faults = FaultFlags::empty();
        for (channel, values) in input.chunks(count.max(1)).enumerate() {
            let mut sum = 0u128;
            for (index, value) in values.iter().enumerate() {
                sum += u128::from(*value);
                let word = (channel * count + index) * TICK_WORDS;
                let prefix = u64::from(actual[word]) | (u64::from(actual[word + 1]) << 32);
                assert_eq!(
                    prefix,
                    sum as u64,
                    "workgroup {}, count {count}, channel {channel}, index {index}",
                    device.workgroup(),
                );
            }
            if sum > u128::from(u64::MAX) {
                expected_faults.insert(FaultFlags::ARITHMETIC_OVERFLOW);
            }
        }
        assert_eq!(faults, expected_faults);
        assert_eq!(actual[plan.words()..], [u32::MAX; 16]);
        Ok(())
    }

    #[test]
    fn hierarchical_tick_scans_preserve_channels_and_partial_blocks_on_gpu() -> Result<()> {
        for workgroup in [32, 256] {
            let economy = Economy::new(workgroup)?;
            let block = workgroup as usize;
            let mut counts = vec![
                0,
                1,
                31,
                32,
                33,
                block - 1,
                block,
                block + 1,
                block * block + 1,
                65537,
            ];
            counts.sort_unstable();
            counts.dedup();
            for channels in [1, 5] {
                for &count in &counts {
                    let input = (0..channels)
                        .flat_map(|channel| {
                            (0..count).map(move |index| {
                                ((channel as u64 + index as u64 % 13) << 32) + index as u64 % 17
                            })
                        })
                        .collect::<Vec<_>>();
                    for mode in [ScanMode::Shared, ScanMode::new(&economy.device)] {
                        check_scan(&economy, &input, channels, mode)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hierarchical_tick_scans_report_overflow_at_every_level_on_gpu() -> Result<()> {
        for workgroup in [32, 256] {
            let economy = Economy::new(workgroup)?;
            let block = workgroup as usize;
            for mode in [ScanMode::Shared, ScanMode::new(&economy.device)] {
                check_scan(&economy, &[u64::MAX], 1, mode)?;
                check_scan(&economy, &[1, u64::MAX - 1, 0], 1, mode)?;
                check_scan(&economy, &[1, u64::MAX - 1, 1], 1, mode)?;
                for boundary in [1, block, block * block] {
                    let count = boundary + 1;
                    let mut input = vec![0; count * 5];
                    input[2 * count] = u64::MAX;
                    check_scan(&economy, &input, 5, mode)?;
                    input[2 * count + boundary] = 1;
                    check_scan(&economy, &input, 5, mode)?;
                }
                let repeated = (0..(block * block + 1) * 5)
                    .map(|index| match index % 3 {
                        0 => u64::MAX,
                        1 => 1u64 << 63,
                        _ => u64::from(u32::MAX),
                    })
                    .collect::<Vec<_>>();
                check_scan(&economy, &repeated, 5, mode)?;
            }
        }
        Ok(())
    }
}
