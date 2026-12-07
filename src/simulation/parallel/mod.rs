use crate::simulation::system::{CONTROL, Members, SLOT, WORD};
pub(super) mod bits;
pub(super) mod group;
pub(super) mod reduction;
pub(super) mod scatter;
pub(super) mod search;
pub(super) mod sort;
mod systems;
pub(super) mod workgroup;
use super::{
    Device,
    storage::words::ceildiv,
    system::{DISPATCH_WORDS, System, Tiling},
};
use crate::simulation::capabilities::{PlaneOps, PlaneSizes, PlaneWidth};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use systems::*;
pub(super) use workgroup::{PrefixSum, Reduction, prefix_sum, reduce, sum_wide};

pub(super) struct ScanLevel {
    pub offset: usize,
    pub count: usize,
    pub blocks: usize,
}

pub(super) struct ScanHierarchy {
    pub levels: Vec<ScanLevel>,
    pub end: usize,
}

impl ScanHierarchy {
    pub fn new(mut offset: usize, mut count: usize, span: u32, channels: usize) -> Self {
        assert!(span > 1, "a scan block must cover at least two values");
        let mut levels = Vec::new();
        while count > 1 {
            let blocks = count.div_ceil(span as usize);
            levels.push(ScanLevel {
                offset,
                count,
                blocks,
            });
            offset += count * channels;
            count = blocks;
        }
        Self {
            levels,
            end: offset + count * channels,
        }
    }

    pub fn offset_levels(&self) -> &[ScanLevel] {
        &self.levels[..self.levels.len().saturating_sub(1)]
    }
}

#[derive(Clone, Copy)]
enum ScanRoute {
    Levels,
    Flat,
}

impl ScanRoute {
    fn new(count: usize, span: u32) -> Self {
        match (count > span as usize, count <= FLAT_SCAN_LIMIT) {
            (true, true) => Self::Flat,
            _ => Self::Levels,
        }
    }
}

const FLAT_SCAN_LIMIT: usize = 1 << 16;

pub(super) fn scan(device: &Device, buffer: &CubeTensor, offset: usize, count: usize) {
    match ScanRoute::new(count, device.workgroup()) {
        ScanRoute::Flat => flat_scan(device, buffer, offset, count),
        ScanRoute::Levels => level_scan(device, buffer, offset, count),
    }
}

fn flat_scan(device: &Device, buffer: &CubeTensor, offset: usize, count: usize) {
    use crate::simulation::gpu::device::MAX_WORKGROUP_SIZE;
    use crate::simulation::system::{AsBufferArg, ITEMS};
    FlatScan::launch_tiled(
        device,
        Tiling::whole(ITEMS, MAX_WORKGROUP_SIZE as usize, MAX_WORKGROUP_SIZE),
        |_| FlatScanInputLaunch {
            buffer: buffer.buffer_arg(),
            offset: offset as u32,
            count: count as u32,
            span: device.workgroup(),
            mode: ScanMode::new(device),
        },
    );
}

fn level_scan(device: &Device, buffer: &CubeTensor, offset: usize, count: usize) {
    let mode = ScanMode::new(device);
    let hierarchy = ScanHierarchy::new(offset, count, device.workgroup(), 1);
    let words = buffer.meta.num_elements();
    for level in &hierarchy.levels {
        BlockScan::launch_tiled(
            device,
            Tiling::over(SLOT, level.count, device.workgroup()).axis(WORD, words),
            |binder| BlockScanInputLaunch {
                buffer: binder.bind(buffer, &[WORD], &[words]),
                offset: level.offset as u32,
                count: level.count as u32,
                mode,
            },
        );
    }
    for level in hierarchy.offset_levels().iter().rev() {
        BlockOffsets::launch_tiled(
            device,
            Tiling::over(SLOT, level.count, device.workgroup()).axis(WORD, words),
            |binder| BlockOffsetInputLaunch {
                buffer: binder.bind(buffer, &[WORD], &[words]),
                offset: level.offset as u32,
                count: level.count as u32,
            },
        );
    }
}

#[derive(CubeType, Clone, Copy)]
struct LevelSlots {
    offset: u32,
    bound: u32,
}

#[cube]
impl LevelSlots {
    fn new(offset: u32, bound: u32) -> LevelSlots {
        LevelSlots { offset, bound }
    }

    fn value(&self, id: u32) -> u32 {
        self.offset + id
    }

    fn block_total(&self, block: u32) -> u32 {
        self.offset + self.bound + block
    }

    fn preceding_total(&self, block: u32) -> u32 {
        self.offset + self.bound + block - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn block_prefix_sums_preserve_inclusive_values_and_totals_on_gpu() -> Result<()> {
        for workgroup in [32, 256] {
            let device = crate::tests::support::device(workgroup)?;
            for mode in [ScanMode::Shared, ScanMode::new(&device)] {
                for count in [0usize, 1, 31, 32, 33, 127, 128, 129, 257, 1025] {
                    let offset = 7;
                    let blocks = count.div_ceil(workgroup as usize);
                    let input = (0..count)
                        .map(|index| match index % 5 {
                            0 => u32::MAX,
                            _ => (index % 7) as u32,
                        })
                        .collect::<Vec<_>>();
                    let mut expected = Vec::new();
                    let mut totals = Vec::new();
                    for block in input.chunks(workgroup as usize) {
                        let mut sum = 0u32;
                        for value in block {
                            sum = sum.wrapping_add(*value);
                            expected.push(sum);
                        }
                        totals.push(sum);
                    }
                    let mut words = vec![u32::MAX; offset + count + blocks + 16];
                    words[offset..offset + count].copy_from_slice(&input);
                    let buffer = device.tensor(&words);
                    BlockScan::launch_tiled(
                        &device,
                        Tiling::over(SLOT, count, workgroup).axis(WORD, words.len()),
                        |binder| BlockScanInputLaunch {
                            buffer: binder.bind(&buffer, &[WORD], &[words.len()]),
                            offset: offset as u32,
                            count: count as u32,
                            mode,
                        },
                    );
                    let actual = device.read(&buffer)?;
                    assert_eq!(
                        actual[offset..offset + count],
                        expected,
                        "workgroup {workgroup}, mode {mode:?}, count {count}"
                    );
                    assert_eq!(actual[offset + count..offset + count + blocks], totals);
                    assert_eq!(actual[..offset], words[..offset]);
                    assert_eq!(actual[actual.len() - 16..], [u32::MAX; 16]);
                }
            }
        }
        Ok(())
    }

    #[derive(Clone, Copy, Debug)]
    enum ActiveScanState {
        Ready,
        Faulted,
    }

    #[test]
    fn active_histogram_block_prefix_sums_preserve_sparse_tiles_wrapping_and_faults_on_gpu()
    -> Result<()> {
        for workgroup in [32, 256] {
            let device = crate::tests::support::device(workgroup)?;
            let boundary =
                workgroup as usize * workgroup as usize * ACTIVE_SCAN_ITEMS as usize / 16;
            let scalar_capacity = (workgroup as usize).pow(3) / 16;
            for capacity in [scalar_capacity, scalar_capacity + 1, 2_097_153] {
                let bound = 16 * capacity.div_ceil(workgroup as usize);
                for active in [0, 1, boundary - 1, boundary, boundary + 1, capacity] {
                    let count = 16 * active.div_ceil(workgroup as usize);
                    let input = (0..count)
                        .map(|index| match index % 5 {
                            0 => u32::MAX,
                            _ => (index % 7) as u32,
                        })
                        .collect::<Vec<_>>();
                    for state in [ActiveScanState::Ready, ActiveScanState::Faulted] {
                        let offset = 7;
                        let mut words = vec![u32::MAX; offset + bound * 2 + 256];
                        words[offset..offset + count].copy_from_slice(&input);
                        let mut control =
                            vec![0; crate::simulation::storage::flags::CONTROL_WORDS + 3];
                        control[crate::simulation::storage::flags::CONSTRUCTED_EVENTS_WORD] =
                            active as u32;
                        control[crate::simulation::storage::flags::FAULT_WORD] = match state {
                            ActiveScanState::Ready => 0,
                            ActiveScanState::Faulted => 1,
                        };
                        let buffer = device.tensor(&words);
                        let control = device.tensor(&control);
                        let dispatches =
                            crate::simulation::economy::market::orders::SearchBuffers::dispatch_buffer(&device);
                        crate::simulation::economy::market::orders::prepare_dispatch(
                            &device,
                            &control,
                            &dispatches,
                            capacity,
                        );
                        scan_active(
                            &device,
                            &buffer,
                            offset,
                            bound,
                            &control,
                            HistogramDispatch {
                                buffer: &dispatches,
                                slot:
                                    crate::simulation::economy::market::orders::HISTOGRAM_DISPATCH,
                            },
                        );
                        let actual = device.read(&buffer)?;
                        let span = workgroup as usize
                            * ActiveScanTile::new(&device, bound).items() as usize;
                        let expected = match state {
                            ActiveScanState::Ready => input
                                .chunks(span)
                                .flat_map(|block| {
                                    block
                                        .iter()
                                        .scan(0u32, |total, value| {
                                            *total = total.wrapping_add(*value);
                                            Some(*total)
                                        })
                                        .collect::<Vec<_>>()
                                })
                                .collect::<Vec<_>>(),
                            ActiveScanState::Faulted => input.clone(),
                        };
                        assert_eq!(
                            actual[offset..offset + count],
                            expected,
                            "workgroup {workgroup}, active {active}, {state:?}"
                        );
                        assert_eq!(actual[..offset], words[..offset]);
                        assert_eq!(actual[actual.len() - 16..], [u32::MAX; 16]);
                        match state {
                            ActiveScanState::Ready => (),
                            ActiveScanState::Faulted => assert_eq!(actual, words),
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn flat_prefix_sums_match_every_hierarchy_level_on_gpu() -> Result<()> {
        for workgroup in [32, 64, 256] {
            let device = crate::tests::support::device(workgroup)?;
            for count in [2usize, 33, 65, 257, 4097, 65_536] {
                let offset = 5;
                let words = (0..offset + 2 * count + 64)
                    .map(|index| match index % 3 {
                        0 => u32::MAX - index as u32,
                        _ => (index * 2_654_435_761usize % 1_000_003) as u32,
                    })
                    .collect::<Vec<_>>();
                let levels = device.tensor(&words);
                let flat = device.tensor(&words);
                level_scan(&device, &levels, offset, count);
                flat_scan(&device, &flat, offset, count);
                assert_eq!(
                    device.read(&flat)?,
                    device.read(&levels)?,
                    "workgroup {workgroup}, count {count}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn hierarchical_prefix_sums_preserve_partial_blocks_on_gpu() -> Result<()> {
        for workgroup in [32, 256] {
            let device = crate::tests::support::device(workgroup)?;
            for count in [0, 1, 31, 32, 33, 127, 128, 129, 4097, 65537] {
                let offset = 7;
                let input = (0..count)
                    .map(|index| (index % 7) as u32)
                    .collect::<Vec<_>>();
                let mut expected = 0;
                let expected = input
                    .iter()
                    .map(|value| {
                        expected += value;
                        expected
                    })
                    .collect::<Vec<_>>();
                let mut words = vec![u32::MAX; offset + count * 2 + 256];
                words[offset..offset + count].copy_from_slice(&input);
                let buffer = device.tensor(&words);
                scan(&device, &buffer, offset, count);
                let actual = device.read(&buffer)?;
                assert_eq!(
                    actual[offset..offset + count],
                    expected,
                    "workgroup {workgroup}, count {count}"
                );
                assert_eq!(actual[..offset], words[..offset]);
                assert_eq!(actual[actual.len() - 16..], [u32::MAX; 16]);
            }
        }
        Ok(())
    }
}

const ACTIVE_SCAN_ITEMS: u32 = 8;

#[derive(Clone, Copy)]
pub(super) struct HistogramLayout {
    pub bins: u32,
    pub source_workgroup: u32,
}

#[derive(Clone, Copy)]
pub(super) enum ActiveScanTile {
    Scalar,
    Tiled,
}

impl ActiveScanTile {
    pub fn new(device: &Device, bound: usize) -> Self {
        match bound > (device.workgroup() * device.workgroup()) as usize {
            true => Self::Tiled,
            false => Self::Scalar,
        }
    }

    pub fn items(self) -> u32 {
        match self {
            Self::Scalar => 1,
            Self::Tiled => ACTIVE_SCAN_ITEMS,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct HistogramDispatch<'a> {
    pub buffer: &'a CubeTensor,
    pub slot: usize,
}

pub(super) fn scan_active(
    device: &Device,
    buffer: &CubeTensor,
    offset: usize,
    count: usize,
    control: &CubeTensor,
    dispatches: HistogramDispatch<'_>,
) {
    scan_histogram(
        device,
        buffer,
        offset,
        count,
        control,
        dispatches,
        HistogramLayout {
            bins: 16,
            source_workgroup: device.workgroup(),
        },
    );
}

pub(super) fn scan_histogram(
    device: &Device,
    buffer: &CubeTensor,
    offset: usize,
    count: usize,
    control: &CubeTensor,
    dispatches: HistogramDispatch<'_>,
    layout: HistogramLayout,
) {
    let items = ActiveScanTile::new(device, count).items();
    let mode = ScanMode::new(device);
    let span = device.workgroup() * items;
    let hierarchy = ScanHierarchy::new(offset, count, span, 1);
    let words = buffer.meta.num_elements();
    let control_words = control.meta.num_elements();
    let launch = |index: usize, level: &ScanLevel, pass| {
        HistogramKernel::launch_tiled(
            device,
            Tiling::over(
                SLOT,
                level.blocks * device.workgroup() as usize,
                device.workgroup(),
            )
            .axis(WORD, words)
            .axis(CONTROL, control_words)
            .indirect(dispatches.buffer, dispatches.slot + index * DISPATCH_WORDS),
            |binder| HistogramInputLaunch {
                buffer: binder.bind(buffer, &[WORD], &[words]),
                control: binder.bind(control, &[CONTROL], &[control_words]),
                offset: level.offset as u32,
                bound: level.count as u32,
                divisor: span.pow(index as u32),
                items,
                pass,
                histogram_bins: layout.bins,
                source_workgroup: layout.source_workgroup,
            },
        );
    };
    for (index, level) in hierarchy.levels.iter().enumerate() {
        launch(index, level, HistogramPass::Scan(mode));
    }
    for (index, level) in hierarchy.offset_levels().iter().enumerate().skip(1).rev() {
        launch(index, level, HistogramPass::AddOffsets);
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ScanMode {
    Shared,
    Plane,
}

impl ScanMode {
    pub fn new(device: &Device) -> Self {
        match device.capabilities.plane_ops {
            PlaneOps::Supported => Self::Plane,
            PlaneOps::Unsupported => Self::Shared,
        }
    }
}

fn scan_planes(planes: PlaneSizes) -> PlaneWidth {
    match (
        cfg!(all(target_os = "macos", target_arch = "x86_64")),
        planes.min,
    ) {
        (false, 1..) => planes.width(),
        _ => PlaneWidth::Varying,
    }
}

#[cube]
pub(super) fn scan_blocks(
    words: &mut crate::simulation::storage::tiles::Words,
    start: u32,
    blocks: u32,
    origin: u32,
    members: &Members,
) -> u32 {
    let span = ceildiv(blocks, members.width);
    let first = min(members.unit * span, blocks);
    let last = min(first + span, blocks);
    let mut sum = 0u32;
    let mut block = first;
    while block < last {
        sum += words.get(start + block);
        block += 1;
    }
    let prefix = prefix_sum::<u32>(sum, members);
    let mut base = origin + prefix.inclusive - sum;
    block = first;
    while block < last {
        let count = words.get(start + block);
        words.set(start + block, base);
        base += count;
        block += 1;
    }
    origin + prefix.total
}

#[cube]
pub(super) fn scan_prefix(
    value: u32,
    #[comptime] mode: ScanMode,
    members: &Members,
) -> PrefixSum<u32> {
    match mode {
        ScanMode::Shared => prefix_sum::<u32>(value, members),
        ScanMode::Plane => {
            let hardware = comptime::hardware_properties().comptime();
            let width = match comptime!(scan_planes(PlaneSizes {
                min: hardware.plane_size_min,
                max: hardware.plane_size_max,
            })) {
                PlaneWidth::Fixed(width) => u32::new(comptime!(i64::from(width))),
                PlaneWidth::Varying => PLANE_DIM,
            };
            let inclusive = plane_inclusive_sum(value);
            let mut preceding = 0u32;
            let mut total = 0u32;
            if members.width <= width {
                total = plane_sum(value);
            } else {
                let mut planes = workgroup::WorkgroupTree::planes::<u32>();
                let plane = PLANE_POS;
                if UNIT_POS_PLANE == min(width, members.width - plane * width) - 1 {
                    planes[plane as usize] = inclusive;
                }
                sync_cube();
                for index in 0..ceildiv(members.width, width) {
                    let count = planes[index as usize];
                    total += count;
                    if index < plane {
                        preceding += count;
                    }
                }
                sync_cube();
            }
            PrefixSum {
                inclusive: inclusive + preceding,
                total,
            }
        }
    }
}
