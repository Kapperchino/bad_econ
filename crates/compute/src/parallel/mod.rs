use crate::system::AsBufferArg;
use crate::system::Members;
pub mod bits;
pub mod columns;
pub mod crew;
pub mod group;
pub mod reduction;
pub mod roster;
pub mod scatter;
pub mod search;
pub mod sort;
pub mod sparse;
mod systems;
pub mod workgroup;
use super::{
    Device,
    storage::words::ceildiv,
    system::{Tiling, dispatch},
};
use crate::capabilities::{PlaneOps, PlaneSizes, PlaneWidth};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use systems::*;
pub use workgroup::{PrefixSum, Reduction, prefix_sum, reduce};

pub struct ScanLevel {
    pub offset: usize,
    pub count: usize,
    pub blocks: usize,
}

pub struct ScanHierarchy {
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

pub fn scan(device: &Device, buffer: &CubeTensor, offset: usize, count: usize) {
    match ScanRoute::new(count, device.workgroup()) {
        ScanRoute::Flat => flat_scan(device, buffer, offset, count),
        ScanRoute::Levels => level_scan(device, buffer, offset, count),
    }
}

fn flat_scan(device: &Device, buffer: &CubeTensor, offset: usize, count: usize) {
    use crate::gpu::device::MAX_WORKGROUP_SIZE;
    use crate::system::AsBufferArg;
    dispatch(
        device,
        scan_flat,
        Tiling::whole(MAX_WORKGROUP_SIZE as usize, MAX_WORKGROUP_SIZE),
        FlatScanInputLaunch {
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
    let _words = buffer.meta.num_elements();
    for level in &hierarchy.levels {
        dispatch(
            device,
            accumulate_blocks,
            Tiling::over(level.count, device.workgroup()),
            BlockScanInputLaunch {
                buffer: buffer.buffer_arg(),
                offset: level.offset as u32,
                count: level.count as u32,
                mode,
            },
        );
    }
    for level in hierarchy.offset_levels().iter().rev() {
        dispatch(
            device,
            carry_block_totals,
            Tiling::over(level.count, device.workgroup()),
            BlockOffsetInputLaunch {
                buffer: buffer.buffer_arg(),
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
            let device = crate::testing::device(workgroup)?;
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
                    dispatch(
                        &device,
                        accumulate_blocks,
                        Tiling::over(count, workgroup),
                        BlockScanInputLaunch {
                            buffer: buffer.buffer_arg(),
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

    #[test]
    fn flat_prefix_sums_match_every_hierarchy_level_on_gpu() -> Result<()> {
        for workgroup in [32, 64, 256] {
            let device = crate::testing::device(workgroup)?;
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
            let device = crate::testing::device(workgroup)?;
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
pub fn scan_minimum(value: u32, #[comptime] mode: ScanMode, members: &Members) -> u32 {
    match mode {
        ScanMode::Shared => reduce::<u32>(value, comptime!(Reduction::Minimum), members),
        ScanMode::Plane => {
            let hardware = comptime::hardware_properties().comptime();
            let width = match comptime!(scan_planes(PlaneSizes {
                min: hardware.plane_size_min,
                max: hardware.plane_size_max,
            })) {
                PlaneWidth::Fixed(width) => u32::new(comptime!(i64::from(width))),
                PlaneWidth::Varying => PLANE_DIM,
            };
            let mut least = plane_min(value);
            if members.width > width {
                let mut planes = workgroup::WorkgroupTree::planes::<u32>();
                if UNIT_POS_PLANE == 0 {
                    planes[PLANE_POS as usize] = least;
                }
                sync_cube();
                for index in 0..ceildiv(members.width, width) {
                    least = min(least, planes[index as usize]);
                }
                sync_cube();
            }
            least
        }
    }
}

#[cube]
pub fn scan_prefix(value: u32, #[comptime] mode: ScanMode, members: &Members) -> PrefixSum<u32> {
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
