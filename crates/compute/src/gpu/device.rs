use super::{
    capabilities::{Backend, Capabilities},
    clear::{ClearScope, fill_words},
    memory::MemoryBudget,
    profiling::LaunchMeter,
    sightings::Sightings,
};
use crate::{
    storage::layout::WORD_BYTES,
    system::{Launchers, word_count},
};
use anyhow::{Context, Result, anyhow};
use burn::tensor::{DType, Shape};
use burn_wgpu::{CubeTensor, WgpuSetup, wgpu};
use cubecl::{client::Client, server::Handle};
use std::{
    ops::Range,
    pin::Pin,
    sync::{Arc, OnceLock},
};

pub const MAX_WORKGROUP_SIZE: u32 = 256;
const WORKGROUP_SIZES: [u32; 4] = [32, 64, 128, MAX_WORKGROUP_SIZE];
const DEDICATED_UPLOAD_BYTES: usize = 1024 * 1024;
const DEDICATED_SCRATCH_BYTES: usize = 32 * 1024 * 1024;
const STATE_BUFFER_BYTES: usize = 16 * 1024 * 1024;
const MAX_READBACK_WORDS: usize = 4 * 1024 * 1024;
const DIRECT_READBACK_WORDS: usize = 1024;

type PendingBytes = std::result::Result<Vec<burn::tensor::Bytes>, cubecl::server::ServerError>;

pub struct PendingWord {
    bytes: Pin<Box<dyn Future<Output = PendingBytes> + Send>>,
}

impl PendingWord {
    pub fn wait(self) -> Result<u32> {
        let buffers = pollster::block_on(self.bytes)?;
        buffers
            .first()
            .and_then(|bytes| bytes.first_chunk::<WORD_BYTES>())
            .map(|&word| u32::from_le_bytes(word))
            .context("the requested word was not returned")
    }
}

#[derive(Clone, Copy)]
struct WorkgroupSize(u32);

impl WorkgroupSize {
    fn new(size: u32) -> Result<Self> {
        WORKGROUP_SIZES
            .contains(&size)
            .then_some(Self(size))
            .with_context(|| format!("workgroup must be one of {WORKGROUP_SIZES:?}"))
    }
}

enum TensorAllocation {
    Pooled,
    Dedicated,
}

#[cfg(test)]
pub const TEST_WORKGROUP: u32 = 64;

#[derive(Clone, Debug, Default)]
pub struct ReadbackMeter {
    bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl ReadbackMeter {
    fn record(&self, bytes: usize) {
        self.carry(bytes as u64);
    }

    pub fn bytes(&self) -> u64 {
        self.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn carry(&self, bytes: u64) {
        self.bytes
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub struct Device {
    pub client: Client,
    pub cube: cubecl::Device,
    pub name: String,
    workgroup: WorkgroupSize,
    pub memory_budget: MemoryBudget,
    pub capabilities: Capabilities,
    pub readbacks: ReadbackMeter,
    pub meter: LaunchMeter,
    pub sightings: Sightings,
    pub(crate) launchers: Launchers,
    blank: Arc<OnceLock<CubeTensor>>,
}
#[derive(Clone, Copy)]
pub struct WordRange<'a> {
    pub tensor: &'a CubeTensor,
    pub start: usize,
    pub words: usize,
}

impl<'a> WordRange<'a> {
    pub fn prefix(tensor: &'a CubeTensor, words: usize) -> Self {
        Self {
            tensor,
            start: 0,
            words,
        }
    }
}

pub fn joined(mut spans: Vec<Range<usize>>, next: Range<usize>) -> Vec<Range<usize>> {
    match spans.last_mut() {
        Some(last) if next.start <= last.end => last.end = last.end.max(next.end),
        _ => spans.push(next),
    }
    spans
}

const SHARED_WORKGROUP: u32 = 64;

impl Device {
    pub fn shared() -> Result<Self> {
        static SHARED: std::sync::OnceLock<std::result::Result<Device, String>> =
            std::sync::OnceLock::new();
        SHARED
            .get_or_init(|| Self::headless(SHARED_WORKGROUP).map_err(|error| format!("{error:#}")))
            .clone()
            .map_err(anyhow::Error::msg)
    }

    pub fn metered(mut self) -> Self {
        self.readbacks = ReadbackMeter::default();
        self
    }

    pub fn workgroup(&self) -> u32 {
        self.workgroup.0
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn set_workgroup(&mut self, size: u32) -> Result<()> {
        self.workgroup = WorkgroupSize::new(size)?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    pub fn headless(workgroup: u32) -> Result<Self> {
        use cubecl::metal::{MetalDevice, device::all_devices};
        use objc2_metal::{MTLDevice, MTLGPUFamily};

        let workgroup = WorkgroupSize::new(workgroup)?;
        let devices = all_devices();
        let discrete = devices
            .iter()
            .filter(|gpu| !gpu.hasUnifiedMemory())
            .enumerate()
            .map(|(index, gpu)| (gpu, MetalDevice::DiscreteGpu(index)));
        let integrated = devices
            .iter()
            .filter(|gpu| gpu.hasUnifiedMemory())
            .enumerate()
            .map(|(index, gpu)| (gpu, MetalDevice::IntegratedGpu(index)));
        let (gpu, kind) = discrete
            .chain(integrated)
            .find(|(gpu, _)| gpu.supportsFamily(MTLGPUFamily::Metal3))
            .context("no GPU supporting Metal 3")?;
        let cube = cubecl::Device::metal(kind)?;
        let memory_budget = MemoryBudget::Reported {
            available_bytes: super::memory::metal_available_memory(gpu),
        };
        Ok(Self::gpu(
            cube,
            Backend::Metal,
            gpu.name().to_string(),
            workgroup,
            memory_budget,
        ))
    }

    #[cfg(not(target_os = "macos"))]
    pub fn headless(workgroup: u32) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no GPU adapter")?;
        let info = adapter.get_info();
        let native = match info.backend {
            #[cfg(any(
                windows,
                target_os = "linux",
                target_os = "android",
                target_os = "freebsd"
            ))]
            wgpu::Backend::Vulkan => {
                pollster::block_on(cubecl::wgpu::vulkan::try_request_vulkan_device(&adapter))
                    .map_err(|error| anyhow!("{error}"))?
            }
            _ => None,
        };
        let (device, queue) = match native {
            Some(native) => native,
            None => {
                let descriptor = wgpu::DeviceDescriptor {
                    label: Some("bad-econ simulation"),
                    required_limits: adapter.limits(),
                    required_features: adapter.features()
                        & (wgpu::Features::TIMESTAMP_QUERY
                            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                            | wgpu::Features::SHADER_INT64
                            | wgpu::Features::SUBGROUP),
                    ..Default::default()
                };
                pollster::block_on(adapter.request_device(&descriptor))?
            }
        };
        Self::import(
            WgpuSetup {
                instance,
                adapter,
                device,
                queue,
                backend: info.backend,
            },
            workgroup,
        )
    }
    pub fn import(setup: WgpuSetup, workgroup: u32) -> Result<Self> {
        let workgroup = WorkgroupSize::new(workgroup)?;
        setup
            .device
            .features()
            .contains(wgpu::Features::SHADER_INT64)
            .then_some(())
            .context("CubeK integer reductions require GPU SHADER_INT64 support")?;
        let name = format!("{} / {:?}", setup.adapter.get_info().name, setup.backend);
        let memory_budget = MemoryBudget::gpu(&setup.adapter);
        let options = burn_wgpu::RuntimeOptions::with_tasks_max(
            std::env::var_os("CUBECL_WGPU_MAX_TASKS")
                .is_none()
                .then_some(match setup.backend {
                    wgpu::Backend::Metal => 512,
                    _ => 128,
                }),
        )
        .map_err(|error| anyhow!("{error}"))?;
        let imported =
            burn_wgpu::try_init_device(setup, options).map_err(|error| anyhow!("{error}"))?;
        Ok(Self::gpu(
            cubecl::Device::Wgpu(imported),
            Backend::Wgpu,
            name,
            workgroup,
            memory_budget,
        ))
    }

    fn gpu(
        cube: cubecl::Device,
        backend: Backend,
        name: String,
        workgroup: WorkgroupSize,
        memory_budget: MemoryBudget,
    ) -> Self {
        let client = cube.client();
        let name = format!("{name} / {}", client.name());
        Self {
            capabilities: Capabilities::new(backend, &client),
            client,
            cube,
            name,
            workgroup,
            memory_budget,
            readbacks: ReadbackMeter::default(),
            meter: LaunchMeter::default(),
            sightings: Sightings::default(),
            launchers: Launchers::default(),
            blank: Arc::default(),
        }
    }
    pub fn tensor(&self, words: &[u32]) -> CubeTensor {
        let allocation = match words.len() * WORD_BYTES {
            bytes if bytes >= DEDICATED_UPLOAD_BYTES => TensorAllocation::Dedicated,
            _ => TensorAllocation::Pooled,
        };
        self.upload(words, allocation)
    }
    pub fn record_tensor<T: bytemuck::Pod>(&self, records: &[T]) -> CubeTensor {
        match records {
            [] => self.tensor(bytemuck::cast_slice(&[T::zeroed()])),
            records => self.tensor(bytemuck::cast_slice(records)),
        }
    }
    pub(crate) fn dedicated_tensor(&self, words: &[u32]) -> CubeTensor {
        self.upload(words, TensorAllocation::Dedicated)
    }
    fn upload(&self, words: &[u32], allocation: TensorAllocation) -> CubeTensor {
        let bytes: &[u8] = bytemuck::cast_slice(words);
        let handle = match allocation {
            TensorAllocation::Dedicated => self
                .client
                .memory_dedicated_allocation(bytes, |bytes| self.client.create_from_slice(bytes)),
            TensorAllocation::Pooled => self.client.create_from_slice(bytes),
        };
        self.contiguous([words.len()], handle, DType::U32)
    }

    pub(super) fn contiguous(
        &self,
        shape: impl Into<Shape>,
        handle: Handle,
        dtype: DType,
    ) -> CubeTensor {
        CubeTensor::new_contiguous(
            self.client.clone(),
            self.cube.clone(),
            shape.into(),
            handle,
            dtype,
        )
    }

    pub fn empty(&self, words: usize) -> CubeTensor {
        let handle = match words * WORD_BYTES {
            bytes if bytes >= DEDICATED_SCRATCH_BYTES => self
                .client
                .memory_dedicated_allocation(bytes, |bytes| self.client.empty(bytes)),
            bytes => self.client.empty(bytes),
        };
        self.contiguous([words], handle, DType::U32)
    }
    pub fn blank(&self) -> CubeTensor {
        self.blank.get_or_init(|| self.empty(1)).clone()
    }
    pub fn state_buffer(&self, words: usize) -> CubeTensor {
        match words * WORD_BYTES {
            bytes if (STATE_BUFFER_BYTES..256 * 1024 * 1024).contains(&bytes) => {
                let granularity = (bytes / 16).next_power_of_two().max(STATE_BUFFER_BYTES);
                let memory = &self.client.properties().memory;
                let limit = memory.max_page_size / memory.alignment * memory.alignment;
                let capacity = bytes
                    .next_multiple_of(granularity)
                    .min(limit as usize)
                    .max(bytes);
                let handle = self
                    .client
                    .memory_persistent_allocation(capacity, |capacity| self.client.empty(capacity))
                    .offset_end((capacity - bytes) as u64);
                self.contiguous([words], handle, DType::U32)
            }
            _ => self.empty(words),
        }
    }
    pub fn read(&self, tensor: &CubeTensor) -> Result<Vec<u32>> {
        self.read_range(tensor, 0, word_count(tensor))
    }
    pub fn read_ranges<const N: usize>(&self, ranges: [WordRange<'_>; N]) -> Result<[Vec<u32>; N]> {
        self.read_batch(ranges)?
            .try_into()
            .map_err(|_| anyhow!("incomplete GPU readback"))
    }

    pub fn read_batch<'a>(
        &self,
        ranges: impl IntoIterator<Item = WordRange<'a>>,
    ) -> Result<Vec<Vec<u32>>> {
        let handles = ranges
            .into_iter()
            .map(
                |WordRange {
                     tensor,
                     start,
                     words,
                 }| {
                    let handle = tensor.handle.clone();
                    let bytes = handle.size_in_used();
                    let available = word_count(tensor).min(bytes as usize / WORD_BYTES);
                    let end = start
                        .checked_add(words)
                        .context("readback range overflow")?;
                    (end <= available)
                        .then(|| {
                            handle
                                .offset_start((start * WORD_BYTES) as u64)
                                .offset_end(bytes - (end * WORD_BYTES) as u64)
                        })
                        .with_context(|| {
                            format!("readback range {start}..{end} exceeds {available} words")
                        })
                },
            )
            .collect::<Result<Vec<_>>>()?;
        let data = match handles.is_empty() {
            true => Vec::new(),
            false => self.client.read(handles)?,
        };
        self.readbacks
            .record(data.iter().map(|bytes| bytes.len()).sum::<usize>());
        Ok(data
            .into_iter()
            .map(|bytes| {
                bytes
                    .chunks_exact(WORD_BYTES)
                    .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
                    .collect()
            })
            .collect())
    }
    pub fn read_pieces(&self, pieces: &[WordRange<'_>]) -> Result<Vec<Vec<u32>>> {
        match pieces.iter().map(|piece| piece.words).sum::<usize>() {
            0..=MAX_READBACK_WORDS => self.read_batch(pieces.iter().copied()),
            _ => pieces
                .iter()
                .map(|piece| self.read_range(piece.tensor, piece.start, piece.words))
                .collect(),
        }
    }

    pub fn read_range(&self, tensor: &CubeTensor, start: usize, length: usize) -> Result<Vec<u32>> {
        let handle = &tensor.handle;
        let size = handle.size_in_used();
        let available = word_count(tensor).min(size as usize / WORD_BYTES);
        let end = start
            .checked_add(length)
            .context("readback range overflow")?;
        (end <= available)
            .then_some(())
            .with_context(|| format!("readback range {start}..{end} exceeds {available} words"))?;
        let chunk = match (self.capabilities.backend, length) {
            (Backend::Metal, _) => length.clamp(1, MAX_READBACK_WORDS),
            (_, length) if length <= DIRECT_READBACK_WORDS => length.max(1),
            _ => (1usize << length.ilog2()).min(MAX_READBACK_WORDS),
        };
        let mut words = Vec::with_capacity(length);
        for offset in (0..length).step_by(chunk) {
            let (base, span) = match self.capabilities.backend {
                Backend::Metal => (offset, chunk.min(length - offset)),
                _ => (offset.min(length - chunk), chunk),
            };
            let handle = handle
                .clone()
                .offset_start(((start + base) * WORD_BYTES) as u64)
                .offset_end(size - ((start + base + span) * WORD_BYTES) as u64);
            let bytes = self.client.read_one(handle)?;
            self.readbacks.record(bytes.len());
            words.extend(
                bytes
                    .chunks_exact(WORD_BYTES)
                    .skip(offset - base)
                    .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("one word"))),
            );
        }
        Ok(words)
    }

    pub fn read_counted(
        &self,
        tensor: &CubeTensor,
        width: usize,
        expected: usize,
    ) -> Result<Vec<u32>> {
        let available = word_count(tensor).saturating_sub(1);
        let opening = self.read_range(tensor, 0, 1 + (expected * width).min(available))?;
        let words = opening[0] as usize * width;
        let remaining = words.saturating_sub(opening.len() - 1);
        let remainder = self.read_range(tensor, opening.len(), remaining)?;
        Ok(opening
            .into_iter()
            .skip(1)
            .chain(remainder)
            .take(words)
            .collect())
    }

    pub fn request_word(&self, tensor: &CubeTensor, word: usize) -> PendingWord {
        let size = tensor.handle.size_in_used();
        let handle = tensor
            .handle
            .clone()
            .offset_start((word * WORD_BYTES) as u64)
            .offset_end(size - ((word + 1) * WORD_BYTES) as u64);
        self.readbacks.record(WORD_BYTES);
        PendingWord {
            bytes: Box::pin(self.client.read_async(vec![handle])),
        }
    }

    pub fn write(&self, tensor: &CubeTensor, words: &[u32]) {
        assert!(
            words.len() <= word_count(tensor)
                && size_of_val(words) as u64 <= tensor.handle.size_in_used(),
            "write exceeds GPU tensor bounds"
        );
        let bytes = burn::tensor::Bytes::from_elems(words.to_vec());
        self.client.write(&tensor.handle, bytes);
    }
    pub fn flush(&self) -> Result<()> {
        self.client.flush().map_err(Into::into)
    }
    pub fn sync(&self) -> Result<()> {
        pollster::block_on(self.client.sync()).map_err(Into::into)
    }
    pub fn memory_usage(&self) -> cubecl::MemoryUsage {
        self.client
            .memory_report(cubecl::MemoryScope::Device)
            .usage()
    }

    pub fn reclaim_memory(&self, additional_bytes: u64) -> Result<cubecl::MemoryUsage> {
        let usage = self.memory_usage();
        if usage.reserved_bytes.saturating_add(additional_bytes) <= self.memory_budget.bytes() {
            Ok(usage)
        } else {
            self.sync()?;
            self.client.memory_cleanup()?;
            Ok(self.memory_usage())
        }
    }
    pub fn admit(
        &self,
        purpose: impl std::fmt::Display,
        bytes: u64,
    ) -> Result<cubecl::MemoryUsage> {
        let usage = self.reclaim_memory(bytes)?;
        self.memory_budget.admit_usage(purpose, &usage, bytes)?;
        Ok(usage)
    }

    pub fn headroom(&self, bytes: u64) -> Result<u64> {
        let reserved = self.reclaim_memory(bytes)?.reserved_bytes;
        Ok(self
            .memory_budget
            .bytes()
            .saturating_sub(reserved.saturating_add(bytes)))
    }

    pub fn has_room(&self, bytes: u64) -> bool {
        self.memory_usage().reserved_bytes.saturating_add(bytes) <= self.memory_budget.bytes()
    }

    pub fn clear_outside(&self, tensor: &CubeTensor, spared: Range<usize>) {
        fill_words(self, tensor, ClearScope::Outside(spared), 0);
    }

    pub fn clear(&self, tensor: &CubeTensor) {
        self.fill(tensor, 0);
    }

    pub fn fill(&self, tensor: &CubeTensor, value: u32) {
        fill_words(self, tensor, ClearScope::Everything, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        storage::tiles::Words,
        system,
        system::{AsBufferArg, Config, Members, Tiling, dispatch},
    };
    use cubecl::prelude::*;

    #[test]
    fn readback_checks_word_ranges_before_slicing_gpu_buffers() -> Result<()> {
        let device = crate::testing::device(64)?;
        let buffer = device.tensor(&[10, 20, 30]);
        let matrix = super::super::floats::reshape(&buffer, [1, 3]);
        assert_eq!(device.read(&matrix)?, [10, 20, 30]);
        assert_eq!(device.read_range(&buffer, 1, 2)?, [20, 30]);
        let empty = super::super::floats::empty(&device, [2, 0]);
        assert!(device.read(&empty)?.is_empty());
        assert!(device.read_range(&empty, 0, 1).is_err());
        assert!(device.read_range(&buffer, 3, 0)?.is_empty());
        assert!(device.read_range(&buffer, 2, 2).is_err());
        assert!(device.read_range(&buffer, usize::MAX, 1).is_err());
        Ok(())
    }

    #[test]
    fn readback_meter_counts_the_overlapping_last_chunk_on_gpu() -> Result<()> {
        let mut device = crate::testing::device(64)?.metered();
        device.capabilities.backend = Backend::Wgpu;
        let words =
            (0..(DIRECT_READBACK_WORDS + DIRECT_READBACK_WORDS / 2) as u32).collect::<Vec<_>>();
        let buffer = device.tensor(&words);
        assert_eq!(device.read_range(&buffer, 0, words.len())?, words);
        assert_eq!(
            device.readbacks.bytes(),
            (2 * DIRECT_READBACK_WORDS * WORD_BYTES) as u64
        );
        Ok(())
    }

    #[test]
    fn reusable_state_buffers_preserve_logical_bounds_and_clear_stale_snapshots() -> Result<()> {
        let device = crate::testing::device(64)?;
        let words = STATE_BUFFER_BYTES / WORD_BYTES + 4;
        let stale = device.state_buffer(words + 4);
        device.write(&stale, &vec![u32::MAX; words + 4]);
        device.sync()?;
        let reserved = || {
            device
                .client
                .memory_report(cubecl::MemoryScope::Device)
                .streams
                .iter()
                .map(|stream| stream.pools.persistent.usage.reserved_bytes)
                .sum::<u64>()
        };
        let before = reserved();
        drop(stale);
        let target = device.state_buffer(words);
        device.sync()?;
        assert_eq!(target.handle.size_in_used(), (words * WORD_BYTES) as u64);
        assert_eq!(reserved(), before);
        let values = vec![0; words];
        let source = device.tensor(&values);
        let snapshot = crate::gpu::snapshot::SnapshotCopy::new(&device, words);
        snapshot.save(&device, &source, &target);
        assert_eq!(device.read(&target)?, values);
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct ProbeInput {
        buffer: Words,
        positions: Words,
        count: u32,
        seed: u32,
    }

    #[system(threads)]
    fn buffer_probes(input: Config<ProbeInput>, members: Members) {
        let mut input = input.value;
        if members.item < input.count {
            let position = input.positions.get(members.item);
            input.buffer.set(position, position ^ input.seed);
        }
    }

    #[test]
    #[ignore = "allocates the reported 3.46 GB buffer; requires sufficient GPU memory"]
    fn gpu_buffer_larger_than_two_gib_preserves_distant_writes() -> Result<()> {
        let device = crate::testing::device(64)?;
        let words = 3_458_240_000 / size_of::<u32>();
        let boundary = (1usize << 31) / size_of::<u32>();
        let positions =
            [0, boundary - 1, boundary, boundary + 1, words - 1].map(|position| position as u32);
        eprintln!("{}: {} bytes", device.name, words * size_of::<u32>());
        assert!(device.memory_budget.bytes() >= (words * size_of::<u32>()) as u64);
        let buffer = device.empty(words);
        let probes = device.tensor(&positions);
        for seed in [0x923a5ce1, 0x6dc5a31e] {
            dispatch(
                &device,
                buffer_probes,
                Tiling::items(positions.len()),
                ProbeInputLaunch {
                    buffer: buffer.buffer_arg(),
                    positions: probes.buffer_arg(),
                    count: positions.len() as u32,
                    seed,
                },
            );
            for position in positions {
                assert_eq!(
                    device.read_range(&buffer, position as usize, 1)?,
                    vec![position ^ seed],
                    "word {position}"
                );
            }
        }
        Ok(())
    }
}
