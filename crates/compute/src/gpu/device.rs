use super::buffer::{DType, Shape};
use super::{
    capabilities::{Backend, Capabilities},
    clear::{ClearScope, fill_words},
    ledger::{Scope, Transfer},
    memory::MemoryBudget,
    profiling::LaunchMeter,
    shelf::{SHELVED_BYTES, Shelf, Sweep},
    sightings::Sightings,
};
use crate::GpuBuffer;
use crate::{
    storage::layout::WORD_BYTES,
    system::{Launchers, word_count},
};
use anyhow::{Context, Result, anyhow};
use cubecl::wgpu::{WgpuSetup, wgpu};
use cubecl::{client::Client, server::Handle};
use std::{
    ops::Range,
    pin::Pin,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

pub const MAX_WORKGROUP_SIZE: u32 = 256;
const WORKGROUP_SIZES: [u32; 4] = [32, 64, 128, MAX_WORKGROUP_SIZE];
const USUAL_CORES: u32 = 16;
const DEDICATED_UPLOAD_BYTES: usize = 1024 * 1024;
const MAX_READBACK_WORDS: usize = 4 * 1024 * 1024;
const DIRECT_READBACK_WORDS: usize = 1024;
const FLAGGED_ROWS: usize = 1 << 16;

type PendingBytes =
    std::result::Result<Vec<cubecl_common::bytes::Bytes>, cubecl::server::ServerError>;

pub struct PendingRange {
    chunks: Vec<Pin<Box<dyn Future<Output = PendingBytes> + Send>>>,
    meter: LaunchMeter,
}

impl PendingRange {
    pub fn wait(self) -> Result<Vec<u32>> {
        self.chunks
            .into_iter()
            .try_fold(Vec::new(), |mut words, chunk| {
                let transfer = |bytes: &PendingBytes| Transfer::Read {
                    bytes: bytes.iter().flatten().map(|part| part.len() as u64).sum(),
                };
                let bytes = self
                    .meter
                    .transfer(transfer, || pollster::block_on(chunk))?;
                words.extend(bytes.iter().flat_map(|part| little_endian(part)));
                Ok(words)
            })
    }
}

pub struct PendingWord {
    bytes: Pin<Box<dyn Future<Output = PendingBytes> + Send>>,
    meter: LaunchMeter,
}

impl PendingWord {
    pub fn wait(self) -> Result<u32> {
        let transfer = |_: &PendingBytes| Transfer::Read {
            bytes: WORD_BYTES as u64,
        };
        let buffers = self
            .meter
            .transfer(transfer, || pollster::block_on(self.bytes))?;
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
    bytes: Arc<AtomicU64>,
}

impl ReadbackMeter {
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    pub fn carry(&self, bytes: u64) {
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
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
    pub flagged_rows: usize,
    pub row_packing: super::workload::RowPacking,
    pub(crate) launchers: Launchers,
    pub(super) shelf: Shelf,
    blank: Arc<OnceLock<GpuBuffer>>,
}
#[derive(Clone, Copy)]
pub struct WordRange<'a> {
    pub tensor: &'a GpuBuffer,
    pub start: usize,
    pub words: usize,
}

#[derive(Clone)]
pub struct Piece {
    tensor: GpuBuffer,
    start: usize,
    words: usize,
}

impl Piece {
    pub fn whole(tensor: GpuBuffer) -> Self {
        Self {
            words: word_count(&tensor),
            start: 0,
            tensor,
        }
    }

    pub fn of(tensor: &GpuBuffer, words: Range<usize>) -> Self {
        Self {
            tensor: tensor.clone(),
            start: words.start,
            words: words.len(),
        }
    }

    pub fn range(&self) -> WordRange<'_> {
        WordRange {
            tensor: &self.tensor,
            start: self.start,
            words: self.words,
        }
    }
}

impl<'a> WordRange<'a> {
    pub fn prefix(tensor: &'a GpuBuffer, words: usize) -> Self {
        Self {
            tensor,
            start: 0,
            words,
        }
    }

    fn handle(self) -> Result<Handle> {
        let handle = self.tensor.handle.clone();
        let bytes = handle.size_in_used();
        let start = self.start;
        let available = word_count(self.tensor).min(bytes as usize / WORD_BYTES);
        let end = start
            .checked_add(self.words)
            .context("readback range overflow")?;
        (end <= available)
            .then(|| {
                handle
                    .offset_start((start * WORD_BYTES) as u64)
                    .offset_end(bytes - (end * WORD_BYTES) as u64)
            })
            .with_context(|| format!("readback range {start}..{end} exceeds {available} words"))
    }
}

pub fn joined(spans: impl IntoIterator<Item = Range<usize>>, gap: usize) -> Vec<Range<usize>> {
    spans
        .into_iter()
        .fold(Vec::new(), |mut spans: Vec<Range<usize>>, next| {
            match spans.last_mut() {
                Some(last) if next.start <= last.end + gap => last.end = last.end.max(next.end),
                _ => spans.push(next),
            }
            spans
        })
}

fn little_endian(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    let (words, _) = bytes.as_chunks::<WORD_BYTES>();
    words.iter().map(|&word| u32::from_le_bytes(word))
}

const SHARED_WORKGROUP: u32 = 64;

impl Device {
    pub fn use_current_stream(&mut self) {
        unsafe {
            self.client
                .set_stream(cubecl_common::stream::StreamId::current());
        }
    }
    pub fn shared() -> Result<Self> {
        static SHARED: OnceLock<std::result::Result<Device, String>> = OnceLock::new();
        SHARED
            .get_or_init(|| Self::headless(SHARED_WORKGROUP).map_err(|error| format!("{error:#}")))
            .clone()
            .map_err(anyhow::Error::msg)
    }

    pub fn metered(mut self) -> Self {
        self.shelf.clear();
        self.shelf = Shelf::default();
        self.readbacks = ReadbackMeter::default();
        self
    }

    pub fn workgroup(&self) -> u32 {
        self.workgroup.0
    }

    pub fn for_replay(&self, width: u32) -> Result<Self> {
        Ok(Self {
            workgroup: WorkgroupSize::new(width)?,
            sightings: Sightings::default(),
            ..self.clone()
        })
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
        let memory_budget = super::memory::metal_memory(gpu);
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
        Self::portable(workgroup)
    }

    #[cfg(any(test, feature = "testing", not(target_os = "macos")))]
    pub fn portable(workgroup: u32) -> Result<Self> {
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
            .context("Integer reductions require GPU SHADER_INT64 support")?;
        let name = format!("{} / {:?}", setup.adapter.get_info().name, setup.backend);
        let memory_budget = MemoryBudget::gpu(&setup.adapter);
        let options = cubecl::wgpu::RuntimeOptions::with_tasks_max(
            std::env::var_os("CUBECL_WGPU_MAX_TASKS")
                .is_none()
                .then_some(match setup.backend {
                    wgpu::Backend::Metal => 512,
                    wgpu::Backend::Vulkan => 32,
                    _ => 128,
                }),
        )
        .map_err(|error| anyhow!("{error}"))?;
        let imported =
            cubecl::wgpu::try_init_device(setup, options).map_err(|error| anyhow!("{error}"))?;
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
            flagged_rows: FLAGGED_ROWS,
            row_packing: super::workload::RowPacking::default(),
            launchers: Launchers::default(),
            shelf: Shelf::default(),
            blank: Arc::default(),
        }
    }
    pub fn tensor(&self, words: &[u32]) -> GpuBuffer {
        let allocation = match words.len() * WORD_BYTES {
            bytes if bytes >= DEDICATED_UPLOAD_BYTES => TensorAllocation::Dedicated,
            _ => TensorAllocation::Pooled,
        };
        self.upload(words, allocation)
    }
    pub fn record_tensor<T: bytemuck::Pod>(&self, records: &[T]) -> GpuBuffer {
        match records {
            [] => self.tensor(bytemuck::cast_slice(&[T::zeroed()])),
            records => self.tensor(bytemuck::cast_slice(records)),
        }
    }
    fn upload(&self, words: &[u32], allocation: TensorAllocation) -> GpuBuffer {
        let bytes: &[u8] = bytemuck::cast_slice(words);
        let handle = self.meter.transfer(
            |_| Transfer::Write {
                bytes: bytes.len() as u64,
            },
            || match allocation {
                TensorAllocation::Dedicated => {
                    self.client.memory_dedicated_allocation(bytes, |bytes| {
                        self.client.create_from_slice(bytes)
                    })
                }
                TensorAllocation::Pooled => self.client.create_from_slice(bytes),
            },
        );
        self.contiguous([words.len()], handle, DType::U32)
    }

    pub(super) fn contiguous(
        &self,
        shape: impl Into<Shape>,
        handle: Handle,
        dtype: DType,
    ) -> GpuBuffer {
        GpuBuffer::new_contiguous(self.client.clone(), shape.into(), handle, dtype)
    }

    pub fn empty(&self, words: usize) -> GpuBuffer {
        let handle = match words * WORD_BYTES {
            bytes if bytes >= SHELVED_BYTES => self.shelf.take(&self.client, bytes),
            bytes => self.client.empty(bytes),
        };
        self.contiguous([words], handle, DType::U32)
    }
    pub fn blank(&self) -> GpuBuffer {
        self.blank.get_or_init(|| self.empty(1)).clone()
    }
    pub fn read(&self, tensor: &GpuBuffer) -> Result<Vec<u32>> {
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
            .map(WordRange::handle)
            .collect::<Result<Vec<_>>>()?;
        let data = match handles.is_empty() {
            true => Vec::new(),
            false => self.meter.transfer(
                |read: &PendingBytes| {
                    let read = read.iter().flatten();
                    Transfer::Read {
                        bytes: read.map(|bytes| bytes.len() as u64).sum(),
                    }
                },
                || self.client.read(handles),
            )?,
        };
        self.readbacks
            .carry(data.iter().map(|bytes| bytes.len() as u64).sum());
        Ok(data
            .iter()
            .map(|bytes| little_endian(bytes).collect())
            .collect())
    }
    pub fn read_pieces<'a>(
        &self,
        pieces: impl IntoIterator<Item = &'a Piece>,
    ) -> Result<Vec<Vec<u32>>> {
        let pieces = pieces.into_iter().collect::<Vec<_>>();
        match pieces.iter().map(|piece| piece.words).sum::<usize>() {
            0..=MAX_READBACK_WORDS => {
                let filled = pieces.iter().filter(|piece| piece.words > 0);
                let mut read = self
                    .read_batch(filled.map(|piece| piece.range()))?
                    .into_iter();
                Ok(pieces
                    .iter()
                    .filter_map(|piece| match piece.words {
                        0 => Some(Vec::new()),
                        _ => read.next(),
                    })
                    .collect())
            }
            _ => pieces
                .iter()
                .map(|piece| self.read_range(&piece.tensor, piece.start, piece.words))
                .collect(),
        }
    }

    pub fn read_range(&self, tensor: &GpuBuffer, start: usize, length: usize) -> Result<Vec<u32>> {
        let range = |start, words| WordRange {
            tensor,
            start,
            words,
        };
        range(start, length).handle()?;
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
            let handle = range(start + base, span).handle()?;
            let bytes = self.meter.transfer(
                |_| Transfer::Read {
                    bytes: (span * WORD_BYTES) as u64,
                },
                || self.client.read_one(handle),
            )?;
            self.readbacks.carry(bytes.len() as u64);
            words.extend(little_endian(&bytes).skip(offset - base));
        }
        Ok(words)
    }

    pub fn read_counted(
        &self,
        tensor: &GpuBuffer,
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

    pub fn request_range(
        &self,
        tensor: &GpuBuffer,
        start: usize,
        words: usize,
    ) -> Result<PendingRange> {
        WordRange {
            tensor,
            start,
            words,
        }
        .handle()?;
        let mut requested = PendingRange {
            chunks: Vec::new(),
            meter: self.meter.clone(),
        };
        for offset in (0..words).step_by(MAX_READBACK_WORDS) {
            let range = WordRange {
                tensor,
                start: start + offset,
                words: (words - offset).min(MAX_READBACK_WORDS),
            };
            let handle = range.handle()?;
            requested
                .chunks
                .push(Box::pin(self.client.read_async(vec![handle])));
            self.readbacks.carry((range.words * WORD_BYTES) as u64);
        }
        Ok(requested)
    }

    pub fn request_word(&self, tensor: &GpuBuffer, word: usize) -> PendingWord {
        let size = tensor.handle.size_in_used();
        let handle = tensor
            .handle
            .clone()
            .offset_start((word * WORD_BYTES) as u64)
            .offset_end(size - ((word + 1) * WORD_BYTES) as u64);
        self.readbacks.carry(WORD_BYTES as u64);
        PendingWord {
            bytes: Box::pin(self.client.read_async(vec![handle])),
            meter: self.meter.clone(),
        }
    }

    pub fn write(&self, tensor: &GpuBuffer, words: &[u32]) {
        self.write_range(tensor, 0, words.to_vec());
    }

    pub fn write_range(&self, tensor: &GpuBuffer, start: usize, words: Vec<u32>) {
        let end = start + words.len();
        assert!(
            end <= word_count(tensor) && (end * WORD_BYTES) as u64 <= tensor.handle.size_in_used(),
            "write exceeds GPU tensor bounds"
        );
        let handle = tensor.handle.clone();
        self.meter.transfer(
            |()| Transfer::Write {
                bytes: ((end - start) * WORD_BYTES) as u64,
            },
            || {
                self.client.write(
                    &handle.offset_start((start * WORD_BYTES) as u64),
                    cubecl_common::bytes::Bytes::from_elems(words),
                );
            },
        );
    }

    pub fn within<T>(
        &self,
        scope: Scope,
        name: impl FnOnce() -> String,
        work: impl FnOnce() -> T,
    ) -> T {
        self.meter.within(scope, name, work)
    }

    pub fn cores(&self) -> usize {
        self.client
            .properties()
            .hardware
            .num_streaming_multiprocessors
            .unwrap_or(USUAL_CORES) as usize
    }

    pub fn flush(&self) -> Result<()> {
        bad_econ_timing::Log::queue(bad_econ_timing::QueueOperation::Flush, || {
            self.client.flush().map_err(Into::into)
        })
    }
    pub fn sync(&self) -> Result<()> {
        self.meter
            .transfer(
                |_| Transfer::Sync,
                || pollster::block_on(self.client.sync()),
            )
            .map_err(Into::into)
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
            self.release_memory()?;
            Ok(self.memory_usage())
        }
    }

    pub fn release_memory(&self) -> Result<()> {
        self.sync()?;
        self.shelf.clear();
        self.client.memory_cleanup()?;
        Ok(())
    }

    pub fn return_idle_memory(&self) -> Result<()> {
        match self.shelf.sweep() {
            Sweep::Nothing => (),
            Sweep::Removed => self.client.memory_cleanup()?,
        }
        Ok(())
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

    pub fn clear_outside(&self, tensor: &GpuBuffer, spared: Range<usize>) {
        fill_words(self, tensor, ClearScope::Outside(spared), 0);
    }

    pub fn clear(&self, tensor: &GpuBuffer) {
        self.fill(tensor, 0);
    }

    pub fn fill(&self, tensor: &GpuBuffer, value: u32) {
        fill_words(self, tensor, ClearScope::Everything, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn a_reused_buffer_keeps_its_own_length_and_clears_what_was_there_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        let words = SHELVED_BYTES / WORD_BYTES + 4;
        let stale = device.empty(words + 4);
        device.write(&stale, &vec![u32::MAX; words + 4]);
        device.sync()?;
        let before = device.memory_usage().reserved_bytes;
        drop(stale);
        let target = device.empty(words);
        device.sync()?;
        assert_eq!(target.handle.size_in_used(), (words * WORD_BYTES) as u64);
        assert_eq!(device.memory_usage().reserved_bytes, before);
        device.clear(&target);
        assert_eq!(device.read(&target)?, vec![0; words]);
        Ok(())
    }
}
