mod probes;
use probes::Recording;
#[cfg(target_os = "macos")]
mod metal;
mod portable;
use crate::{kernel::KernelLayout, system::StageKey};
use anyhow::Result;
use bad_econ_shader::Metal;
use bad_econ_timing::{Clock, Detail, DeviceSpan, Log, Moment, Plan, QueueOperation, Ran, Tag};
#[cfg(target_os = "macos")]
pub use metal::MetalBuffer;
pub use portable::WgpuSetup;
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
pub use wgpu::Buffer as PortableBuffer;

#[derive(Clone, Copy, Default)]
pub struct Hardware {
    pub max_bindings: u32,
    pub plane_size_min: u32,
    pub plane_size_max: u32,
    pub num_streaming_multiprocessors: Option<u32>,
    pub max_shared_memory_size: usize,
}
#[derive(Clone, Copy, Default)]
pub struct Memory {
    pub max_page_size: u64,
}
#[derive(Clone, Copy, Default)]
pub struct Properties {
    pub hardware: Hardware,
    pub memory: Memory,
    pub subgroups: bool,
    pub portable: bool,
}
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct MemoryUsage {
    pub in_use_bytes: u64,
    pub reserved_bytes: u64,
}
pub enum MemoryScope {
    Device,
}
impl MemoryUsage {
    pub fn usage(self) -> Self {
        self
    }
}

#[derive(Clone, Debug)]
pub enum Grid {
    Static(u32, u32, u32),
    Dynamic(Handle),
}
impl Grid {
    pub fn over(groups: usize) -> Self {
        let mut x = groups.max(1);
        let mut y = 1;
        while x > 65535 {
            y *= 2;
            x = x.div_ceil(2);
        }
        Self::Static(x as u32, y, 1)
    }
}

enum Storage {
    Portable(wgpu::Buffer),
    #[cfg(target_os = "macos")]
    Metal(MetalBuffer),
}
struct Allocation {
    storage: Storage,
    bytes: u64,
    total: Arc<AtomicU64>,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
#[derive(Clone)]
pub struct Handle {
    allocation: Arc<Allocation>,
    pub id: u64,
    pub(crate) size: u64,
    pub(crate) offset_start: Option<u64>,
    pub(crate) offset_end: Option<u64>,
}
pub struct View<'a, T> {
    pub buffer: &'a T,
    pub range: Range<u64>,
}
impl<T> View<'_, T> {
    pub fn resource(&self) -> &Self {
        self
    }
    pub fn size(&self) -> u64 {
        self.range.end - self.range.start
    }
}
impl std::fmt::Debug for Handle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handle")
            .field("id", &self.id)
            .field("range", &self.range())
            .finish()
    }
}
static NEXT: AtomicU64 = AtomicU64::new(1);
impl Handle {
    fn new(storage: Storage, bytes: u64, total: Arc<AtomicU64>) -> Self {
        total.fetch_add(bytes, Ordering::Relaxed);
        Handle {
            allocation: Arc::new(Allocation {
                storage,
                total,
                bytes,
            }),
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            size: bytes,
            offset_start: None,
            offset_end: None,
        }
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    pub fn size_in_used(&self) -> u64 {
        self.range().end - self.range().start
    }
    pub fn range(&self) -> Range<u64> {
        self.offset_start.unwrap_or(0)..self.size - self.offset_end.unwrap_or(0)
    }
    pub fn offset_start(mut self, n: u64) -> Self {
        assert!(n <= self.size_in_used());
        self.offset_start = Some(self.range().start + n);
        self
    }
    pub fn offset_end(mut self, n: u64) -> Self {
        assert!(n <= self.size_in_used());
        self.offset_end = Some(self.offset_end.unwrap_or(0) + n);
        self
    }
    pub fn can_mut(&self) -> bool {
        Arc::strong_count(&self.allocation) == 1
    }
    pub fn recycled(mut self) -> Self {
        assert!(self.can_mut());
        self.id = NEXT.fetch_add(1, Ordering::Relaxed);
        self
    }
    pub fn wgpu(&self) -> Result<View<'_, PortableBuffer>> {
        match &self.allocation.storage {
            Storage::Portable(buffer) => Ok(View {
                buffer,
                range: self.range(),
            }),
            #[cfg(target_os = "macos")]
            _ => Err(anyhow::anyhow!("expected a wgpu buffer")),
        }
    }
    #[cfg(target_os = "macos")]
    pub fn metal(&self) -> Result<View<'_, MetalBuffer>> {
        match &self.allocation.storage {
            Storage::Metal(buffer) => Ok(View {
                buffer,
                range: self.range(),
            }),
            _ => Err(anyhow::anyhow!("expected a Metal buffer")),
        }
    }
}
pub(crate) enum Readback {
    Portable(portable::Download),
    #[cfg(target_os = "macos")]
    Metal(metal::Download),
}
impl Readback {
    pub(crate) fn wait(self) -> Result<Vec<u8>> {
        match self {
            Self::Portable(read) => read.wait(),
            #[cfg(target_os = "macos")]
            Self::Metal(read) => read.wait(),
        }
    }
}
enum Api {
    Portable(WgpuSetup),
    #[cfg(target_os = "macos")]
    Metal(metal::Queue),
}
enum Pipeline {
    Refused(String),
    Portable(wgpu::ComputePipeline),
    #[cfg(target_os = "macos")]
    Metal(metal::Pipeline),
}
struct State {
    api: Api,
    properties: Properties,
    total: Arc<AtomicU64>,
    error: Mutex<Option<String>>,
    pipelines: Mutex<HashMap<Key, Arc<Pipeline>>>,
}
#[derive(Hash, Eq, PartialEq)]
enum Key {
    General(StageKey, KernelLayout, u32, Recording),
    Metal {
        id: [u8; 32],
        width: u32,
        buffers: usize,
        words: usize,
        recording: Recording,
    },
}
#[derive(Clone)]
pub struct Client(Arc<State>);
static COMPILED: AtomicU64 = AtomicU64::new(0);
pub fn compiler_counts() -> BTreeMap<&'static str, usize> {
    [("naga pipelines", COMPILED.load(Ordering::Relaxed) as usize)].into()
}
impl Client {
    fn new(api: Api, properties: Properties) -> Self {
        Self(Arc::new(State {
            api,
            properties,
            total: Arc::default(),
            error: Mutex::default(),
            pipelines: Mutex::default(),
        }))
    }
    pub fn portable(setup: WgpuSetup) -> Self {
        let props = setup.properties();
        Self::new(Api::Portable(setup), props)
    }
    #[cfg(target_os = "macos")]
    pub fn metal(gpu: metal::Gpu) -> Result<Self> {
        let queue = metal::Queue::new(gpu)?;
        let props = queue.properties();
        Ok(Self::new(Api::Metal(queue), props))
    }
    pub fn same_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn properties(&self) -> &Properties {
        &self.0.properties
    }
    pub fn empty(&self, length: usize) -> Handle {
        let bytes = length.max(4) as u64;
        let storage = match &self.0.api {
            Api::Portable(api) => Storage::Portable(api.empty(bytes)),
            #[cfg(target_os = "macos")]
            Api::Metal(api) => Storage::Metal(api.empty(bytes)),
        };
        let total = self.0.total.clone();
        Handle::new(storage, bytes, total)
    }
    pub fn write(&self, h: &Handle, bytes: &[u8]) {
        assert!(bytes.len() as u64 <= h.size_in_used());
        if !bytes.is_empty() {
            match &self.0.api {
                Api::Portable(api) => api.write(h, bytes),
                #[cfg(target_os = "macos")]
                Api::Metal(api) => api.write(h, bytes),
            }
        }
    }
    pub fn create_from_slice(&self, bytes: &[u8]) -> Handle {
        match &self.0.api {
            Api::Portable(_) => {
                let h = self.empty(bytes.len());
                self.write(&h, bytes);
                h
            }
            #[cfg(target_os = "macos")]
            Api::Metal(api) => Handle::new(
                Storage::Metal(api.initialized(bytes)),
                bytes.len().max(4) as u64,
                self.0.total.clone(),
            ),
        }
    }
    fn status(&self) -> Result<()> {
        match self.0.error.lock().unwrap().take() {
            None => Ok(()),
            Some(reason) => Err(anyhow::Error::msg(reason)),
        }
    }
    pub(crate) fn request(&self, h: Handle) -> Result<Readback> {
        self.status()?;
        match &self.0.api {
            Api::Portable(api) => Ok(Readback::Portable(api.request(&h)?)),
            #[cfg(target_os = "macos")]
            Api::Metal(api) => Ok(Readback::Metal(api.request(&h)?)),
        }
    }
    pub fn read_one(&self, h: Handle) -> Result<Vec<u8>> {
        self.status()?;
        match &self.0.api {
            Api::Portable(api) => api.request(&h)?.wait(),
            #[cfg(target_os = "macos")]
            Api::Metal(api) => api.read_one(&h),
        }
    }
    pub fn read(&self, handles: Vec<Handle>) -> Result<Vec<Vec<u8>>> {
        self.status()?;
        match &self.0.api {
            Api::Portable(api) => {
                let requests = handles
                    .iter()
                    .map(|h| api.request(h))
                    .collect::<Result<Vec<_>>>()?;
                requests.into_iter().map(portable::Download::wait).collect()
            }
            #[cfg(target_os = "macos")]
            Api::Metal(api) => api.read(&handles),
        }
    }
    pub fn memory_report(&self, _: MemoryScope) -> MemoryUsage {
        let bytes = self.0.total.load(Ordering::Relaxed);
        let staging = match &self.0.api {
            Api::Portable(_) => MemoryUsage::default(),
            #[cfg(target_os = "macos")]
            Api::Metal(api) => api.staging_usage(),
        };
        MemoryUsage {
            reserved_bytes: bytes + staging.reserved_bytes,
            in_use_bytes: bytes + staging.in_use_bytes,
        }
    }
    pub fn memory_cleanup(&self) -> Result<()> {
        self.sync()?;
        #[cfg(target_os = "macos")]
        if let Api::Metal(api) = &self.0.api {
            api.clear_staging();
        }
        Ok(())
    }
    pub fn flush(&self) -> Result<()> {
        match &self.0.api {
            Api::Portable(api) => {
                api.queue.submit([]);
                Ok(())
            }
            #[cfg(target_os = "macos")]
            Api::Metal(api) => api.flush(),
        }
    }
    pub fn sync(&self) -> Result<()> {
        self.status().and(match &self.0.api {
            Api::Portable(api) => api.sync(),
            #[cfg(target_os = "macos")]
            Api::Metal(api) => api.sync(),
        })
    }
    fn pipeline(&self, key: Key, compile: impl FnOnce(&Key) -> Result<Pipeline>) -> Arc<Pipeline> {
        let mut cache = self.0.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .entry(key)
            .or_insert_with_key(|key| {
                COMPILED.fetch_add(1, Ordering::Relaxed);
                let compiled = Log::compiling(
                    "Naga compute",
                    || compile(key),
                    |_| Some(bad_econ_timing::Effort::Building),
                );
                Arc::new(compiled.unwrap_or_else(|error| Pipeline::Refused(format!("{error:#}"))))
            })
            .clone()
    }
    pub(crate) fn dispatch(
        &self,
        grid: Grid,
        width: u32,
        key: StageKey,
        layout: KernelLayout,
        buffers: &[Handle],
        args: &mut [u32],
    ) {
        let key = Key::General(key, layout, width, Recording::current());
        let pipeline = self.pipeline(key, |key| {
            let Key::General(stage, ..) = key else {
                unreachable!()
            };
            let expanded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                layout.source(stage, width, *self.properties())
            }))
            .map_err(|failure| {
                anyhow::Error::msg(
                    failure
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| failure.downcast_ref::<&str>().copied())
                        .unwrap_or("kernel expansion failed")
                        .to_owned(),
                )
            })?;
            let text = expanded.map_err(anyhow::Error::msg)?;
            let mut module = naga::front::wgsl::parse_str(&text)
                .map_err(|error| anyhow::Error::msg(error.emit_to_string(&text)))?;
            for entry in &mut module.entry_points {
                entry.function.named_expressions.clear();
            }
            naga::compact::compact(&mut module, naga::compact::KeepUnused::Yes);
            match &self.0.api {
                Api::Portable(api) => Ok(Pipeline::Portable(api.compile(module, layout.buffers))),
                #[cfg(target_os = "macos")]
                Api::Metal(api) => api
                    .general(module, layout)
                    .map(Pipeline::Metal)
                    .map_err(|e| e.context(stage.label())),
            }
        });
        if self.properties().portable {
            for (i, b) in buffers.iter().enumerate() {
                args[i * 2] = (b.range().start / 4) as u32;
            }
        }
        self.run(&pipeline, grid, width, buffers, args);
    }
    pub(crate) fn launch_metal(
        &self,
        grid: Grid,
        width: u32,
        id: [u8; 32],
        shader: &Metal,
        buffers: &[Handle],
        args: &[u32],
    ) {
        let key = Key::Metal {
            id,
            width,
            buffers: buffers.len(),
            words: args.len(),
            recording: Recording::current(),
        };
        let pipeline = self.pipeline(key, |_| match &self.0.api {
            #[cfg(target_os = "macos")]
            Api::Metal(api) => Ok(Pipeline::Metal(api.compile(shader, args.len())?)),
            _ => unreachable!("Metal shader requires Metal device"),
        });
        self.run(&pipeline, grid, width, buffers, args);
    }
    fn run(&self, pipeline: &Pipeline, grid: Grid, width: u32, buffers: &[Handle], args: &[u32]) {
        let tracing = Log::current().map(|log| {
            let mut plan = Plan::open(&log, Detail::Whole);
            plan.pass();
            let groups = match &grid {
                Grid::Static(x, y, z) => [*x, *y, *z],
                Grid::Dynamic(h) => {
                    let data = self.read_one(h.clone()).unwrap();
                    bytemuck::pod_read_unaligned(&data)
                }
            };
            plan.launch(Tag::current(), groups);
            (plan, Moment::now())
        });
        let measured: Option<DeviceSpan> =
            Log::queue(QueueOperation::Submit, || match (&self.0.api, pipeline) {
                (_, Pipeline::Refused(reason)) => {
                    self.0
                        .error
                        .lock()
                        .unwrap()
                        .get_or_insert_with(|| reason.clone());
                    None
                }
                (Api::Portable(api), Pipeline::Portable(p)) => {
                    api.run(p, &grid, buffers, args);
                    None
                }
                #[cfg(target_os = "macos")]
                (Api::Metal(api), Pipeline::Metal(p)) => api.run(p, &grid, width, buffers, args),
                #[cfg(target_os = "macos")]
                _ => unreachable!(),
            });
        if let Some((plan, committed)) = tracing {
            self.sync().expect("traced dispatch");
            let finished = Moment::now();
            let (clock, span) = match measured {
                Some(span) => (Clock::Device, span),
                None => (
                    Clock::Host,
                    DeviceSpan {
                        began: committed.nanoseconds(),
                        ended: finished.nanoseconds(),
                    },
                ),
            };
            plan.settle(Ran {
                committed,
                finished,
                clock,
                spans: &[Some(span)],
                counts: &[],
            });
        }
    }
}
#[cfg(target_os = "macos")]
unsafe impl Send for Allocation {}
#[cfg(target_os = "macos")]
unsafe impl Sync for Allocation {}
