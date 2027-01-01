use crate::compute::artifact::{MetalArtifact, MslCacheEntry, PipelineBuilder};
use crate::compute::pipelines::MetalCompiledKernel;
use bad_econ_timing::{Effort, Log, Tag};
use cubecl_common::hash::{StableHash, StableHasher};
use cubecl_environment::environment::BuildStamp;
use cubecl_environment::persistence::{Store, StoreKey, StoreValue};
use cubecl_server::compiler::{
    ArtifactRoot, CompilationError, KernelCacheKey, compilation_store, store_compiled,
};
use cubecl_server::id::KernelId;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};
use std::time::{Duration, SystemTime};

const SHELF_BYTES: u64 = 4 << 30;
const LABEL_BYTES: u64 = 512;
const REFRESH_DAYS: u64 = 7;
const HOUR: Duration = Duration::from_secs(60 * 60);
const DAY: Duration = Duration::from_secs(24 * 60 * 60);

fn since_epoch() -> Duration {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub(crate) struct SourceHash(StableHash);

impl SourceHash {
    pub(crate) fn of(entry: &MslCacheEntry) -> Self {
        Self(StableHasher::hash_one(entry))
    }

    pub(crate) fn source(self, device: &str) -> Option<String> {
        Namespace::Sources
            .open::<Self, MslCacheEntry>(device)?
            .remove(&self)
            .filter(|entry| Self::of(entry) == self)
            .map(|entry| entry.source)
    }
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
struct Day(u64);

impl Day {
    fn today() -> Self {
        Self(since_epoch().as_secs() / DAY.as_secs())
    }

    fn is_stale(self, today: Self) -> bool {
        self.0 + REFRESH_DAYS <= today.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct Hour(u64);

impl Hour {
    fn now() -> Self {
        Self(since_epoch().as_secs() / HOUR.as_secs())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Label {
    source: SourceHash,
    bytes: u64,
    used: Day,
}

type Built = Result<MetalCompiledKernel, CompilationError>;
type Slot = Arc<OnceLock<Built>>;

#[derive(Debug)]
pub struct Request {
    kernel: &'static str,
    tag: Tag,
    source: SourceHash,
    entry: MslCacheEntry,
    slot: Slot,
}

impl Request {
    pub(crate) fn load(&self, pipelines: &Pipelines) -> Built {
        self.slot
            .get_or_init(|| {
                self.tag.within(|| {
                    Log::compiling(
                        self.kernel,
                        || pipelines.builder.build(&self.entry, Some(self.source)),
                        |_| Some(Effort::Loading),
                    )
                })
            })
            .clone()
    }
}

#[derive(Debug)]
pub(crate) struct Pipelines {
    builder: PipelineBuilder,
    sources: Option<Mutex<Store<SourceHash, MslCacheEntry>>>,
    slots: Mutex<HashMap<SourceHash, Slot>>,
}

impl Pipelines {
    pub(crate) fn new(builder: PipelineBuilder) -> Self {
        Self {
            sources: Namespace::Sources
                .open(&builder.device_name())
                .map(Mutex::new),
            builder,
            slots: Mutex::default(),
        }
    }

    fn slot(&self, source: SourceHash) -> Slot {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots.entry(source).or_default().clone()
    }

    fn read(&self, source: SourceHash) -> Option<MslCacheEntry> {
        let mut sources = self
            .sources
            .as_ref()?
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        sources.remove(&source)
    }

    fn keep(&self, source: SourceHash, entry: MslCacheEntry) -> bool {
        self.sources.as_ref().is_some_and(|sources| {
            let mut sources = sources.lock().unwrap_or_else(PoisonError::into_inner);
            store_compiled(&mut sources, source, entry)
        })
    }

    pub(crate) fn compiled(&self, source: SourceHash, entry: &MslCacheEntry) -> Built {
        self.slot(source)
            .get_or_init(|| {
                self.builder
                    .build(entry, self.sources.as_ref().map(|_| source))
            })
            .clone()
    }
}

enum Namespace {
    Kernels,
    Sources,
    Sweeps,
}

impl Namespace {
    fn open<K: StoreKey, V: StoreValue>(self, device: &str) -> Option<Store<K, V>> {
        let name = match self {
            Self::Kernels => "kernels",
            Self::Sources => "sources",
            Self::Sweeps => "sweeps",
        };
        compilation_store(ArtifactRoot::Metal, format!("{name}_{device}"))
    }
}

#[derive(Debug)]
struct Labels {
    kernels: Store<KernelCacheKey, Label>,
}

impl Labels {
    fn open(device: &str) -> Option<Self> {
        Some(Self {
            kernels: Namespace::Kernels.open(device)?,
        })
    }

    fn get(&mut self, kernel: &KernelCacheKey) -> Option<Label> {
        let today = Day::today();
        let label = *self.kernels.get_mut(kernel)?;
        if label.used.is_stale(today) {
            self.put(
                *kernel,
                Label {
                    used: today,
                    ..label
                },
            );
        }
        Some(label)
    }

    fn put(&mut self, kernel: KernelCacheKey, label: Label) -> bool {
        self.kernels.purge_key(&kernel);
        store_compiled(&mut self.kernels, kernel, label)
    }
}

#[derive(Debug)]
struct Builders {
    queue: mpsc::Sender<Arc<Request>>,
}

impl Builders {
    fn new(pipelines: &Arc<Pipelines>, threads: usize) -> Self {
        let (queue, requests) = mpsc::channel::<Arc<Request>>();
        let requests = Arc::new(Mutex::new(requests));
        (0..threads).for_each(|_| {
            let (requests, pipelines) = (requests.clone(), pipelines.clone());
            std::thread::spawn(move || {
                let next = || {
                    requests
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .recv()
                        .ok()
                };
                std::iter::from_fn(next).for_each(|request| {
                    let _ = request.load(&pipelines);
                });
            });
        });
        Self { queue }
    }
}

#[derive(Debug)]
pub(crate) struct Shelf {
    pipelines: Arc<Pipelines>,
    labels: Labels,
    builders: Builders,
    built_by: BuildStamp,
}

impl Shelf {
    pub(crate) fn open(pipelines: &Arc<Pipelines>, threads: usize) -> Option<Self> {
        let device = pipelines.builder.device_name();
        let labels = Labels::open(&device)?;
        std::thread::spawn(move || sweep_hourly(&device));
        Some(Self {
            pipelines: pipelines.clone(),
            labels,
            builders: Builders::new(pipelines, threads),
            built_by: BuildStamp::current(),
        })
    }

    fn key(&self, kernel: &KernelId) -> KernelCacheKey {
        KernelCacheKey::new(kernel, self.built_by)
            .in_variant(StableHasher::hash_one(&kernel.stable_format()))
    }

    pub(crate) fn take(&mut self, kernel: &KernelId) -> Option<MetalArtifact> {
        let key = self.key(kernel);
        let source = self.labels.get(&key)?.source;
        let slot = self.pipelines.slot(source);
        match slot.get() {
            Some(built) => built.clone().ok().map(MetalArtifact::Stored),
            None => {
                let entry = self
                    .pipelines
                    .read(source)
                    .filter(|entry| SourceHash::of(entry) == source)?;
                let request = Arc::new(Request {
                    kernel: kernel.type_name(),
                    tag: Tag::current(),
                    source,
                    entry,
                    slot,
                });
                let _ = self.builders.queue.send(request.clone());
                Some(MetalArtifact::Pending(request))
            }
        }
    }

    pub(crate) fn keep(&mut self, kernel: &KernelId, entry: MslCacheEntry) -> bool {
        let source = SourceHash::of(&entry);
        let label = Label {
            source,
            bytes: entry.source.len() as u64,
            used: Day::today(),
        };
        let key = self.key(kernel);
        self.pipelines.keep(source, entry) && self.labels.put(key, label)
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Surplus {
    kernels: Vec<KernelCacheKey>,
    sources: HashSet<SourceHash>,
}

impl Surplus {
    fn over(limit: u64, mut labels: Vec<(KernelCacheKey, Label)>) -> Self {
        labels.sort_by_key(|(_, label)| std::cmp::Reverse(label.used));
        let mut kept = HashSet::new();
        let mut bytes = 0;
        let fitting = labels
            .iter()
            .take_while(|(_, label)| {
                let source = match kept.contains(&label.source) {
                    true => 0,
                    false => label.bytes,
                };
                bytes += LABEL_BYTES + source;
                let fits = bytes <= limit;
                if fits {
                    kept.insert(label.source);
                }
                fits
            })
            .count();
        let dropped = labels.split_off(fitting);
        Self {
            sources: dropped
                .iter()
                .map(|(_, label)| label.source)
                .filter(|source| !kept.contains(source))
                .collect(),
            kernels: dropped.into_iter().map(|(kernel, _)| kernel).collect(),
        }
    }
}

fn sweep_hourly(device: &str) -> Option<()> {
    Namespace::Sweeps
        .open::<Hour, u32>(device)?
        .insert(Hour::now(), std::process::id())
        .ok()
        .and_then(|()| sweep(device))
}

fn sweep(device: &str) -> Option<()> {
    let mut kernels = Namespace::Kernels.open(device)?;
    let mut sources = Namespace::Sources.open::<SourceHash, MslCacheEntry>(device)?;

    let mut labels = Vec::new();
    kernels.scan(|kernel, label| labels.push((kernel, label)));
    let surplus = Surplus::over(SHELF_BYTES, labels);
    surplus.kernels.iter().for_each(|kernel| {
        kernels.purge_key(kernel);
    });
    surplus.sources.iter().for_each(|source| {
        sources.purge_key(source);
    });
    Some(())
}
