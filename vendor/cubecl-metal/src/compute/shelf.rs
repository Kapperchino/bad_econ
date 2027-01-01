use crate::compute::artifact::{MslCacheEntry, PipelineBuilder};
use crate::compute::pipelines::MetalCompiledKernel;
use cubecl_common::hash::{StableHash, StableHasher};
use cubecl_environment::environment::BuildStamp;
use cubecl_environment::persistence::{Store, StoreKey, StoreValue};
use cubecl_server::compiler::{
    ArtifactRoot, CompilationError, KernelCacheKey, compilation_store, store_compiled,
};
use cubecl_server::id::KernelId;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};
use std::time::{Duration, SystemTime};

const SHELF_BYTES: u64 = 4 << 30;
const LABEL_BYTES: u64 = 512;
const LOOKAHEAD: usize = 64;
const SESSIONS: usize = 1024;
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
#[derive(Debug, Default)]
struct Slot {
    loaded: OnceLock<()>,
    pipeline: OnceLock<Built>,
}

#[derive(Debug)]
pub(crate) struct Pipelines {
    builder: PipelineBuilder,
    sources: Option<Mutex<Store<SourceHash, MslCacheEntry>>>,
    slots: Mutex<HashMap<SourceHash, Arc<Slot>>>,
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

    fn slot(&self, source: SourceHash) -> Arc<Slot> {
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

    fn stored(&self, source: SourceHash) -> Option<Built> {
        let slot = self.slot(source);
        slot.loaded.get_or_init(|| {
            if slot.pipeline.get().is_none()
                && let Some(entry) = self.read(source)
                && SourceHash::of(&entry) == source
            {
                slot.pipeline
                    .get_or_init(|| self.builder.build(&entry, Some(source)));
            }
        });
        slot.pipeline.get().cloned()
    }

    pub(crate) fn compiled(&self, source: SourceHash, entry: &MslCacheEntry) -> Built {
        self.slot(source)
            .pipeline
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
    Sessions,
    Hints,
    Sweeps,
}

impl Namespace {
    fn open<K: StoreKey, V: StoreValue>(self, device: &str) -> Option<Store<K, V>> {
        let name = match self {
            Self::Kernels => "kernels",
            Self::Sources => "sources",
            Self::Sessions => "sessions",
            Self::Hints => "hints",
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
                kernel.clone(),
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

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
struct SessionId(u64);

impl SessionId {
    fn now() -> Self {
        Self(since_epoch().as_nanos() as u64)
    }
}

#[derive(Debug)]
struct Session {
    sources: Vec<SourceHash>,
    matched: usize,
    reached: usize,
}

#[derive(Debug)]
struct Place {
    session: usize,
    position: usize,
}

#[derive(Debug, Default)]
struct Past {
    sessions: Vec<Session>,
    places: HashMap<SourceHash, Vec<Place>>,
}

impl Past {
    fn new(recorded: impl IntoIterator<Item = Vec<SourceHash>>) -> Self {
        recorded
            .into_iter()
            .enumerate()
            .fold(Self::default(), |mut past, (session, sources)| {
                sources.iter().enumerate().for_each(|(position, &source)| {
                    past.places
                        .entry(source)
                        .or_default()
                        .push(Place { session, position });
                });
                past.sessions.push(Session {
                    sources,
                    matched: 0,
                    reached: 0,
                });
                past
            })
    }

    fn likeliest_after(&mut self, source: SourceHash) -> Option<&Session> {
        self.places
            .get(&source)
            .into_iter()
            .flatten()
            .for_each(|place| {
                let session = &mut self.sessions[place.session];
                session.matched += 1;
                session.reached = place.position + 1;
            });
        self.sessions.iter().max_by_key(|session| session.matched)
    }
}

#[derive(Debug)]
struct Sessions {
    store: Store<SessionId, Vec<SourceHash>>,
    past: Past,
    current: SessionId,
    sources: Vec<SourceHash>,
}

impl Sessions {
    fn open(device: &str) -> Option<Self> {
        let mut store = Namespace::Sessions.open(device)?;
        let mut recorded = BTreeMap::new();
        store.scan(|session: SessionId, sources: Vec<SourceHash>| {
            recorded.insert(session, sources);
        });
        Some(Self {
            store,
            past: Past::new(recorded.into_values()),
            current: SessionId::now(),
            sources: Vec::new(),
        })
    }

    fn visit(&mut self, source: SourceHash) -> Vec<SourceHash> {
        self.sources.push(source);
        let likeliest = self.past.likeliest_after(source);
        let repeats = likeliest.is_some_and(|session| session.sources.starts_with(&self.sources));
        let ahead = likeliest
            .into_iter()
            .flat_map(|session| session.sources[session.reached..].iter().take(LOOKAHEAD))
            .copied()
            .collect();
        if !repeats {
            self.store.purge_key(&self.current);
            store_compiled(&mut self.store, self.current, self.sources.clone());
        }
        ahead
    }
}

#[derive(Debug)]
struct Builders {
    queue: mpsc::Sender<SourceHash>,
    asked: HashSet<SourceHash>,
}

impl Builders {
    fn new(pipelines: &Arc<Pipelines>, threads: usize) -> Self {
        let (queue, requests) = mpsc::channel::<SourceHash>();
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
                std::iter::from_fn(next).for_each(|source| {
                    pipelines.stored(source);
                });
            });
        });
        Self {
            queue,
            asked: HashSet::new(),
        }
    }

    fn ask(&mut self, source: SourceHash) {
        if self.asked.insert(source) {
            let _ = self.queue.send(source);
        }
    }
}

#[derive(Debug)]
pub(crate) struct Shelf {
    pipelines: Arc<Pipelines>,
    labels: Labels,
    hints: Option<Store<StableHash, SourceHash>>,
    sessions: Sessions,
    builders: Builders,
    built_by: BuildStamp,
}

impl Shelf {
    pub(crate) fn open(pipelines: &Arc<Pipelines>, threads: usize) -> Option<Self> {
        let device = pipelines.builder.device_name();
        let labels = Labels::open(&device)?;
        let sessions = Sessions::open(&device)?;
        let hints = Namespace::Hints.open(&device);
        std::thread::spawn(move || sweep_hourly(&device));
        Some(Self {
            pipelines: pipelines.clone(),
            labels,
            sessions,
            hints,
            builders: Builders::new(pipelines, threads),
            built_by: BuildStamp::current(),
        })
    }

    fn key(&self, kernel: &KernelId) -> KernelCacheKey {
        KernelCacheKey::new(kernel, self.built_by)
            .in_variant(StableHasher::hash_one(&kernel.stable_format()))
    }

    pub(crate) fn take(&mut self, kernel: &KernelId) -> Option<MetalCompiledKernel> {
        let key = self.key(kernel);
        match self.labels.get(&key) {
            Some(label) => {
                self.prepare_after(label.source);
                self.pipelines.stored(label.source)?.ok()
            }
            None => {
                if let Some(hints) = &mut self.hints
                    && let Some(source) = hints.get_mut(&key.variant)
                {
                    self.builders.ask(*source);
                }
                None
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
        self.prepare_after(source);
        let key = self.key(kernel);
        let kept = self.labels.put(key, label) && self.pipelines.keep(source, entry);
        if kept
            && let Some(hints) = &mut self.hints
            && hints.get_mut(&key.variant).copied() != Some(source)
        {
            hints.purge_key(&key.variant);
            store_compiled(hints, key.variant, source);
        }
        kept
    }

    fn prepare_after(&mut self, source: SourceHash) {
        let ahead = self.sessions.visit(source);
        ahead.into_iter().for_each(|next| self.builders.ask(next));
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
    let mut sessions = Namespace::Sessions.open::<SessionId, Vec<SourceHash>>(device)?;

    let mut labels = Vec::new();
    kernels.scan(|kernel, label| labels.push((kernel, label)));
    let surplus = Surplus::over(SHELF_BYTES, labels);
    surplus.kernels.iter().for_each(|kernel| {
        kernels.purge_key(kernel);
    });
    surplus.sources.iter().for_each(|source| {
        sources.purge_key(source);
    });

    if let Some(mut hints) = Namespace::Hints.open::<StableHash, SourceHash>(device) {
        let mut stale = Vec::new();
        hints.scan(|key, source| {
            if surplus.sources.contains(&source) {
                stale.push(key);
            }
        });
        stale.into_iter().for_each(|key| {
            hints.purge_key(&key);
        });
    }

    let mut recorded = BTreeSet::new();
    sessions.scan(|session, _| {
        recorded.insert(session);
    });
    recorded.iter().rev().skip(SESSIONS).for_each(|session| {
        sessions.purge_key(session);
    });
    Some(())
}
