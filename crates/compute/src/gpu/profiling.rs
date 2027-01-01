use super::ledger::{Doing, Ledger, Scope, Transfer};
use crate::Device;
use anyhow::Result;
use cubecl::{
    client::ProfileWindow,
    profile::{Duration, ProfileDuration, TimingMethod},
};
use std::{
    any::Any,
    collections::BTreeMap,
    num::NonZeroU64,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

pub enum DeviceTimer {
    Running { started: ProfileWindow },
    Silent,
}

impl DeviceTimer {
    pub fn device(device: &Device) -> Result<Self> {
        Ok(Self::Running {
            started: device.client.profile_start()?,
        })
    }

    pub fn day_span(device: &Device, day: u64) -> Result<Self> {
        match Self::measures_day(day) {
            true => Self::device(device),
            false => Ok(Self::Silent),
        }
    }

    pub fn measures_day(day: u64) -> bool {
        span_days().contains(&day)
    }

    pub fn stop(self, device: &Device) -> Result<Option<DeviceSpan>> {
        match self {
            Self::Running { started } => Ok(Some(DeviceSpan {
                duration: device.client.profile_end(started)?,
            })),
            Self::Silent => Ok(None),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Metering {
    #[default]
    Off,
    Launches,
    Durations,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaunchCost {
    pub launches: u64,
    pub groups: u64,
    pub elapsed: Duration,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Occurrence {
    Launch {
        system: String,
        groups: usize,
        elapsed: Option<Duration>,
    },
    Transfer(Transfer),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Workload {
    pub groups: usize,
    pub rows: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Observed {
    pub occurrence: Occurrence,
    pub began: Instant,
    pub took: Duration,
}

pub trait Observer: Any + Send + Sync {
    fn observe(&self, observed: Observed);
}

#[derive(Default)]
struct Metered {
    metering: Metering,
    costs: BTreeMap<String, LaunchCost>,
    total: Duration,
    observer: Option<Arc<dyn Observer>>,
    ledger: Option<Arc<Ledger>>,
}

impl Metered {
    fn attention(&self) -> Attention {
        let watchers = self.observer.iter().len() + self.ledger.iter().len();
        match (self.metering, watchers) {
            (Metering::Off, 0) => Attention::Idle,
            _ => Attention::Attentive,
        }
    }
}

#[derive(Default)]
struct MeterState {
    attentive: AtomicBool,
    metered: Mutex<Metered>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attention {
    Idle,
    Attentive,
}

pub(crate) struct Notice {
    system: String,
    metering: Metering,
    observer: Option<Arc<dyn Observer>>,
    ledger: Option<Arc<Ledger>>,
}

#[derive(Clone, Default)]
pub struct LaunchMeter {
    state: Arc<MeterState>,
}

fn timed(device: &Device, launch: impl FnOnce()) -> Option<Duration> {
    let timer = DeviceTimer::device(device);
    launch();
    timer
        .and_then(|timer| timer.stop(device))
        .ok()
        .flatten()
        .and_then(DeviceSpan::elapsed)
}

impl LaunchMeter {
    fn metered(&self) -> MutexGuard<'_, Metered> {
        self.state.metered.lock().expect("launch meter")
    }

    fn attention(&self) -> Attention {
        match self.state.attentive.load(Ordering::Relaxed) {
            true => Attention::Attentive,
            false => Attention::Idle,
        }
    }

    fn change(&self, change: impl FnOnce(&mut Metered)) {
        let mut metered = self.metered();
        change(&mut metered);
        let attentive = metered.attention() == Attention::Attentive;
        self.state.attentive.store(attentive, Ordering::Relaxed);
    }

    pub fn start(&self, metering: Metering) {
        self.change(|metered| {
            metered.metering = metering;
            metered.total = Duration::ZERO;
            metered.costs = BTreeMap::new();
        });
    }

    pub fn measured(&self) -> Option<Duration> {
        match self.attention() {
            Attention::Idle => None,
            Attention::Attentive => {
                let metered = self.metered();
                (metered.metering == Metering::Durations).then_some(metered.total)
            }
        }
    }

    pub fn costs(&self) -> BTreeMap<String, LaunchCost> {
        self.metered().costs.clone()
    }

    pub fn attach(&self, observer: Arc<dyn Observer>) {
        self.change(|metered| metered.observer = Some(observer));
    }

    pub fn detach(&self) {
        self.change(|metered| metered.observer = None);
    }

    pub(super) fn keep(&self, ledger: Arc<Ledger>) {
        self.change(|metered| metered.ledger = Some(ledger));
    }

    pub(super) fn put_away(&self) {
        self.change(|metered| metered.ledger = None);
    }

    fn ledger(&self) -> Option<Arc<Ledger>> {
        match self.attention() {
            Attention::Idle => None,
            Attention::Attentive => self.metered().ledger.clone(),
        }
    }

    pub fn within<T>(
        &self,
        scope: Scope,
        name: impl FnOnce() -> String,
        work: impl FnOnce() -> T,
    ) -> T {
        match self.ledger() {
            None => work(),
            Some(ledger) => ledger.enter(work, |_| Doing::Scope {
                scope,
                name: name(),
            }),
        }
    }

    pub fn observer<O: Observer>(&self) -> Option<Arc<O>> {
        match self.attention() {
            Attention::Idle => None,
            Attention::Attentive => {
                let observer: Arc<dyn Any + Send + Sync> = self.metered().observer.clone()?;
                observer.downcast().ok()
            }
        }
    }

    pub fn aside<T>(&self, work: impl FnOnce() -> T) -> T {
        self.state.attentive.store(false, Ordering::Relaxed);
        let outcome = work();
        self.change(|_| {});
        outcome
    }

    pub(crate) fn notice(&self, system: impl FnOnce() -> String) -> Option<Notice> {
        match self.attention() {
            Attention::Idle => None,
            Attention::Attentive => {
                let metered = self.metered();
                Some(Notice {
                    system: system(),
                    metering: metered.metering,
                    observer: metered.observer.clone(),
                    ledger: metered.ledger.clone(),
                })
            }
        }
    }

    pub(crate) fn measure(
        &self,
        device: &Device,
        notice: Option<Notice>,
        workload: Workload,
        launch: impl FnOnce(),
    ) {
        match notice {
            None => launch(),
            Some(notice) => self.noted(device, notice, workload, launch),
        }
    }

    fn noted(&self, device: &Device, notice: Notice, workload: Workload, launch: impl FnOnce()) {
        let Notice {
            system,
            metering,
            observer,
            ledger,
        } = notice;
        let Workload { groups, rows } = workload;
        let launch = || match ledger {
            None => launch(),
            Some(ledger) => ledger.enter(
                || {
                    bad_econ_timing::Log::mark_launch(&system);
                    launch();
                },
                |()| Doing::Launch {
                    system: system.clone(),
                    rows,
                },
            ),
        };
        let began = Instant::now();
        let elapsed = match metering {
            Metering::Durations => timed(device, launch),
            Metering::Off | Metering::Launches => {
                launch();
                None
            }
        };
        let took = began.elapsed();
        match metering {
            Metering::Off => {}
            Metering::Launches | Metering::Durations => {
                self.charge(system.clone(), groups, elapsed.unwrap_or_default());
            }
        }
        if let Some(observer) = observer {
            observer.observe(Observed {
                occurrence: Occurrence::Launch {
                    system,
                    groups,
                    elapsed,
                },
                began,
                took,
            });
        }
    }

    pub(crate) fn transfer<T>(
        &self,
        transfer: impl Fn(&T) -> Transfer,
        work: impl FnOnce() -> T,
    ) -> T {
        match self.attention() {
            Attention::Idle => work(),
            Attention::Attentive => {
                let observer = self.metered().observer.clone();
                let ledger = self.ledger();
                let began = Instant::now();
                let outcome = match ledger {
                    None => work(),
                    Some(ledger) => {
                        ledger.enter(work, |outcome| Doing::Transfer(transfer(outcome)))
                    }
                };
                let took = began.elapsed();
                if let Some(observer) = observer {
                    observer.observe(Observed {
                        occurrence: Occurrence::Transfer(transfer(&outcome)),
                        began,
                        took,
                    });
                }
                outcome
            }
        }
    }

    fn charge(&self, label: String, groups: usize, elapsed: Duration) {
        let mut metered = self.metered();
        metered.total += elapsed;
        let cost = metered.costs.entry(label).or_default();
        cost.launches += 1;
        cost.groups += groups as u64;
        cost.elapsed += elapsed;
    }
}

pub struct DeviceSpan {
    duration: ProfileDuration,
}

impl DeviceSpan {
    pub fn method(&self) -> TimingMethod {
        self.duration.timing_method()
    }

    pub fn elapsed(self) -> Option<Duration> {
        pollster::block_on(self.duration.resolve()).map(|ticks| ticks.duration())
    }
}

fn span_days() -> &'static [u64] {
    static DAYS: OnceLock<Vec<u64>> = OnceLock::new();
    DAYS.get_or_init(|| match std::env::var_os("BAD_ECON_PROFILE_DAY_SPAN") {
        Some(_) => std::env::var("BAD_ECON_PROFILE_DAY")
            .unwrap_or_else(|_| "30".into())
            .split(',')
            .map(|day| {
                day.trim()
                    .parse::<NonZeroU64>()
                    .expect("BAD_ECON_PROFILE_DAY requires positive day numbers")
                    .get()
            })
            .collect(),
        None => Vec::new(),
    })
}
