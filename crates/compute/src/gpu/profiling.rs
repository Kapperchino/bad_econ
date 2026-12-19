use crate::Device;
use anyhow::Result;
use cubecl::{
    client::ProfileWindow,
    profile::{Duration, ProfileDuration, TimingMethod},
};
use std::{
    collections::BTreeMap,
    num::NonZeroU64,
    sync::{Arc, Mutex, MutexGuard, OnceLock},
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
        match span_days().contains(&day) {
            true => Self::device(device),
            false => Ok(Self::Silent),
        }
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

#[derive(Default)]
struct Metered {
    metering: Metering,
    costs: BTreeMap<String, LaunchCost>,
}

#[derive(Clone, Default)]
pub struct LaunchMeter {
    metered: Arc<Mutex<Metered>>,
}

impl LaunchMeter {
    fn metered(&self) -> MutexGuard<'_, Metered> {
        self.metered.lock().expect("launch meter")
    }

    pub fn start(&self, metering: Metering) {
        *self.metered() = Metered {
            metering,
            costs: BTreeMap::new(),
        };
    }

    pub fn costs(&self) -> BTreeMap<String, LaunchCost> {
        self.metered().costs.clone()
    }

    pub(crate) fn measure(
        &self,
        device: &Device,
        label: impl FnOnce() -> String,
        groups: usize,
        launch: impl FnOnce(),
    ) {
        let metering = self.metered().metering;
        match metering {
            Metering::Off => launch(),
            Metering::Launches => {
                launch();
                self.charge(label(), groups, Duration::ZERO);
            }
            Metering::Durations => {
                let timer = DeviceTimer::device(device);
                launch();
                let elapsed = timer
                    .and_then(|timer| timer.stop(device))
                    .ok()
                    .flatten()
                    .and_then(DeviceSpan::elapsed);
                self.charge(label(), groups, elapsed.unwrap_or_default());
            }
        }
    }

    fn charge(&self, label: String, groups: usize, elapsed: Duration) {
        let mut metered = self.metered();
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
