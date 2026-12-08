use crate::simulation::Device;
use anyhow::Result;
use cubecl::{
    client::ProfileWindow,
    profile::{Duration, ProfileDuration, TimingMethod},
};
use std::{num::NonZeroU64, sync::OnceLock};

pub(crate) enum DeviceTimer {
    Running { started: ProfileWindow },
    Silent,
}

impl DeviceTimer {
    pub(crate) fn device(device: &Device) -> Result<Self> {
        Ok(Self::Running {
            started: device.client.profile_start()?,
        })
    }

    pub(crate) fn day_span(device: &Device, day: u64) -> Result<Self> {
        match span_days().contains(&day) {
            true => Self::device(device),
            false => Ok(Self::Silent),
        }
    }

    pub(crate) fn stop(self, device: &Device) -> Result<Option<DeviceSpan>> {
        match self {
            Self::Running { started } => Ok(Some(DeviceSpan {
                duration: device.client.profile_end(started)?,
            })),
            Self::Silent => Ok(None),
        }
    }
}

pub(crate) struct DeviceSpan {
    duration: ProfileDuration,
}

impl DeviceSpan {
    pub(crate) fn method(&self) -> TimingMethod {
        self.duration.timing_method()
    }

    pub(crate) fn elapsed(self) -> Option<Duration> {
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
