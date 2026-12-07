use crate::simulation::{Device, Simulation};
use anyhow::Result;
use cubecl::{
    client::ProfileWindow,
    profile::{Duration, ProfileDuration, TimingMethod},
};
use std::{num::NonZeroU64, sync::OnceLock};

pub(in crate::simulation) enum DeviceTimer {
    Running { started: ProfileWindow },
    Silent,
}

impl DeviceTimer {
    pub(in crate::simulation) fn device(device: &Device) -> Result<Self> {
        Ok(Self::Running {
            started: device.client.profile_start()?,
        })
    }

    fn day_span(device: &Device, day: u64) -> Result<Self> {
        match span_days().contains(&day) {
            true => Self::device(device),
            false => Ok(Self::Silent),
        }
    }

    pub(in crate::simulation) fn stop(self, device: &Device) -> Result<Option<DeviceSpan>> {
        match self {
            Self::Running { started } => Ok(Some(DeviceSpan {
                duration: device.client.profile_end(started)?,
            })),
            Self::Silent => Ok(None),
        }
    }
}

pub(in crate::simulation) struct DeviceSpan {
    duration: ProfileDuration,
}

impl DeviceSpan {
    pub(in crate::simulation) fn method(&self) -> TimingMethod {
        self.duration.timing_method()
    }

    pub(in crate::simulation) fn elapsed(self) -> Option<Duration> {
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

impl Simulation {
    pub fn benchmark_day(&mut self) -> Result<()> {
        let previous = self.snapshot.produced;
        let timer = DeviceTimer::day_span(&self.device, self.clock.day + 1)?;
        let result = self.advance();
        if let Some(span) = timer.stop(&self.device)? {
            let method = span.method();
            let elapsed = span
                .elapsed()
                .ok_or_else(|| anyhow::anyhow!("benchmark day timing unavailable"))?;
            let mut output = 0u128;
            for good in crate::domain::Good::ALL {
                let i = good as usize - 1;
                output += u128::from(self.snapshot.produced[i].saturating_sub(previous[i]))
                    * u128::from(self.scenario.initial_price(good));
            }
            eprintln!(
                "DAY_SPAN day={} timing={method} ns={} output={output}",
                self.snapshot.day,
                elapsed.as_nanos()
            );
        }
        result
    }
}
