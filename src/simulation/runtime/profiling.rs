use crate::domain::Market;
use crate::runtime::{ProfileChannel, StageTimer, Timer};
use crate::simulation::{
    Device,
    economy::configuration::Configuration,
    settlement::{Stage, Wave, WaveBookings},
};
use anyhow::Result;
use burn_wgpu::CubeTensor;
use cubecl::{
    client::ProfileWindow,
    profile::{Duration, ProfileDuration, TimingMethod},
};
use std::{cell::RefCell, fmt::Debug};

pub(in crate::simulation) type DeviceTimer = Timer<ProfileWindow>;

impl DeviceTimer {
    pub(in crate::simulation) fn device(device: &Device) -> Result<Self> {
        Ok(Self::Running {
            started: device.client.profile_start()?,
        })
    }

    pub(in crate::simulation) fn on_day(
        device: &Device,
        channel: ProfileChannel,
        day: u64,
    ) -> Result<Self> {
        Ok(Self::from(
            channel
                .on_day(day)
                .then(|| device.client.profile_start())
                .transpose()?,
        ))
    }

    pub(in crate::simulation) fn stop(self, device: &Device) -> Result<Option<DeviceSpan>> {
        match self {
            Self::Running { started } => Ok(Some(DeviceSpan {
                duration: device.client.profile_end(started)?,
            })),
            Self::Silent => Ok(None),
        }
    }

    fn abandon(self, device: &Device) {
        if let Self::Running { started } = self {
            device.client.profile_abandon(started);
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

fn milliseconds(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1000.0
}

pub(in crate::simulation) enum MarketProfile {
    Disabled,
    Frozen,
    Enabled(RefCell<Vec<Measurement>>),
    Commercial(RefCell<Vec<Measurement>>),
    Freight(RefCell<FreightProfile>),
}

pub(in crate::simulation) struct Measurement {
    family: &'static str,
    stage: String,
    span: DeviceSpan,
}

pub(in crate::simulation) struct FreightProfile {
    device: Device,
    window: DeviceTimer,
    dispatches: usize,
    completed: Vec<WaveMeasurement>,
}

struct WaveMeasurement {
    wave: Wave,
    dispatches: usize,
    span: DeviceSpan,
}

impl Drop for FreightProfile {
    fn drop(&mut self) {
        self.window.abandon(&self.device);
    }
}

impl FreightProfile {
    fn report(&mut self, market: Market, round: usize, bookings: WaveBookings) {
        for measurement in self.completed.drain(..) {
            let wave = measurement.wave;
            let dispatches = measurement.dispatches;
            let method = measurement.span.method();
            let elapsed = measurement
                .span
                .elapsed()
                .map(|elapsed| format!("{:.3}", milliseconds(elapsed)))
                .unwrap_or_else(|| String::from("unmeasured"));
            let counts = if bookings.faults.is_empty() {
                match wave {
                    Wave::Initial => {
                        format!("bookings={} remaining={}", bookings.initial, bookings.retry)
                    }
                    Wave::Retry => format!("bookings={} remaining=0", bookings.retry),
                }
            } else {
                format!("faults={:?}", bookings.faults)
            };
            eprintln!(
                "FREIGHT_WAVE {market:?} round={round} wave={wave:?} {counts} dispatches={dispatches} timing={method} ms={elapsed}"
            );
        }
    }
}

impl MarketProfile {
    pub(in crate::simulation) fn new(device: &Device, day: u64, market: Market) -> Self {
        match market {
            _ if ProfileChannel::Freight.on_day(day) => {
                Self::Freight(RefCell::new(FreightProfile {
                    device: device.clone(),
                    window: Timer::Silent,
                    dispatches: 0,
                    completed: Vec::new(),
                }))
            }
            Market::Input(_) if ProfileChannel::Frozen.on_day(day) => Self::Frozen,
            Market::Input(_) if ProfileChannel::Commercial.on_day(day) => {
                Self::Commercial(RefCell::default())
            }
            _ if ProfileChannel::Device.on_day(day) => Self::Enabled(RefCell::default()),
            _ => Self::Disabled,
        }
    }

    pub(in crate::simulation) fn freight(
        &self,
        device: &Device,
        stage: Stage,
        wave: Wave,
        launch: impl FnOnce() -> usize,
    ) {
        match self {
            Self::Freight(profile) => {
                let mut profile = profile.borrow_mut();
                if matches!(
                    (wave, stage),
                    (Wave::Initial, Stage::Initialize) | (Wave::Retry, Stage::Propose)
                ) {
                    profile.window =
                        DeviceTimer::device(device).expect("freight wave profiling start");
                    profile.dispatches = 0;
                }
                profile.dispatches += launch();
                if stage == Stage::Release {
                    let window = std::mem::replace(&mut profile.window, Timer::Silent);
                    let dispatches = profile.dispatches;
                    profile.completed.push(WaveMeasurement {
                        wave,
                        dispatches,
                        span: window
                            .stop(device)
                            .expect("freight wave profiling end")
                            .expect("open freight wave"),
                    });
                }
            }
            _ => {
                let window = self.start(device);
                launch();
                self.end(device, window, "FREIGHT", stage);
            }
        }
    }

    pub(in crate::simulation) fn start(&self, device: &Device) -> DeviceTimer {
        match self {
            Self::Disabled | Self::Frozen | Self::Freight(_) => Timer::Silent,
            Self::Enabled(_) | Self::Commercial(_) => {
                DeviceTimer::device(device).expect("device stage profiling start")
            }
        }
    }

    pub(in crate::simulation) fn end(
        &self,
        device: &Device,
        timer: DeviceTimer,
        family: &'static str,
        stage: impl Debug,
    ) {
        if let (Self::Enabled(measurements) | Self::Commercial(measurements), Some(span)) = (
            self,
            timer.stop(device).expect("device stage profiling end"),
        ) {
            measurements.borrow_mut().push(Measurement {
                family,
                stage: format!("{stage:?}"),
                span,
            });
        }
    }

    pub(in crate::simulation) fn resolve(
        self,
        market: Market,
        round: usize,
        config: &Configuration,
        control: &CubeTensor,
    ) -> Result<()> {
        match self {
            Self::Freight(profile) if !profile.borrow().completed.is_empty() => {
                let mut profile = profile.into_inner();
                let bookings = WaveBookings::read(&profile.device, config, control)?;
                profile.report(market, round, bookings);
                Ok(())
            }
            Self::Disabled | Self::Frozen | Self::Freight(_) => Ok(()),
            Self::Enabled(measurements) | Self::Commercial(measurements) => {
                for measurement in measurements.into_inner() {
                    let method = measurement.span.method();
                    match measurement.span.elapsed() {
                        Some(elapsed) => eprintln!(
                            "GPU {} {market:?} {round} {} {method} {:.3}",
                            measurement.family,
                            measurement.stage,
                            milliseconds(elapsed),
                        ),
                        None => eprintln!(
                            "GPU {} {market:?} {round} {} unmeasured",
                            measurement.family, measurement.stage,
                        ),
                    }
                }
                Ok(())
            }
        }
    }
}

pub(in crate::simulation) fn commercial_stage(
    simulation: &crate::simulation::Simulation,
    stage: &str,
    launch: impl FnOnce(),
) {
    let day = simulation.clock.day + 1;
    let timer = simulation
        .device_timer(ProfileChannel::Commercial)
        .expect("commercial profile start");
    launch();
    if let Some(span) = timer
        .stop(&simulation.device)
        .expect("commercial profile end")
    {
        let method = span.method();
        match span.elapsed() {
            Some(elapsed) => eprintln!(
                "GPU COMMERCIAL day={day} {stage} {method} {:.3}",
                milliseconds(elapsed)
            ),
            None => eprintln!("GPU COMMERCIAL day={day} {stage} unmeasured"),
        }
    }
}

pub(in crate::simulation) fn audit_checkpoints(
    device: &Device,
    day: u64,
) -> impl FnMut(&str) + use<> {
    let mut timer = StageTimer::on_day(ProfileChannel::Stages, day);
    let device = timer.is_running().then(|| device.clone());
    move |label| {
        if let Some(device) = &device {
            device.sync().expect("audit profile synchronization");
        }
        timer.lap(format_args!("AUDIT {day} {label}"));
    }
}

impl crate::simulation::Simulation {
    pub(in crate::simulation) fn profiling(&self, channel: ProfileChannel) -> bool {
        channel.on_day(self.clock.day + 1)
    }

    pub(in crate::simulation) fn stage_timer(&self, channel: ProfileChannel) -> StageTimer {
        StageTimer::on_day(channel, self.clock.day + 1)
    }

    pub(in crate::simulation) fn device_timer(
        &self,
        channel: ProfileChannel,
    ) -> Result<DeviceTimer> {
        DeviceTimer::on_day(&self.device, channel, self.clock.day + 1)
    }

    pub fn benchmark_day(&mut self) -> Result<()> {
        let previous = self.snapshot.produced;
        let timer = self.device_timer(ProfileChannel::DaySpan)?;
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

impl MarketProfile {
    pub(in crate::simulation) fn measure<T>(
        &self,
        device: &Device,
        family: &'static str,
        stage: impl Debug,
        launch: impl FnOnce() -> T,
    ) -> T {
        let window = self.start(device);
        let result = launch();
        self.end(device, window, family, stage);
        result
    }
}
