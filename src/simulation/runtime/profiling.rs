use crate::domain::Market;
use crate::simulation::{
    Device,
    economy::configuration::Configuration,
    settlement::{Stage, Wave, WaveBookings},
};
use anyhow::Result;
use burn_wgpu::CubeTensor;
use cubecl::{client::ProfileWindow, profile::ProfileDuration};
use std::{cell::RefCell, fmt::Debug, time::Instant};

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
    duration: ProfileDuration,
}

pub(in crate::simulation) struct FreightProfile {
    device: Device,
    window: Option<ProfileWindow>,
    dispatches: usize,
    completed: Vec<WaveMeasurement>,
}

struct WaveMeasurement {
    wave: Wave,
    dispatches: usize,
    duration: ProfileDuration,
}

impl Drop for FreightProfile {
    fn drop(&mut self) {
        if let Some(window) = self.window.take() {
            self.device.client.profile_abandon(window);
        }
    }
}

impl FreightProfile {
    fn report(&mut self, market: Market, round: usize, bookings: WaveBookings) {
        for measurement in self.completed.drain(..) {
            let wave = measurement.wave;
            let dispatches = measurement.dispatches;
            let method = measurement.duration.timing_method();
            let elapsed = pollster::block_on(measurement.duration.resolve())
                .map(|ticks| format!("{:.3}", ticks.duration().as_secs_f64() * 1000.0))
                .unwrap_or_else(|| String::from("unmeasured"));
            let counts = match bookings.faults.is_empty() {
                true => match wave {
                    Wave::Initial => {
                        format!("bookings={} remaining={}", bookings.initial, bookings.retry)
                    }
                    Wave::Retry => format!("bookings={} remaining=0", bookings.retry),
                },
                false => format!("faults={:?}", bookings.faults),
            };
            eprintln!(
                "FREIGHT_WAVE {market:?} round={round} wave={wave:?} {counts} dispatches={dispatches} timing={method} ms={elapsed}"
            );
        }
    }
}

impl MarketProfile {
    pub(in crate::simulation) fn new(device: &Device, day: u64, market: Market) -> Self {
        match profiling_day(day) {
            true if std::env::var_os("BAD_ECON_PROFILE_FREIGHT").is_some() => {
                Self::Freight(RefCell::new(FreightProfile {
                    device: device.clone(),
                    window: None,
                    dispatches: 0,
                    completed: Vec::new(),
                }))
            }
            true if matches!(market, Market::Input(_))
                && std::env::var_os("BAD_ECON_PROFILE_FROZEN").is_some() =>
            {
                Self::Frozen
            }
            true if matches!(market, Market::Input(_))
                && std::env::var_os("BAD_ECON_PROFILE_COMMERCIAL").is_some() =>
            {
                Self::Commercial(RefCell::default())
            }
            true if std::env::var_os("BAD_ECON_PROFILE_DEVICE").is_some() => {
                Self::Enabled(RefCell::default())
            }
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
                    (Wave::Initial, Stage::Initialize) | (Wave::Retry, Stage::Queue)
                ) {
                    profile.window = Some(
                        device
                            .client
                            .profile_start()
                            .expect("freight wave profiling start"),
                    );
                    profile.dispatches = 0;
                }
                profile.dispatches += launch();
                if stage == Stage::Release {
                    let window = profile.window.take().expect("open freight wave");
                    let dispatches = profile.dispatches;
                    profile.completed.push(WaveMeasurement {
                        wave,
                        dispatches,
                        duration: device
                            .client
                            .profile_end(window)
                            .expect("freight wave profiling end"),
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

    pub(in crate::simulation) fn start(&self, device: &Device) -> Option<ProfileWindow> {
        match self {
            Self::Disabled | Self::Frozen | Self::Freight(_) => None,
            Self::Enabled(_) | Self::Commercial(_) => Some(
                device
                    .client
                    .profile_start()
                    .expect("device stage profiling start"),
            ),
        }
    }

    pub(in crate::simulation) fn end(
        &self,
        device: &Device,
        window: Option<ProfileWindow>,
        family: &'static str,
        stage: impl Debug,
    ) {
        if let (Self::Enabled(measurements) | Self::Commercial(measurements), Some(window)) =
            (self, window)
        {
            measurements.borrow_mut().push(Measurement {
                family,
                stage: format!("{stage:?}"),
                duration: device
                    .client
                    .profile_end(window)
                    .expect("device stage profiling end"),
            });
        }
    }

    pub(in crate::simulation) fn resolve(
        self,
        market: Market,
        round: usize,
        config: &Configuration,
        control: &CubeTensor,
    ) -> Result<u64> {
        match self {
            Self::Freight(profile) if !profile.borrow().completed.is_empty() => {
                let mut profile = profile.into_inner();
                let bookings = WaveBookings::read(&profile.device, config, control)?;
                profile.report(market, round, bookings);
                Ok(WaveBookings::BYTES as u64)
            }
            Self::Disabled | Self::Frozen | Self::Freight(_) => Ok(0),
            Self::Enabled(measurements) | Self::Commercial(measurements) => {
                for measurement in measurements.into_inner() {
                    let method = measurement.duration.timing_method();
                    let elapsed = pollster::block_on(measurement.duration.resolve());
                    match elapsed {
                        Some(elapsed) => eprintln!(
                            "GPU {} {market:?} {round} {} {method} {:.3}",
                            measurement.family,
                            measurement.stage,
                            elapsed.duration().as_secs_f64() * 1000.0,
                        ),
                        None => eprintln!(
                            "GPU {} {market:?} {round} {} unmeasured",
                            measurement.family, measurement.stage,
                        ),
                    }
                }
                Ok(0)
            }
        }
    }
}

pub(in crate::simulation) fn commercial_stage(
    simulation: &crate::simulation::Simulation,
    stage: &str,
    launch: impl FnOnce(),
) {
    let device = &simulation.device;
    let day = simulation.day + 1;
    let window = (profiling_day(day) && std::env::var_os("BAD_ECON_PROFILE_COMMERCIAL").is_some())
        .then(|| {
            device
                .client
                .profile_start()
                .expect("commercial profile start")
        });
    launch();
    if let Some(window) = window {
        let duration = device
            .client
            .profile_end(window)
            .expect("commercial profile end");
        let method = duration.timing_method();
        match pollster::block_on(duration.resolve()) {
            Some(ticks) => eprintln!(
                "GPU COMMERCIAL day={day} {stage} {method} {:.3}",
                ticks.duration().as_secs_f64() * 1000.0
            ),
            None => eprintln!("GPU COMMERCIAL day={day} {stage} unmeasured"),
        }
    }
}

pub(in crate::simulation) fn audit_checkpoints(
    device: &Device,
    day: u64,
) -> impl FnMut(&str) + use<> {
    let mut profile = (profiling_day(day) && std::env::var_os("BAD_ECON_PROFILE_STAGES").is_some())
        .then(|| (device.clone(), Instant::now()));
    move |label| {
        if let Some((device, previous)) = &mut profile {
            device.sync().expect("audit profile synchronization");
            let now = Instant::now();
            eprintln!(
                "AUDIT {day} {label} {:.3}",
                now.duration_since(*previous).as_secs_f64() * 1000.0
            );
            *previous = now;
        }
    }
}

pub(in crate::simulation) fn profiling_day(day: u64) -> bool {
    static DAYS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    DAYS.get_or_init(|| {
        std::env::var("BAD_ECON_PROFILE_DAY")
            .unwrap_or_else(|_| "30".into())
            .split(',')
            .map(|day| {
                day.trim()
                    .parse::<std::num::NonZeroU64>()
                    .expect("BAD_ECON_PROFILE_DAY requires positive day numbers")
                    .get()
            })
            .collect()
    })
    .contains(&day)
}

impl crate::simulation::Simulation {
    pub fn benchmark_day(&mut self) -> Result<()> {
        let timed = self.market_profiling("BAD_ECON_PROFILE_DAY_SPAN");
        let previous = self.snapshot.produced;
        let window = timed
            .then(|| self.device.client.profile_start())
            .transpose()?;
        let result = self.advance();
        if let Some(window) = window {
            let duration = self.device.client.profile_end(window)?;
            let method = duration.timing_method();
            let elapsed = pollster::block_on(duration.resolve())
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
                elapsed.duration().as_nanos()
            );
        }
        result
    }
}
