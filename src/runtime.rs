use crate::domain::*;
use serde::{Deserialize, Serialize};
use std::{
    fmt::Display,
    sync::OnceLock,
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub enum SimulationCommand {
    Pause,
    Resume,
    AdvanceDay,
    Reset(Box<Scenario>),
    Restore(Box<Checkpoint>),
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuntimeState {
    Paused,
    Running,
    Advancing(Phase),
    Fault {
        last_audited_day: u64,
        message: String,
    },
}
impl RuntimeState {
    pub fn operational(&self) -> anyhow::Result<()> {
        match self {
            Self::Fault { .. } => Err(anyhow::anyhow!("reset or restore the faulted simulation")),
            Self::Paused | Self::Running | Self::Advancing(_) => Ok(()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhaseTiming {
    pub phase: Phase,
    pub milliseconds: f64,
    pub events: usize,
    pub frontier_depth: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileChannel {
    Stages,
    Commercial,
    Freight,
    Frozen,
    Device,
    Submission,
    Supply,
    Recovery,
    Graphs,
    Registry,
    PhaseHashes,
    DaySpan,
    StapleProcurement,
    StapleSupply,
    StapleProduction,
    StapleHouseholds,
}

impl ProfileChannel {
    const ALL: [Self; 16] = [
        Self::Stages,
        Self::Commercial,
        Self::Freight,
        Self::Frozen,
        Self::Device,
        Self::Submission,
        Self::Supply,
        Self::Recovery,
        Self::Graphs,
        Self::Registry,
        Self::PhaseHashes,
        Self::DaySpan,
        Self::StapleProcurement,
        Self::StapleSupply,
        Self::StapleProduction,
        Self::StapleHouseholds,
    ];

    pub const fn variable(self) -> &'static str {
        match self {
            Self::Stages => "BAD_ECON_PROFILE_STAGES",
            Self::Commercial => "BAD_ECON_PROFILE_COMMERCIAL",
            Self::Freight => "BAD_ECON_PROFILE_FREIGHT",
            Self::Frozen => "BAD_ECON_PROFILE_FROZEN",
            Self::Device => "BAD_ECON_PROFILE_DEVICE",
            Self::Submission => "BAD_ECON_PROFILE_SUBMISSION",
            Self::Supply => "BAD_ECON_PROFILE_SUPPLY",
            Self::Recovery => "BAD_ECON_PROFILE_RECOVERY",
            Self::Graphs => "BAD_ECON_PROFILE_GRAPHS",
            Self::Registry => "BAD_ECON_PROFILE_REGISTRY",
            Self::PhaseHashes => "BAD_ECON_PROFILE_PHASE_HASHES",
            Self::DaySpan => "BAD_ECON_PROFILE_DAY_SPAN",
            Self::StapleProcurement => "BAD_ECON_PROFILE_STAPLE_PROCUREMENT",
            Self::StapleSupply => "BAD_ECON_PROFILE_STAPLE_SUPPLY",
            Self::StapleProduction => "BAD_ECON_PROFILE_STAPLE_PRODUCTION",
            Self::StapleHouseholds => "BAD_ECON_PROFILE_STAPLE_HOUSEHOLDS",
        }
    }

    const fn bit(self) -> u32 {
        1 << self as u32
    }

    pub fn enabled(self) -> bool {
        static CHANNELS: OnceLock<u32> = OnceLock::new();
        let channels = CHANNELS.get_or_init(|| {
            Self::ALL
                .into_iter()
                .filter(|channel| std::env::var_os(channel.variable()).is_some())
                .fold(0, |channels, channel| channels | channel.bit())
        });
        channels & self.bit() != 0
    }

    pub fn on_day(self, day: u64) -> bool {
        profiling_day(day) && self.enabled()
    }
}

pub fn profiling_day(day: u64) -> bool {
    static DAYS: OnceLock<Vec<u64>> = OnceLock::new();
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

pub fn warehouse_layout() -> crate::domain::wholesale::WarehouseLayout {
    static LAYOUT: OnceLock<crate::domain::wholesale::WarehouseLayout> = OnceLock::new();
    *LAYOUT.get_or_init(
        || match std::env::var("BAD_ECON_WAREHOUSE_LAYOUT").as_deref() {
            Ok("contiguous") => crate::domain::wholesale::WarehouseLayout::Contiguous,
            _ => crate::domain::wholesale::WarehouseLayout::Linked,
        },
    )
}

#[derive(Clone, Copy, Debug)]
pub enum StageTimer {
    Running { started: Instant },
    Silent,
}

impl StageTimer {
    pub fn start(channel: ProfileChannel) -> Self {
        match channel.enabled() {
            true => Self::running(),
            false => Self::Silent,
        }
    }

    pub fn on_day(channel: ProfileChannel, day: u64) -> Self {
        match channel.on_day(day) {
            true => Self::running(),
            false => Self::Silent,
        }
    }

    fn running() -> Self {
        Self::Running {
            started: Instant::now(),
        }
    }

    pub fn restarted(self) -> Self {
        match self {
            Self::Running { .. } => Self::running(),
            Self::Silent => Self::Silent,
        }
    }

    pub fn is_running(self) -> bool {
        matches!(self, Self::Running { .. })
    }

    pub fn elapsed(self) -> Option<Duration> {
        match self {
            Self::Running { started } => Some(started.elapsed()),
            Self::Silent => None,
        }
    }

    pub fn synced(self, device: &crate::simulation::Device) -> anyhow::Result<Self> {
        match self {
            Self::Running { .. } => device.sync().map(|_| self),
            Self::Silent => Ok(self),
        }
    }

    pub fn trace(self, emit: impl FnOnce(f64)) {
        if let Some(elapsed) = self.elapsed() {
            emit(elapsed.as_secs_f64() * 1000.0);
        }
    }

    pub fn report(self, label: impl Display) {
        self.trace(|milliseconds| eprintln!("{label} {milliseconds:.3}"));
    }

    pub fn lap(&mut self, label: impl Display) {
        self.report(label);
        *self = self.restarted();
    }
}
