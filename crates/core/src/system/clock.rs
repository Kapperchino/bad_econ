use super::{StandIn, StandIns, SystemParam, Unit};
use crate::table::{At, Extents, Key};
use bad_econ_compute::kernel::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moment {
    pub seed: u64,
    pub day: u32,
    pub phase: u32,
    pub round: u32,
}

#[derive(KernelType, KernelArgs, Clone)]
#[expand(derive(Clone))]
pub struct ClockInput {
    pub day: u32,
    pub phase: u32,
    pub round: u32,
    pub seed_low: u32,
    pub seed_high: u32,
    #[fixed]
    pub extents: Extents,
}

impl ClockInput {
    pub fn stand_ins() -> StandIns {
        StandIns::Known(vec![StandIn::new::<Self>(
            "",
            ClockInputCompilationArg {
                day: Default::default(),
                phase: Default::default(),
                round: Default::default(),
                seed_low: Default::default(),
                seed_high: Default::default(),
                extents: Extents::assumed(),
            },
        )])
    }
}

impl ClockInputLaunch {
    pub fn at(moment: Moment, extents: &Extents) -> Self {
        Self {
            day: moment.day,
            phase: moment.phase,
            round: moment.round,
            seed_low: moment.seed as u32,
            seed_high: (moment.seed >> u32::BITS) as u32,
            extents: extents.clone(),
        }
    }
}

#[derive(KernelType, Clone)]
#[expand(derive(Clone))]
pub struct Clock {
    input: ClockInput,
}

#[device_fn]
impl Clock {
    pub fn over(input: &ClockInput) -> Clock {
        Clock {
            input: input.clone(),
        }
    }

    pub fn day(&self) -> u32 {
        self.input.day
    }

    pub fn phase(&self) -> u32 {
        self.input.phase
    }

    pub fn round(&self) -> u32 {
        self.input.round
    }

    pub fn slot<K: Key>(&self) -> At<K> {
        At::<K>::new(self.input.day % comptime!(self.input.extents.count(K::COUNT)))
    }
}

impl SystemParam for Clock {
    fn stand_ins() -> StandIns {
        ClockInput::stand_ins()
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Clock::__expand_over(unit.scope, &unit.arguments.read::<ClockInput>(""))
    }
}
