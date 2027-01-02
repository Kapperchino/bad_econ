use super::{ClockInput, StandIns, SystemParam, Unit};
use bad_econ_compute::kernel::prelude::*;
use std::marker::PhantomData;

const NAME_BASIS: u32 = 0x811c_9dc5;
const NAME_PRIME: u32 = 0x0100_0193;
const UNIT_BITS: u32 = 24;

pub trait Purpose: 'static {
    const NAME: &'static str;
}

pub fn name_seed(name: &str) -> u32 {
    name.bytes().fold(NAME_BASIS, |seed, byte| {
        (seed ^ u32::from(byte)).wrapping_mul(NAME_PRIME)
    })
}

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Mixed {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
}

#[device_fn]
impl Mixed {
    fn scaled(self) -> Mixed {
        Mixed {
            x: self.x * 1_664_525u32 + 1_013_904_223u32,
            y: self.y * 1_664_525u32 + 1_013_904_223u32,
            z: self.z * 1_664_525u32 + 1_013_904_223u32,
            w: self.w * 1_664_525u32 + 1_013_904_223u32,
        }
    }

    fn crossed(self) -> Mixed {
        let x = self.x + self.y * self.w;
        let y = self.y + self.z * x;
        let z = self.z + x * y;
        Mixed {
            x,
            y,
            z,
            w: self.w + y * z,
        }
    }

    fn shifted(self) -> Mixed {
        Mixed {
            x: self.x ^ (self.x >> 16),
            y: self.y ^ (self.y >> 16),
            z: self.z ^ (self.z >> 16),
            w: self.w ^ (self.w >> 16),
        }
    }
}

#[derive(KernelType)]
pub struct Draw<P: 'static> {
    subject: u32,
    day: u32,
    system: u32,
    purpose: u32,
    #[fixed]
    marker: PhantomData<P>,
}

crate::table::phantom_copy!(Draw, DrawExpand);

#[device_fn]
impl<P: Purpose> Draw<P> {
    pub fn over(clock: &ClockInput, subject: u32, #[comptime] system: u32) -> Draw<P> {
        Draw::<P> {
            subject,
            day: clock.day,
            system: clock.seed_low ^ comptime!(system),
            purpose: clock.seed_high ^ comptime!(name_seed(P::NAME)),
            marker: comptime!(PhantomData),
        }
    }

    pub fn word(&self, index: u32) -> u32 {
        self.for_subject(self.subject, index)
    }

    pub fn for_subject(&self, subject: u32, index: u32) -> u32 {
        let mixed = Mixed {
            x: subject,
            y: self.day,
            z: self.system,
            w: self.purpose + index * 0x9e37_79b9u32,
        };
        mixed.scaled().crossed().shifted().crossed().x
    }

    pub fn unit(&self, index: u32) -> f32 {
        f32::cast_from(self.word(index) >> comptime!(u32::BITS - UNIT_BITS))
            * comptime!(1.0 / (1u32 << UNIT_BITS) as f32)
    }

    pub fn below(&self, index: u32, limit: u32) -> u32 {
        u32::mul_hi(self.word(index), limit)
    }
}

impl<P: Purpose> SystemParam for Draw<P> {
    fn stand_ins() -> StandIns {
        ClockInput::stand_ins()
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let name = unit
            .spec
            .draws_with
            .as_ref()
            .filter(|alias| {
                unit.arguments.holds(alias.table)
                    || unit.spec.indexes.iter().any(|index| {
                        index.column.table == alias.table && unit.arguments.holds(&index.label())
                    })
            })
            .map_or(unit.spec.name, |alias| alias.name);
        Draw::<P>::__expand_over(
            unit.scope,
            &unit.arguments.read::<ClockInput>(""),
            unit.place().item,
            name_seed(name),
        )
    }
}
