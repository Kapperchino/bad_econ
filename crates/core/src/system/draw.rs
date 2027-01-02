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

#[device_fn]
pub fn mix(mut value: u32) -> u32 {
    value = (value ^ (value >> 16)) * 0x85ebca6bu32;
    value = (value ^ (value >> 13)) * 0xc2b2ae35u32;
    value ^ (value >> 16)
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
        self.unit_for_subject(self.subject, index)
    }

    pub fn unit_for_subject(&self, subject: u32, index: u32) -> f32 {
        f32::cast_from(self.for_subject(subject, index) >> comptime!(u32::BITS - UNIT_BITS))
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

#[cfg(test)]
mod tests {
    use super::{Draw, Purpose};
    use crate::{
        model::prelude::*,
        system, table,
        testing::device,
        world::{TableStore, World},
    };
    use anyhow::Result;

    struct Lottery;

    impl Purpose for Lottery {
        const NAME: &'static str = "lottery";
    }

    #[table]
    pub struct Ticket {
        word: u32,
        unit: f32,
        other: f32,
        next: f32,
    }

    #[system(over = Ticket)]
    fn choose(mut ticket: TicketRow, draw: Draw<Lottery>) {
        let other = ticket.id().row() ^ 1;
        ticket.set_word(draw.word(0));
        ticket.set_unit(draw.unit(0));
        ticket.set_other(draw.unit_for_subject(other, 0));
        ticket.set_next(draw.unit_for_subject(other, 1));
    }

    fn draws(width: u32, seed: u64, day: u32) -> Result<Vec<u32>> {
        let device = device(width)?;
        let count = 1026;
        let mut world = World::holding(&device, [TableStore::cleared::<Ticket>(&device, count)]);
        world.moment.seed = seed;
        world.moment.day = day;
        world.play().run(choose);
        let tickets = world.read::<Ticket>()?;
        for row in 0..count {
            let unit = tickets.unit(row);
            assert!((0.0..1.0).contains(&unit));
            assert_eq!(unit, (tickets.word(row) >> 8) as f32 / 16_777_216.0);
            assert_eq!(tickets.other(row), tickets.unit(row ^ 1));
        }
        assert!((0..count).any(|row| tickets.next(row) != tickets.other(row)));
        Ok((0..count).map(|row| tickets.word(row)).collect())
    }

    #[test]
    fn subject_draws_replay_across_workgroups_and_concurrent_launches_on_gpu() -> Result<()> {
        let expected = draws(64, 42, 9)?;
        assert_eq!(expected, draws(128, 42, 9)?);
        assert_ne!(expected, draws(64, 42, 10)?);
        assert_ne!(expected, draws(64, 43, 9)?);
        assert_ne!(expected, draws(64, 42 + (1 << 32), 9)?);
        std::thread::scope(|scope| -> Result<()> {
            let workers = (0..4)
                .map(|seed| scope.spawn(move || draws(64, seed, 9)))
                .collect::<Vec<_>>();
            for (seed, worker) in workers.into_iter().enumerate() {
                assert_eq!(
                    worker.join().expect("draw worker")?,
                    draws(128, seed as u64, 9)?
                );
            }
            Ok(())
        })
    }
}
