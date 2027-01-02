use super::{Record, StreamInput, Words};
use crate::system::{StandIns, SystemParam, Unit};
use bad_econ_compute::kernel::prelude::*;
use std::marker::PhantomData;

#[derive(KernelType)]
pub struct Records<R: 'static> {
    words: Words,
    capacity: u32,
    #[fixed]
    record: PhantomData<R>,
}

#[device_fn]
impl<R: Record> Records<R> {
    pub fn over(stream: &StreamInput) -> Records<R> {
        Records::<R> {
            words: stream.words.clone(),
            capacity: stream.capacity,
            record: comptime!(PhantomData),
        }
    }

    pub fn at(&self, row: u32) -> R {
        R::load(&self.words, self.capacity, row)
    }
}

impl<R: Record> SystemParam for Records<R> {
    fn looks() -> Vec<&'static str> {
        vec![R::NAME]
    }

    fn stand_ins() -> StandIns {
        StreamInput::stand_ins(R::NAME)
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let label = unit.streams.looked(R::NAME);
        Records::<R>::__expand_over(unit.scope, &unit.arguments.read::<StreamInput>(label))
    }
}
