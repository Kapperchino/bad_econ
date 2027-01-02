use super::{Record, Words};
use crate::system::{StandIn, StandIns, SystemParam, Unit};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::system::FrameArg;
use std::{cell::Ref, marker::PhantomData};

#[derive(KernelType, KernelArgs, FrameArg, Clone)]
#[expand(derive(Clone))]
pub struct StreamInput {
    pub words: Words,
    pub capacity: u32,
    pub flags: u32,
    pub count_word: u32,
    pub base: u32,
}

impl StreamInput {
    pub fn stand_ins(record: &str) -> StandIns {
        StandIns::Known(vec![StandIn::new::<Self>(
            record,
            StreamInputCompilationArg {
                words: Words::standing(),
                capacity: Default::default(),
                flags: Default::default(),
                count_word: Default::default(),
                base: Default::default(),
            },
        )])
    }
}

impl StreamInputExpand {
    pub fn record<R: Record>(unit: &Unit<'_>) -> R::ExpandType {
        let stream = unit.arguments.read::<StreamInput>(unit.streams.input());
        R::__expand_load(
            unit.scope,
            &stream.words,
            stream.capacity,
            unit.place().item,
        )
    }

    fn emitted<'a>(unit: &Unit<'a>, record: &'static str) -> Ref<'a, Self> {
        unit.arguments
            .read::<StreamInput>(unit.streams.emitted(record))
    }
}

#[derive(KernelType)]
pub struct Emit<R: 'static> {
    words: Words,
    capacity: u32,
    flags: u32,
    slot: u32,
    #[fixed]
    record: PhantomData<R>,
}

#[device_fn]
impl<R: Record> Emit<R> {
    pub fn over(stream: &StreamInput, slot: u32) -> Emit<R> {
        Emit::<R> {
            words: stream.words.clone(),
            capacity: stream.capacity,
            flags: stream.flags,
            slot,
            record: comptime!(PhantomData),
        }
    }

    #[allow(dead_code)]
    fn open(stream: &StreamInput, slot: u32) -> Emit<R> {
        let mut output = Emit::<R>::over(stream, slot);
        output.words.set(slot, 0);
        output
    }

    pub fn emit(&mut self, record: R) {
        self.words.set(self.slot, 1);
        let mut records = self.words.window(self.flags);
        R::store(&mut records, self.capacity, self.slot, record);
    }
}

impl<R: Record> SystemParam for Emit<R> {
    fn stand_ins() -> StandIns {
        StreamInput::stand_ins(R::NAME)
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let stream = StreamInputExpand::emitted(unit, R::NAME);
        let slot = unit.place().item;
        match unit.spec.visits_all_rows() {
            Some(_) => Emit::<R>::__expand_open(unit.scope, &stream, slot),
            None => Emit::<R>::__expand_over(unit.scope, &stream, slot),
        }
    }
}
