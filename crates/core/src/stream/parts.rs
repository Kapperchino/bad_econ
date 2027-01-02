use super::{Record, Words};
use crate::system::{ConfigId, Sharing, SystemParam, Unit};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::{
    Device,
    system::{AsBufferArg, Binding, BoundArgument, ResourceId, ResourceTouch},
};
use std::marker::PhantomData;

#[derive(KernelType, KernelArgs)]
pub struct PartInput {
    words: Words,
    parts: u32,
}

#[derive(KernelType)]
pub struct Part<R: Record> {
    pub value: R,
}

#[device_fn]
impl<R: Record> Part<R> {
    pub fn of(input: &PartInput, part: u32) -> Part<R> {
        Part::<R> {
            value: R::load(&input.words, input.parts, part),
        }
    }
}

impl<R: Record> Part<R> {
    fn source() -> ConfigId {
        ConfigId::of::<Self>()
    }
}

impl<R: Record> SystemParam for Part<R> {
    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch {
            id: ResourceId { name: R::NAME },
            source: Some(Self::source()),
            sharing: Sharing::Read,
            bindings: 1,
        }]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let input = unit.arguments.read::<PartInput>(R::NAME);
        Part::<R>::__expand_of(unit.scope, &input, unit.place().part)
    }
}

pub struct Parts<R> {
    words: GpuBuffer,
    count: usize,
    record: PhantomData<R>,
}

impl<R: Record> Parts<R> {
    pub fn new(device: &Device, parts: &[R::Host]) -> Self {
        Self {
            words: device.tensor(&R::encode(parts, parts.len().max(1))),
            count: parts.len(),
            record: PhantomData,
        }
    }

    pub fn input(&self) -> PartInputLaunch {
        PartInputLaunch {
            words: self.words.buffer_arg(),
            parts: self.count.max(1) as u32,
        }
    }

    pub fn binding(&self) -> Binding<'_> {
        Binding::bound(Part::<R>::source(), || {
            BoundArgument::new::<PartInput>(R::NAME, self.input())
        })
    }
}
