use crate::table::{Column, ColumnLoad};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::{
    storage::tiles::Words,
    system::{AsBufferArg, Resource},
};
use std::marker::PhantomData;

pub trait Numbers: Clone + Send + Sync + 'static {
    type Number: Column;
}

#[derive(KernelType, KernelArgs, Clone)]
#[expand(derive(Clone))]
pub struct Lookup<N: Numbers> {
    words: Words,
    #[fixed]
    numbers: PhantomData<N>,
}

impl<N: Numbers> Resource for Lookup<N> {
    const NAME: &'static str = "lookup";

    fn standing() -> Option<Self::CompilationArg> {
        Some(LookupCompilationArg {
            words: Words::standing(),
            numbers: PhantomData,
        })
    }
}

impl<N: Numbers> Lookup<N> {
    pub fn over(numbers: &GpuBuffer) -> LookupLaunch<N> {
        LookupLaunch {
            words: numbers.buffer_arg(),
            numbers: PhantomData,
        }
    }
}

#[device_fn]
impl<N: Numbers> Lookup<N> {
    pub fn at(&self, index: u32) -> N::Number {
        N::Number::load(&self.words, index * comptime!(N::Number::WORDS as u32))
    }
}
