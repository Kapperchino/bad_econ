mod array;
mod instruction;
mod iteration;
mod launch;
mod lower;
mod scalar;
mod scope;
pub use array::*;
pub use bad_econ_macros::{KernelArgs, KernelType, MutableValue, device_fn};
pub use instruction::{KernelBuiltin, KernelElement, KernelValue};
pub use iteration::*;
pub use launch::*;
pub use scalar::*;
pub use scope::*;

pub mod prelude {
    pub use super::*;
    pub use crate::runtime::Handle as BufferBinding;
    pub use crate::unexpanded;
}
#[macro_export]
macro_rules! unexpanded {
    () => {
        panic!("GPU operation outside shader generation")
    };
}

pub trait KernelType {
    type ExpandType: Symbol;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Capture {
    Read,
    Local,
    Declare,
    Alias,
}

pub trait Symbol: Sized {
    fn capture(&self, scope: &Scope, mode: Capture) -> Self;
}

pub trait Assign: Sized {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self);
}

pub trait IntoExpand {
    type Expand;
    fn into_expand(self, scope: &Scope) -> Self::Expand;
}

pub type ComptimeOption<T> = Option<T>;
pub type ComptimeOptionExpand<T> = Option<<T as KernelType>::ExpandType>;
pub type ComptimeOptionArgs<T> = Option<T>;
pub type ComptimeOptionCompilationArg<T> = Option<T>;
impl<T: KernelType> KernelType for Option<T> {
    type ExpandType = Option<T::ExpandType>;
}
impl<T: Symbol> Symbol for Option<T> {
    fn capture(&self, scope: &Scope, mode: Capture) -> Self {
        self.as_ref().map(|v| v.capture(scope, mode))
    }
}
impl Symbol for () {
    fn capture(&self, _: &Scope, _: Capture) -> Self {}
}

impl Assign for () {
    fn __expand_assign_method(&mut self, _: &Scope, _: Self) {}
}
impl<T> Symbol for &T {
    fn capture(&self, _: &Scope, _: Capture) -> Self {
        self
    }
}

pub type DeviceValue<T> = <T as KernelType>::ExpandType;
