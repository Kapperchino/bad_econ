use crate::runtime::Grid;
mod rows;
use super::{FrameArg, FrameContents, Tiling};
use crate::kernel::prelude::*;
use crate::{Device, memo::Memo};
pub use bad_econ_macros::{ShaderInput, ShaderRecord};
pub use bad_econ_shader::{BinaryOperator, Builder, Config, Operand, Target, Value};
use bad_econ_shader::{Metal, Parameter};
pub use rows::{RelatedTable, RowProgram, RowTable};
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub trait ShaderInput: LaunchArg {
    type Fields: Clone + Ord;
    fn bind(input: &mut Self::RuntimeArg, frame: &mut FrameContents) -> Option<Self::Fields>;
}

impl ShaderInput for u32 {
    type Fields = Parameter;

    fn bind(input: &mut u32, frame: &mut FrameContents) -> Option<Parameter> {
        let slot = Parameter(frame.scalars.words.len().try_into().ok()?);
        Self::record(input, frame);
        Some(slot)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Variant<F> {
    fields: F,
    target: Target,
}

pub fn field<C, F: 'static, T: ShaderInput + 'static>(
    _field: fn(&C) -> &F,
    input: &mut dyn std::any::Any,
    frame: &mut FrameContents,
) -> Option<T::Fields>
where
    T::RuntimeArg: 'static,
{
    (std::any::TypeId::of::<F>() == std::any::TypeId::of::<T>()).then_some(())?;
    T::bind(input.downcast_mut()?, frame)
}

pub struct Shaders<F> {
    cache: Memo<Variant<F>, Option<Kernel>>,
}

impl<F: Clone + Ord> Shaders<F> {
    pub const fn new() -> Self {
        Self { cache: Memo::new() }
    }

    pub fn prepare(
        &self,
        name: &'static str,
        target: Target,
        frame: FrameContents,
        fields: F,
        build: impl FnOnce(&Builder, Config<F>),
    ) -> Option<Prepared> {
        let variant = Variant {
            fields: fields.clone(),
            target,
        };
        let shader = self.cache.get(variant, || {
            let code = Builder::new(target, frame.buffers.len(), frame.scalars.words.len());
            build(&code, Config { value: fields });
            match code.finish(name) {
                Ok(metal) => Some(Kernel::new(metal, target.width)),
                Err(error) => {
                    eprintln!(
                        "Naga could not compile {name}, using the general compiler. {error:#}"
                    );
                    None
                }
            }
        });
        let kernel = shader.as_ref().clone()?;
        Some(Prepared { kernel, frame })
    }
}

impl<F: Clone + Ord> Default for Shaders<F> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone)]
struct Kernel {
    metal: Arc<Metal>,
    id: [u8; 32],
    width: u32,
}
impl Kernel {
    fn new(metal: Metal, width: u32) -> Self {
        let id = Sha256::digest(metal.source.as_bytes()).into();
        Self {
            metal: Arc::new(metal),
            id,
            width,
        }
    }
}
pub struct Prepared {
    kernel: Kernel,
    frame: FrameContents,
}

impl Prepared {
    pub(super) fn launch(self, device: &Device, tiling: &Tiling, label: impl FnOnce() -> String) {
        let workload = tiling.workload();
        let count = Grid::Static(workload.groups as u32, 1, 1);
        let metadata = self
            .frame
            .buffers
            .iter()
            .map(|b| b.size_in_used() as u32)
            .chain(self.frame.scalars.words)
            .collect::<Vec<_>>();
        let notice = device.meter.notice(label);
        device.meter.measure(device, notice, workload, || {
            device.client.launch_metal(
                count,
                self.kernel.width,
                self.kernel.id,
                &self.kernel.metal,
                &self.frame.buffers,
                &metadata,
            );
        });
    }
}
