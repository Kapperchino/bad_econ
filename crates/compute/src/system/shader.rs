mod rows;
use super::{FrameArg, FrameContents, Tiling};
use crate::{Device, memo::Memo};
pub use bad_econ_macros::{ShaderInput, ShaderRecord};
use bad_econ_shader::{Access, Metal, Parameter};
pub use bad_econ_shader::{BinaryOperator, Builder, Config, Operand, Target, Value};
use cubecl::{
    ir::{
        AddressType,
        metadata::Info,
        settings::{ExecutionMode, KernelSettings},
    },
    prelude::*,
};
use cubecl_runtime::{
    kernel::{BufferIOAttr, CubeKernel, KernelDefinition, KernelMetadata, PrecompiledSource},
    server::{KernelArguments, MetadataBindingInfo},
};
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
                    eprintln!("Naga could not compile {name}, using CubeCL. {error:#}");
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
    id: KernelId,
}

impl Kernel {
    fn new(metal: Metal, width: u32) -> Self {
        let digest: [u8; 32] = Sha256::digest(metal.source.as_bytes()).into();
        let id = KernelId::new::<Self>()
            .with_cube_dim(CubeDim::new_1d(width).into())
            .with_info(digest);
        Self {
            metal: Arc::new(metal),
            id,
        }
    }
}

impl KernelMetadata for Kernel {
    fn id(&self) -> KernelId {
        self.id.clone()
    }

    fn address_type(&self) -> ElemType {
        AddressType::U32.unsigned_type()
    }
}

impl CubeKernel for Kernel {
    fn define(&self) -> KernelDefinition {
        let settings =
            KernelSettings::new(self.id.cube_dim(), ExecutionMode::Checked, AddressType::U32)
                .kernel_name(&self.metal.entry);
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }

    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: self.metal.source.clone(),
            entrypoint_name: self.metal.entry.clone(),
            lang: "msl",
        })
    }
}

pub struct Prepared {
    kernel: Kernel,
    frame: FrameContents,
}

impl Prepared {
    pub(super) fn launch(self, device: &Device, tiling: &Tiling, label: impl FnOnce() -> String) {
        let workload = tiling.workload();
        let count = CubeCount::Static(workload.groups as u32, 1, 1);
        let mut metadata = self
            .frame
            .buffers
            .iter()
            .map(|buffer| buffer.size_in_used() as u32)
            .chain(self.frame.scalars.words);
        let info = std::iter::from_fn(|| {
            let low = metadata.next()?;
            let high = metadata.next().unwrap_or_default();
            Some(u64::from(low) | (u64::from(high) << 32))
        })
        .collect();
        let arguments = self
            .frame
            .buffers
            .into_iter()
            .zip(&self.kernel.metal.access)
            .fold(KernelArguments::new(), |args, (binding, access)| {
                let io = match access {
                    Access::Read => BufferIOAttr::ReadOnly,
                    Access::Write => BufferIOAttr::WriteOnly,
                    Access::ReadWrite => BufferIOAttr::ReadWrite,
                    Access::Unused => BufferIOAttr::Dead,
                };
                args.with_buffer_io(binding, io)
            });
        let arguments = arguments.with_info(MetadataBindingInfo::custom(info));
        let notice = device.meter.notice(label);
        device.meter.measure(device, notice, workload, || {
            device
                .client
                .launch(Box::new(self.kernel), count, arguments);
        });
    }
}
