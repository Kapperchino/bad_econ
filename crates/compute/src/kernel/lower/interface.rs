use super::{Blocks, Expr, SITE};
use crate::kernel::{KernelElement, KernelLayout};
use naga::{
    AddressSpace, ArraySize, Binding, BuiltIn, EntryPoint, Expression, Function, FunctionArgument,
    GlobalVariable, Handle, Module, ResourceBinding, Scalar, ShaderStage, StorageAccess, Type,
    TypeInner, VectorSize,
};
use std::num::NonZeroU32;

#[derive(Default)]
pub(super) struct Interface {
    pub module: Module,
    pub buffers: Vec<Expr>,
}

impl Interface {
    fn ty(&mut self, inner: TypeInner) -> Handle<Type> {
        self.module.types.insert(Type { name: None, inner }, SITE)
    }

    pub fn element(&mut self, kind: KernelElement) -> Handle<Type> {
        self.ty(match kind {
            KernelElement::Scalar(scalar) => TypeInner::Scalar(scalar),
            KernelElement::Pair => Scalar::U32.to_inner_vector(VectorSize::Bi),
            KernelElement::Atomic => TypeInner::Atomic(Scalar::U32),
        })
    }

    fn array(&mut self, kind: KernelElement, size: ArraySize) -> Handle<Type> {
        let base = self.element(kind);
        let stride = self.module.types[base].inner.size(self.module.to_ctx());
        self.ty(TypeInner::Array { base, size, stride })
    }

    pub fn fixed(&mut self, kind: KernelElement, count: usize) -> Handle<Type> {
        let count = u32::try_from(count)
            .ok()
            .and_then(NonZeroU32::new)
            .expect("kernel array length must fit a nonzero u32");
        self.array(kind, ArraySize::Constant(count))
    }

    fn global(
        &mut self,
        code: &mut Blocks,
        ty: Handle<Type>,
        space: AddressSpace,
        binding: Option<ResourceBinding>,
    ) -> Expr {
        let variable = self.module.global_variables.append(
            GlobalVariable {
                name: None,
                space,
                binding,
                ty,
                init: None,
                memory_decorations: Default::default(),
            },
            SITE,
        );
        code.immediate(Expression::GlobalVariable(variable))
    }

    pub fn shared(&mut self, code: &mut Blocks, ty: Handle<Type>) -> Expr {
        self.global(code, ty, AddressSpace::WorkGroup, None)
    }

    fn storage(&mut self, code: &mut Blocks, ty: Handle<Type>, access: StorageAccess) -> Expr {
        let binding = ResourceBinding {
            group: 0,
            binding: self.buffers.len() as u32,
        };
        self.global(code, ty, AddressSpace::Storage { access }, Some(binding))
    }

    pub fn bind(
        &mut self,
        code: &mut Blocks,
        layout: KernelLayout,
        buffers: &[KernelElement],
    ) -> Expr {
        assert_eq!(buffers.len(), layout.buffers);
        for &kind in buffers {
            let ty = self.array(kind, ArraySize::Dynamic);
            let value = self.storage(code, ty, StorageAccess::LOAD | StorageAccess::STORE);
            self.buffers.push(value);
        }
        let ty = self.fixed(KernelElement::Scalar(Scalar::U32), layout.len().max(1));
        self.storage(code, ty, StorageAccess::LOAD)
    }

    pub fn builtin(&mut self, code: &mut Blocks, builtin: BuiltIn) -> Expr {
        let binding = Some(Binding::BuiltIn(builtin));
        let args = &mut code.function.arguments;
        let at = args
            .iter()
            .position(|arg| arg.binding == binding)
            .unwrap_or_else(|| {
                let ty = match builtin {
                    BuiltIn::WorkGroupId | BuiltIn::NumWorkGroups => {
                        self.ty(Scalar::U32.to_inner_vector(VectorSize::Tri))
                    }
                    _ => self.element(KernelElement::Scalar(Scalar::U32)),
                };
                let at = args.len();
                args.push(FunctionArgument {
                    name: None,
                    ty,
                    binding,
                });
                at
            });
        code.immediate(Expression::FunctionArgument(at as u32))
    }

    pub fn finish(mut self, function: Function, width: u32) -> Module {
        self.module.entry_points.push(EntryPoint {
            name: "run".to_owned(),
            stage: ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [width, 1, 1],
            workgroup_size_overrides: None,
            function,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });
        self.module
    }
}
