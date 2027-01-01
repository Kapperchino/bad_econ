//! The half of Metal's compilation that needs the server: the kernels the shelf
//! holds, and the pipelines it hands out.

use crate::compute::artifact::{MetalArtifact, MetalArtifactCompiler};
use crate::compute::shelf::Shelf;
use crate::memory::MetalResource;
use bad_econ_schedule::{ConstantBuffers, Touch};
use bad_econ_timing::{Effort, Log};
use cubecl_core::prelude::*;
use cubecl_opt::analyses::constant_writes::touch;
use cubecl_server::compiler::{ArtifactId, CompilationError, CompilationTarget, TargetInfo};
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl_server::kernel::BufferIOAttr;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputePipelineState, MTLSize};
use std::sync::Arc;

/// A compute pipeline and what launching it needs.
#[derive(Debug, Clone)]
pub struct MetalCompiledKernel {
    pub(crate) probe: Arc<super::lanes::Probe>,
    pub(crate) pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(crate) cube_dim: CubeDim,
    /// What the kernel does with each buffer binding, by buffer position --
    /// the compiler's answer, carried here because on a cache hit nothing
    /// else of the compilation survives. `None` for entries persisted before
    /// the answer existed, which the launch path reads as every buffer both
    /// read and written.
    pub(crate) io: Option<Arc<[BufferIOAttr]>>,
    pub(crate) constants: Arc<ConstantBuffers>,
}

impl MetalCompiledKernel {
    /// The threadgroup every dispatch of the kernel runs: its cube dim.
    pub(crate) fn threads_per_threadgroup(&self) -> MTLSize {
        MTLSize {
            width: self.cube_dim.x as usize,
            height: self.cube_dim.y as usize,
            depth: self.cube_dim.z as usize,
        }
    }

    pub(crate) fn touches(&self, buffers: &[MetalResource]) -> Vec<Touch> {
        buffers
            .iter()
            .enumerate()
            .filter_map(|(index, resource)| {
                let io = self
                    .io
                    .as_ref()
                    .and_then(|io| io.get(index).copied())
                    .unwrap_or(BufferIOAttr::ReadWrite);
                touch(&self.constants, index, io, resource.span())
            })
            .collect()
    }
}

/// Hands out Metal pipelines for one device, from the shelf when it holds the
/// kernel and from [`MetalArtifactCompiler`] when it does not.
#[derive(Debug)]
pub struct MetalPipelines {
    compiler: MetalArtifactCompiler,
    shelf: Option<Shelf>,
}

impl MetalPipelines {
    pub fn new(compiler: MetalArtifactCompiler) -> Self {
        let threads = CubeClRuntimeConfig::get().compilation.parallelism();
        Self {
            shelf: Shelf::open(compiler.pipelines(), threads),
            compiler,
        }
    }
}

impl CompilationTarget for MetalPipelines {
    type Compiler = MetalArtifactCompiler;
    type Loaded = MetalCompiledKernel;

    fn info(&self) -> TargetInfo<'_, MetalArtifactCompiler> {
        TargetInfo {
            compiler: &self.compiler,
            persists: self.shelf.is_some(),
            compilation_scope: None,
        }
    }

    fn stored(&mut self, id: &ArtifactId<()>) -> Option<MetalArtifact> {
        let shelf = self.shelf.as_mut()?;
        let kernel = Log::compiling(
            id.kernel.type_name(),
            || shelf.take(&id.kernel),
            |kernel| kernel.as_ref().map(|_| Effort::Loading),
        )?;
        Some(MetalArtifact::Stored(kernel))
    }

    fn load(
        &mut self,
        _id: &ArtifactId<()>,
        artifact: &MetalArtifact,
    ) -> Result<MetalCompiledKernel, CompilationError> {
        match artifact {
            MetalArtifact::Stored(kernel) | MetalArtifact::Compiled { kernel, .. } => {
                Ok(kernel.clone())
            }
        }
    }

    fn store(
        &mut self,
        id: &ArtifactId<()>,
        artifact: MetalArtifact,
        _source: Option<&str>,
    ) -> bool {
        match (self.shelf.as_mut(), artifact) {
            (Some(shelf), MetalArtifact::Compiled { entry, .. }) => shelf.keep(&id.kernel, entry),
            (None, _) | (_, MetalArtifact::Stored(_)) => false,
        }
    }
}
