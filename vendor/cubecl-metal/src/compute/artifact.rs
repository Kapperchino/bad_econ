//! The half of Metal's compilation any thread can do: from a kernel to the
//! MSL, and the library and pipeline the device builds from it.

use crate::MetalCompiler;
use crate::compute::pipelines::MetalCompiledKernel;
use crate::compute::shelf::{Pipelines, Request, SourceHash};
use bad_econ_schedule::ConstantBuffers;
use bad_econ_timing::{Effort, Log};
use cubecl_common::{backtrace::BackTrace, hash::StableHasher};
use cubecl_core::{ir::DeviceProperties, prelude::*};
use cubecl_opt::analyses::constant_writes::constant_writes;
use cubecl_server::compiler::CompilationError;
use cubecl_server::compiler::{ArtifactCompiler, ArtifactId, CompilationRecording};
use cubecl_server::kernel::{BufferIOAttr, CompiledKernel, CubeKernel, DebugInformation};
use cubecl_server::logging::ServerLogger;
use cubecl_server::validation::{validate_cube_dim, validate_shared_memory, validate_units};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice,
    MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode, MTLPipelineOption,
};
use std::sync::Arc;

/// Has the device build pipelines from MSL.
///
/// The device is shared by every thread compiling at once: Metal's device
/// and the pipeline states it creates are thread-safe.
#[derive(Debug)]
pub(crate) struct PipelineBuilder {
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
}

/// Compiles kernels to MSL for one Metal device, and has the device build
/// their pipelines.
#[derive(Debug)]
pub struct MetalArtifactCompiler {
    pipelines: Arc<Pipelines>,
    properties: DeviceProperties,
    options: cubecl_cpp::shared::CompilationOptions,
}

impl MetalArtifactCompiler {
    pub(crate) fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        properties: DeviceProperties,
        options: cubecl_cpp::shared::CompilationOptions,
    ) -> Self {
        Self {
            pipelines: Arc::new(Pipelines::new(PipelineBuilder { device })),
            properties,
            options,
        }
    }

    /// The pipelines built so far, which every thread building more shares.
    pub(crate) fn pipelines(&self) -> &Arc<Pipelines> {
        &self.pipelines
    }
}

/// MSL ready for the driver to build a library from, with what launching it
/// needs: what the compilation store keeps for a kernel.
#[derive(Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq, Hash, Clone)]
pub struct MslCacheEntry {
    pub entrypoint_name: String,
    pub cube_dim: (u32, u32, u32),
    pub source: String,
    /// See [`MetalCompiledKernel::io`];
    /// defaulted for entries persisted before the field existed.
    #[serde(default)]
    pub io: Option<Vec<BufferIOAttr>>,
    #[serde(default)]
    pub constants: ConstantBuffers,
}

pub struct LoweredKernel {
    kernel: CompiledKernel<MetalCompiler>,
    constants: ConstantBuffers,
}

/// A kernel's pipeline, and what the store keeps of it when it holds nothing yet.
#[derive(Debug)]
pub enum MetalArtifact {
    Stored(MetalCompiledKernel),
    Pending(Arc<Request>),
    Compiled {
        entry: MslCacheEntry,
        kernel: MetalCompiledKernel,
    },
}

fn name_by_source(kernel: &mut CompiledKernel<MetalCompiler>) {
    let base = kernel
        .entrypoint_name
        .rsplit_once('_')
        .filter(|(_, suffix)| suffix.len() == 8 && u32::from_str_radix(suffix, 16).is_ok());
    let signature = format!("[[kernel]] void {}(", kernel.entrypoint_name);
    let parts = kernel.source.split_once(&signature);
    if let (Some(_), Some((base, _)), Some((before, after))) = (&kernel.repr, base, parts) {
        let hash = StableHasher::hash_one(&(before, after));
        let symbol = format!("{base}_{hash:032x}");
        let start = before.len() + "[[kernel]] void ".len();
        kernel
            .source
            .replace_range(start..start + kernel.entrypoint_name.len(), &symbol);
        kernel.entrypoint_name = symbol;
    }
}

impl ArtifactCompiler for MetalArtifactCompiler {
    type Variant = ();
    type Lowered = LoweredKernel;
    type Artifact = MetalArtifact;

    fn lower(
        &self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
        recording: &mut CompilationRecording,
        logger: &ServerLogger,
    ) -> Result<Self::Lowered, LaunchError> {
        validate_cube_dim(&self.properties, &id.kernel)?;
        validate_units(&self.properties, &id.kernel)?;

        log::trace!("Compiling kernel to MSL");

        let mut constants = ConstantBuffers::default();
        let mut lowered = Log::compiling(
            id.kernel.type_name(),
            || {
                CompiledKernel::lower(kernel, recording, |definition| {
                    constants = constant_writes(&definition.body);
                    let mut compiled = CompiledKernel::compile(
                        kernel,
                        definition,
                        &mut MetalCompiler::default(),
                        &self.options,
                    )?;
                    name_by_source(&mut compiled);
                    Ok(compiled)
                })
            },
            |_| Some(Effort::Translating),
        )?;

        if logger.compilation_source_activated() {
            lowered.debug_info = Some(DebugInformation::new("msl", id.kernel.clone()));
        }
        logger.log_compilation(&lowered);

        // Checked before the driver builds a pipeline: Metal would reject the
        // kernel there anyway, but with an opaque compilation error instead of
        // a resource limit error.
        validate_shared_memory(
            &self.properties,
            lowered.repr.as_ref().map(|repr| repr.shared_memory_size),
        )?;

        Ok(LoweredKernel {
            kernel: lowered,
            constants,
        })
    }

    /// Has the device build the library and the pipeline too: the driver's
    /// compilation from MSL is most of what a Metal kernel costs.
    fn finalize(
        &self,
        id: &ArtifactId<()>,
        lowered: Self::Lowered,
    ) -> Result<MetalArtifact, LaunchError> {
        let LoweredKernel {
            kernel: mut lowered,
            constants,
        } = lowered;
        let cube_dim = lowered.cube_dim;
        let entry = MslCacheEntry {
            io: lowered.io.take(),
            entrypoint_name: lowered.entrypoint_name,
            cube_dim: (cube_dim.x, cube_dim.y, cube_dim.z),
            source: rewrite_atomics(&lowered.source),
            constants,
        };
        let kernel = Log::compiling(
            id.kernel.type_name(),
            || self.pipelines.compiled(SourceHash::of(&entry), &entry),
            |_| Some(Effort::Building),
        )?;
        Ok(MetalArtifact::Compiled { entry, kernel })
    }
}

impl PipelineBuilder {
    /// The device's name, which keeps MSL built for another GPU out of the store.
    pub(crate) fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Has the device build `entry`'s library and pipeline.
    pub(crate) fn build(
        &self,
        entry: &MslCacheEntry,
        cached: Option<SourceHash>,
    ) -> Result<MetalCompiledKernel, CompilationError> {
        let cube_dim = entry.cube_dim.into();
        let pipeline = self.create_pipeline(&entry.source, &entry.entrypoint_name, cube_dim)?;
        Ok(MetalCompiledKernel {
            probe: super::lanes::Probe::retain(entry, cached),
            pipeline,
            cube_dim,
            io: entry.io.clone().map(std::sync::Arc::from),
            constants: std::sync::Arc::new(entry.constants.clone()),
        })
    }

    /// Creates a compute pipeline from MSL source code.
    pub(crate) fn create_pipeline(
        &self,
        source: &str,
        entrypoint_name: &str,
        cube_dim: CubeDim,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, CompilationError> {
        objc2::rc::autoreleasepool(|_| {
            self.create_pipeline_inner(source, entrypoint_name, cube_dim)
        })
    }

    fn create_pipeline_inner(
        &self,
        source: &str,
        entrypoint_name: &str,
        cube_dim: CubeDim,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, CompilationError> {
        use objc2_metal::MTLDevice;

        let source_ns = NSString::from_str(source);

        // Safe math with precise functions, as CUDA, HIP and the CPU runtime compile: a product
        // fuses where the source calls `fma`, not wherever the driver finds one, and NaN and Inf
        // are kept. Fast math is the driver's default.
        let options = MTLCompileOptions::new();
        if objc2::available!(macos = 15.0, ios = 18.0, tvos = 18.0, visionos = 2.0) {
            options.setMathMode(MTLMathMode::Safe);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        } else {
            #[allow(deprecated)]
            options.setFastMathEnabled(false);
        }
        let library = self
            .device
            .newLibraryWithSource_options_error(&source_ns, Some(&options))
            .map_err(|err| CompilationError::Generic {
                reason: format!("Failed to compile MSL: {:?}", err.localizedDescription()),
                backtrace: BackTrace::capture(),
            })?;

        let entrypoint_ns = NSString::from_str(entrypoint_name);
        let function = library.newFunctionWithName(&entrypoint_ns).ok_or_else(|| {
            CompilationError::Generic {
                reason: format!("Function '{}' not found in library", entrypoint_name),
                backtrace: BackTrace::capture(),
            }
        })?;

        // Every pipeline can be replayed from an indirect command buffer, which
        // is what a captured graph is: whether a launch ends up in one is not
        // known when its kernel is compiled.
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        descriptor.setSupportIndirectCommandBuffers(true);
        let pipeline = self
            .device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|err| CompilationError::Generic {
                reason: format!(
                    "Failed to create compute pipeline: {:?}",
                    err.localizedDescription()
                ),
                backtrace: BackTrace::capture(),
            })?;

        // A kernel's register and shared-memory use can cap its threadgroup size below the
        // device limit; exceeding it fails the dispatch on the GPU, so reject it at compile time.
        let max_units = pipeline.maxTotalThreadsPerThreadgroup();
        let requested = (cube_dim.x as usize) * (cube_dim.y as usize) * (cube_dim.z as usize);
        if requested > max_units {
            return Err(CompilationError::Generic {
                reason: format!(
                    "Cube dim {}x{}x{} ({requested} units) exceeds this kernel's limit of \
                     {max_units} threads per threadgroup",
                    cube_dim.x, cube_dim.y, cube_dim.z
                ),
                backtrace: BackTrace::capture(),
            });
        }

        Ok(pipeline)
    }
}

fn identifier_counts(source: &str) -> std::collections::HashMap<&str, usize> {
    let mut counts = std::collections::HashMap::new();
    for word in source
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .filter(|word| !word.is_empty())
    {
        *counts.entry(word).or_default() += 1;
    }
    counts
}

fn rewrite_atomics(source: &str) -> String {
    let counts = source
        .contains(" = atomic_exchange_explicit(")
        .then(|| identifier_counts(source));
    let mut output = String::with_capacity(source.len() + 512);
    for line in source.split_inclusive('\n') {
        let store = line
            .trim_start()
            .strip_prefix("uint32_t const ")
            .and_then(|rest| {
                let (name, arguments) = rest.split_once(" = atomic_exchange_explicit(")?;
                (counts.as_ref()?.get(name) == Some(&1)).then_some(arguments)
            });
        match store {
            Some(arguments) => {
                output.push_str("atomic_store_explicit(");
                output.push_str(arguments.trim_end());
                output.push('\n');
            }
            None => output.push_str(line),
        }
    }
    let communicates = output.contains("threadgroup_barrier")
        || output.contains("atomic_compare_exchange")
        || output.contains("atomic_fetch_min");
    let device_load = match communicates {
        true => "atomic_load_explicit(p, memory_order_relaxed)",
        false => "*reinterpret_cast<device T*>(p)",
    };
    let helpers = format!(
        "template<typename T> inline T plain_load(device atomic<T>* p, memory_order) {{ return {device_load}; }}\n\
         template<typename T> inline T plain_load(const device atomic<T>* p, memory_order) {{ return *reinterpret_cast<const device T*>(p); }}\n\
         template<typename T> inline T plain_load(threadgroup atomic<T>* p, memory_order) {{ return atomic_load_explicit(p, memory_order_relaxed); }}\n"
    );
    let output = output.replace("atomic_load_explicit(", "plain_load(");
    match output
        .find("using namespace metal;\n")
        .filter(|_| output.contains("plain_load("))
    {
        Some(at) => {
            let split = at + "using namespace metal;\n".len();
            format!("{}{}{}", &output[..split], helpers, &output[split..])
        }
        None => output,
    }
}
