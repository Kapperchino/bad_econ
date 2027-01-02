use super::probes::{Probes, Recording};
use super::{Grid, Handle, Hardware, Memory, Properties};
use anyhow::{Context, Result};
use bad_econ_shader::Metal;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{ptr::NonNull, sync::Mutex};

pub type MetalBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(super) type Gpu = Retained<ProtocolObject<dyn MTLDevice>>;
type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
struct Submitted(Command);
unsafe impl Send for Submitted {}
impl Submitted {
    fn wait(&self) -> Result<()> {
        self.0.waitUntilCompleted();
        self.status()
    }
    fn span(&self) -> bad_econ_timing::DeviceSpan {
        self.wait().expect("timed Metal submission");
        let began = (self.0.GPUStartTime() * 1e9) as i64;
        let ended = (self.0.GPUEndTime() * 1e9) as i64;
        bad_econ_timing::DeviceSpan {
            began,
            ended: ended.max(began + 1),
        }
    }
    fn status(&self) -> Result<()> {
        match self.0.error() {
            Some(e) => Err(anyhow::anyhow!("Metal command failed: {e}")),
            None => Ok(()),
        }
    }
}
pub(crate) struct Download {
    submitted: Submitted,
    staging: MetalBuffer,
    size: usize,
}
unsafe impl Send for Download {}
impl Download {
    pub(super) fn wait(self) -> Result<Vec<u8>> {
        self.submitted.wait()?;
        Ok(unsafe {
            std::slice::from_raw_parts(self.staging.contents().cast::<u8>().as_ptr(), self.size)
        }
        .to_vec())
    }
}
pub(super) struct Pipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    layout: Layout,
    probes: Option<Probes>,
}
enum Layout {
    General,
    Specialized,
}
pub(super) struct Queue {
    gpu: Gpu,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pending: Mutex<Vec<Submitted>>,
}
impl Queue {
    pub fn new(gpu: Gpu) -> Result<Self> {
        let queue = gpu.newCommandQueue().context("Metal command queue")?;
        Ok(Self {
            gpu,
            queue,
            pending: Mutex::default(),
        })
    }
    pub fn properties(&self) -> Properties {
        Properties {
            hardware: Hardware {
                max_bindings: 30,
                plane_size_min: 32,
                plane_size_max: 32,
                num_streaming_multiprocessors: None,
                max_shared_memory_size: self.gpu.maxThreadgroupMemoryLength(),
            },
            memory: Memory {
                max_page_size: self.gpu.maxBufferLength() as u64,
            },
            subgroups: true,
            portable: false,
        }
    }
    pub fn empty(&self, size: u64) -> MetalBuffer {
        self.gpu
            .newBufferWithLength_options(size as usize, MTLResourceOptions::StorageModeShared)
            .expect("allocate GPU buffer")
    }
    fn command(&self) -> Command {
        self.queue.commandBuffer().expect("Metal command buffer")
    }
    fn submit(&self, cmd: Command) {
        let mut pending = self.pending.lock().unwrap();
        cmd.commit();
        pending.push(Submitted(cmd));
        if pending.len() >= 48 {
            Self::wait(&mut pending).expect("Metal submission");
        }
    }
    fn wait(pending: &mut Vec<Submitted>) -> Result<()> {
        if let Some(last) = pending.last() {
            last.0.waitUntilCompleted();
        }
        pending.drain(..).try_for_each(|cmd| cmd.status())
    }
    pub fn flush(&self) -> Result<()> {
        Ok(())
    }
    pub fn sync(&self) -> Result<()> {
        Self::wait(&mut self.pending.lock().unwrap())
    }
    pub fn write(&self, h: &Handle, bytes: &[u8]) {
        autoreleasepool(|_| {
            let target = h.metal().unwrap();
            let temp = self.empty(bytes.len() as u64);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    temp.contents().cast().as_ptr(),
                    bytes.len(),
                );
            }
            let command = self.command();
            let blit = command.blitCommandEncoder().expect("Metal upload");
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &temp,
                    0,
                    target.buffer,
                    target.range.start as usize,
                    bytes.len(),
                );
            }
            blit.endEncoding();
            self.submit(command);
        });
    }
    pub fn request(&self, h: &Handle) -> Result<Download> {
        autoreleasepool(|_| {
            let source = h.metal()?;
            let size = source.size() as usize;
            let temp = self.empty(source.size().max(4));
            let command = self.command();
            let blit = command.blitCommandEncoder().context("Metal readback")?;
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    source.buffer,
                    source.range.start as usize,
                    &temp,
                    0,
                    size,
                );
            }
            blit.endEncoding();
            self.submit(command.clone());
            Ok(Download {
                submitted: Submitted(command),
                staging: temp,
                size,
            })
        })
    }
    fn compile(&self, shader: &Metal, layout: Layout) -> Result<Pipeline> {
        autoreleasepool(|_| {
            let measured = match Recording::current() {
                Recording::Off => None,
                Recording::Lanes => Some(Probes::insert(
                    &shader.source,
                    &shader.entry,
                    shader.access.len() + 1,
                )?),
            };
            let source = measured.as_ref().map_or(&shader.source, |(_, code)| code);
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version3_0);
            if objc2::available!(macos = 15.0) {
                options.setMathMode(MTLMathMode::Safe);
                options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
            } else {
                #[allow(deprecated)]
                options.setFastMathEnabled(false);
            }
            let library = self
                .gpu
                .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let function = library
                .newFunctionWithName(&NSString::from_str(&shader.entry))
                .context("Metal compute entry")?;
            let state = self
                .gpu
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(Pipeline {
                state,
                layout,
                probes: measured.map(|(probes, _)| probes),
            })
        })
    }
    pub fn specialized(&self, shader: &Metal) -> Result<Pipeline> {
        self.compile(shader, Layout::Specialized)
    }
    pub fn general(&self, module: naga::Module, buffers: usize) -> Result<Pipeline> {
        self.compile(&Metal::compile(module, buffers)?, Layout::General)
    }
    pub fn run(
        &self,
        p: &Pipeline,
        grid: &Grid,
        width: u32,
        buffers: &[Handle],
        args: &[u32],
    ) -> Option<bad_econ_timing::DeviceSpan> {
        autoreleasepool(|_| {
            let cmd = self.command();
            let encoder = cmd.computeCommandEncoder().expect("Metal compute encoder");
            encoder.setComputePipelineState(&p.state);
            for (id, handle) in buffers.iter().enumerate() {
                let v = handle.metal().unwrap();
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(v.buffer), v.range.start as usize, id);
                }
            }
            let words = match p.layout {
                Layout::General => buffers
                    .iter()
                    .map(|b| b.size_in_used() as u32)
                    .chain(args.iter().copied())
                    .collect::<Vec<_>>(),
                Layout::Specialized => args.to_vec(),
            };
            let bytes = bytemuck::cast_slice::<_, u8>(&words);
            match bytes.len() {
                0..=4095 => {
                    let ptr = NonNull::from(bytes).cast();
                    unsafe {
                        encoder.setBytes_length_atIndex(ptr, bytes.len(), buffers.len());
                    }
                }
                _ => {
                    let storage = self.empty(bytes.len() as u64);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            storage.contents().cast().as_ptr(),
                            bytes.len(),
                        );
                        encoder.setBuffer_offset_atIndex(Some(&storage), 0, buffers.len());
                    }
                }
            }
            let counters = p.probes.as_ref().map(|probes| {
                let storage = self.empty((probes.words() * 4) as u64);
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(&storage), 0, buffers.len() + 1);
                }
                (probes, storage)
            });
            let size = MTLSize {
                width: width as usize,
                height: 1,
                depth: 1,
            };
            match grid {
                Grid::Static(x, y, z) => encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: *x as usize,
                        height: *y as usize,
                        depth: *z as usize,
                    },
                    size,
                ),
                Grid::Dynamic(h) => {
                    let v = h.metal().unwrap();
                    unsafe {
                        encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(v.buffer,v.range.start as usize,size);
                    }
                }
            }
            encoder.endEncoding();
            let timed = bad_econ_timing::Log::current().map(|_| Submitted(cmd.clone()));
            self.submit(cmd);
            if let Some((probes, counters)) = counters {
                self.sync().expect("Metal lane counts");
                probes.record(unsafe {
                    std::slice::from_raw_parts(
                        counters.contents().cast::<u32>().as_ptr(),
                        probes.words(),
                    )
                });
            }
            timed.map(|cmd| cmd.span())
        })
    }
}
