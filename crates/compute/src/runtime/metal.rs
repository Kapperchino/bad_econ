mod batch;
mod bindings;
mod staging;
mod stream;

use super::probes::{Probes, Recording};
use super::{Grid, Handle, Hardware, Memory, Properties};
use anyhow::{Context, Result};
use bad_econ_shader::Metal;
use bad_econ_timing::{DeviceSpan, Log};
use batch::Dispatch;
use bindings::Bindings;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::sync::Mutex;
use stream::{Stream, status};

pub type MetalBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(super) type Gpu = Retained<ProtocolObject<dyn MTLDevice>>;
type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

fn allocate(gpu: &Gpu, size: u64) -> MetalBuffer {
    gpu.newBufferWithLength_options(size as usize, MTLResourceOptions::StorageModeShared)
        .expect("allocate GPU buffer")
}

fn read_shared(handle: &Handle) -> Result<Vec<u8>> {
    let view = handle.metal()?;
    Ok(unsafe {
        std::slice::from_raw_parts(
            view.buffer
                .contents()
                .cast::<u8>()
                .as_ptr()
                .add(view.range.start as usize),
            view.size() as usize,
        )
    }
    .to_vec())
}

pub(crate) struct Download {
    command: Command,
    staging: Handle,
}

unsafe impl Send for Download {}

impl Download {
    pub(super) fn wait(self) -> Result<Vec<u8>> {
        autoreleasepool(|_| {
            self.command.waitUntilCompleted();
            status(&self.command)?;
            read_shared(&self.staging)
        })
    }
}

pub(super) struct Pipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    bindings: Mutex<Bindings>,
    probes: Option<Probes>,
}

pub(super) struct Queue {
    gpu: Gpu,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pending: Mutex<Stream>,
}

impl Drop for Queue {
    fn drop(&mut self) {
        autoreleasepool(|_| {
            let _ = self
                .pending
                .get_mut()
                .unwrap_or_else(|error| error.into_inner())
                .sync();
        });
    }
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
        allocate(&self.gpu, size)
    }

    pub fn initialized(&self, bytes: &[u8]) -> MetalBuffer {
        let buffer = self.empty(bytes.len().max(4) as u64);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buffer.contents().cast().as_ptr(),
                bytes.len(),
            );
        }
        buffer
    }

    pub fn flush(&self) -> Result<()> {
        autoreleasepool(|_| self.pending.lock().unwrap().flush())
    }

    pub fn sync(&self) -> Result<()> {
        autoreleasepool(|_| self.pending.lock().unwrap().sync())
    }

    pub fn staging_usage(&self) -> super::MemoryUsage {
        self.pending.lock().unwrap().pool.usage()
    }

    pub fn clear_staging(&self) {
        self.pending.lock().unwrap().pool.clear();
    }

    pub fn write(&self, h: &Handle, bytes: &[u8]) {
        autoreleasepool(|_| {
            self.pending
                .lock()
                .unwrap()
                .record(&self.queue, |batch, pool| {
                    batch.write(&self.gpu, pool, h, bytes);
                });
        });
    }

    pub fn request(&self, h: &Handle) -> Result<Download> {
        autoreleasepool(|_| {
            let size = h.metal()?.size();
            let mut stream = self.pending.lock().unwrap();
            let download = stream.record(&self.queue, |batch, pool| {
                let page = pool.take(&self.gpu, size as usize);
                let staging = page.clone().offset_end(page.size() - size);
                batch.snapshot(h, page);
                Download {
                    command: batch.command.clone(),
                    staging,
                }
            });
            stream.flush()?;
            Ok(download)
        })
    }

    pub fn read_one(&self, handle: &Handle) -> Result<Vec<u8>> {
        autoreleasepool(|_| {
            let mut stream = self.pending.lock().unwrap();
            stream.sync()?;
            read_shared(handle)
        })
    }

    pub fn read(&self, handles: &[Handle]) -> Result<Vec<Vec<u8>>> {
        autoreleasepool(|_| {
            let mut stream = self.pending.lock().unwrap();
            stream.sync()?;
            handles.iter().map(read_shared).collect()
        })
    }

    pub fn compile(&self, shader: &Metal, parameters: usize) -> Result<Pipeline> {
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
                bindings: Mutex::new(Bindings::new(&shader.access, parameters)),
                probes: measured.map(|(probes, _)| probes),
            })
        })
    }
    pub fn general(&self, module: naga::Module, layout: super::KernelLayout) -> Result<Pipeline> {
        self.compile(&Metal::compile(module, layout.buffers)?, layout.len())
    }

    pub fn run(
        &self,
        p: &Pipeline,
        grid: &Grid,
        width: u32,
        buffers: &[Handle],
        args: &[u32],
    ) -> Option<DeviceSpan> {
        autoreleasepool(|_| {
            let mut stream = self.pending.lock().unwrap();
            let trace = Log::current();
            if trace.is_some() {
                stream.commit();
            }
            let counters = p
                .probes
                .as_ref()
                .map(|probes| self.empty((probes.words() * 4) as u64));
            let command = stream.record(&self.queue, |batch, pool| {
                batch.dispatch(
                    &self.gpu,
                    pool,
                    Dispatch {
                        pipeline: p,
                        grid,
                        width,
                        buffers,
                        args,
                        counters: counters.as_ref(),
                    },
                );
                trace.map(|_| batch.command.clone())
            });
            command.map(|command| {
                stream.sync().expect("timed Metal submission");
                if let Some((probes, buffer)) = p.probes.as_ref().zip(counters) {
                    probes.record(unsafe {
                        std::slice::from_raw_parts(
                            buffer.contents().cast::<u32>().as_ptr(),
                            probes.words(),
                        )
                    });
                }
                let began = (command.GPUStartTime() * 1e9) as i64;
                let ended = (command.GPUEndTime() * 1e9) as i64;
                DeviceSpan {
                    began,
                    ended: ended.max(began + 1),
                }
            })
        })
    }
}
