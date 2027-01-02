use super::staging::{Pool, Staging};
use super::{Command, Gpu, Grid, Handle, MetalBuffer, Pipeline};
use bad_econ_schedule::{Levels, Span, Touch};
use bad_econ_shader::Access;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use std::ptr::NonNull;

const MAX_OPERATIONS: usize = 96;
const MAX_TRANSFER: usize = 16 * 1024 * 1024;

type Compute = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
type Blit = Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>;

#[derive(Default)]
enum Pass {
    #[default]
    Idle,
    Blit(Blit),
    Compute(Compute, Levels),
}

impl Pass {
    fn end(&mut self) {
        match std::mem::take(self) {
            Self::Idle => (),
            Self::Blit(encoder) => encoder.endEncoding(),
            Self::Compute(encoder, _) => encoder.endEncoding(),
        }
    }

    fn blit(&mut self, command: &Command) -> &Blit {
        if !matches!(self, Self::Blit(_)) {
            self.end();
            *self = Self::Blit(command.blitCommandEncoder().expect("Metal blit encoder"));
        }
        let Self::Blit(encoder) = self else {
            unreachable!()
        };
        encoder
    }

    fn compute(&mut self, command: &Command, touches: &[Touch]) -> &Compute {
        if !matches!(self, Self::Compute(..)) {
            self.end();
            let encoder = command
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .expect("Metal compute encoder");
            *self = Self::Compute(encoder, Levels::default());
        }
        let Self::Compute(encoder, levels) = self else {
            unreachable!()
        };
        let previous = levels.depth();
        let level = levels.place_in_order(touches);
        if previous > 0 && level.depth() > previous {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        encoder
    }
}

pub(super) struct Dispatch<'a> {
    pub pipeline: &'a Pipeline,
    pub grid: &'a Grid,
    pub width: u32,
    pub buffers: &'a [Handle],
    pub args: &'a [u32],
    pub counters: Option<&'a MetalBuffer>,
}

fn span(handle: &Handle) -> Span {
    let view = handle.metal().unwrap();
    Span {
        buffer: Retained::as_ptr(view.buffer) as usize,
        start: view.range.start as usize,
        end: view.range.end as usize,
    }
}

impl Dispatch<'_> {
    fn prepare(&self, words: &mut Vec<u32>, touches: &mut Vec<Touch>) {
        words.clear();
        touches.clear();
        for (id, handle) in self.buffers.iter().enumerate() {
            let range = span(handle);
            words.push((range.end - range.start) as u32);
            match self.pipeline.access.get(id) {
                Some(Access::Unused) => (),
                Some(Access::Read) => touches.push(Touch::read(range)),
                _ => touches.push(Touch::write(range)),
            }
        }
        if let Grid::Dynamic(counts) = self.grid {
            touches.push(Touch::read(span(counts)));
        }
        words.extend_from_slice(self.args);
    }

    fn launch(&self, encoder: &Compute) {
        let size = MTLSize {
            width: self.width as usize,
            height: 1,
            depth: 1,
        };
        match self.grid {
            Grid::Static(x, y, z) => encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: *x as usize,
                    height: *y as usize,
                    depth: *z as usize,
                },
                size,
            ),
            Grid::Dynamic(handle) => {
                let view = handle.metal().unwrap();
                unsafe {
                    encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        view.buffer, view.range.start as usize, size,
                    );
                }
            }
        }
    }
}

pub(super) struct Submission {
    pub command: Command,
    _staging: Staging,
}

impl Submission {
    pub fn finished(&self) -> bool {
        matches!(
            self.command.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        )
    }
}

pub(super) struct Batch {
    pub command: Command,
    pass: Pass,
    staging: Staging,
    words: Vec<u32>,
    touches: Vec<Touch>,
    operations: usize,
    transferred: usize,
}

impl Batch {
    pub fn new(command: Command) -> Self {
        Self {
            command,
            pass: Pass::Idle,
            staging: Staging::default(),
            words: Vec::new(),
            touches: Vec::new(),
            operations: 0,
            transferred: 0,
        }
    }

    pub fn full(&self) -> bool {
        self.operations >= MAX_OPERATIONS || self.transferred >= MAX_TRANSFER
    }

    pub fn commit(mut self) -> Submission {
        self.pass.end();
        self.command.commit();
        Submission {
            command: self.command,
            _staging: self.staging,
        }
    }

    pub fn write(&mut self, gpu: &Gpu, pool: &mut Pool, target: &Handle, bytes: &[u8]) {
        let view = target.metal().unwrap();
        let source = self.staging.put(gpu, pool, bytes);
        let blit = self.pass.blit(&self.command);
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                source.buffer,
                source.offset,
                view.buffer,
                view.range.start as usize,
                bytes.len(),
            );
        }
        self.operations += 1;
        self.transferred += bytes.len();
    }

    pub fn snapshot(&mut self, source: &Handle, target: Handle) {
        let view = source.metal().unwrap();
        let blit = self.pass.blit(&self.command);
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                view.buffer,
                view.range.start as usize,
                target.metal().unwrap().buffer,
                0,
                view.size() as usize,
            );
        }
        self.staging.hold_snapshot(target);
    }

    pub fn dispatch(&mut self, gpu: &Gpu, pool: &mut Pool, dispatch: Dispatch<'_>) {
        dispatch.prepare(&mut self.words, &mut self.touches);
        let encoder = self.pass.compute(&self.command, &self.touches);
        encoder.setComputePipelineState(&dispatch.pipeline.state);
        for (id, handle) in dispatch.buffers.iter().enumerate() {
            let view = handle.metal().unwrap();
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(view.buffer), view.range.start as usize, id);
            }
        }
        let args = dispatch.buffers.len();
        let bytes = bytemuck::cast_slice::<_, u8>(&self.words);
        match bytes.len() {
            0..=4095 => unsafe {
                encoder.setBytes_length_atIndex(NonNull::from(bytes).cast(), bytes.len(), args);
            },
            _ => {
                let storage = self.staging.put(gpu, pool, bytes);
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(storage.buffer), storage.offset, args);
                }
                self.transferred += bytes.len();
            }
        }
        if let Some(counters) = dispatch.counters {
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(counters), 0, args + 1);
            }
        }
        dispatch.launch(encoder);
        self.operations += 1;
    }
}
