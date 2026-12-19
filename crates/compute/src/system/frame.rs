use crate::storage::layout::WORD_BYTES;
use cubecl::{prelude::*, server::BufferBinding};

#[derive(Default)]
pub struct FrameContents {
    pub(super) scalars: Vec<u32>,
    pub(super) buffers: Vec<BufferBinding>,
}

impl FrameContents {
    fn hold(&mut self, buffer: &mut BufferArg) {
        match std::mem::replace(buffer, BufferArg::alias(0, 0)) {
            BufferArg::Handle { handle } => {
                let binding = handle.into_tensor().handle;
                let words = binding.size_in_used() as usize / WORD_BYTES;
                *buffer = unsafe { BufferArg::from_raw_parts_binding(binding.clone(), words) };
                self.buffers.push(binding);
            }
            BufferArg::Alias { .. } => panic!("a framed launch binds only plain buffers"),
        }
    }
}

pub trait FrameArg: LaunchArg {
    fn record(argument: &mut Self::RuntimeArg, contents: &mut FrameContents);
}

impl FrameArg for u32 {
    fn record(argument: &mut Self::RuntimeArg, contents: &mut FrameContents) {
        contents.scalars.push(*argument);
    }
}

impl FrameArg for Box<[u32]> {
    fn record(argument: &mut Self::RuntimeArg, contents: &mut FrameContents) {
        contents.hold(argument);
    }
}

impl<T: FrameArg> FrameArg for ComptimeOption<T> {
    fn record(argument: &mut Self::RuntimeArg, contents: &mut FrameContents) {
        match argument {
            ComptimeOptionArgs::Some(argument) => T::record(argument, contents),
            ComptimeOptionArgs::None => {}
        }
    }
}
