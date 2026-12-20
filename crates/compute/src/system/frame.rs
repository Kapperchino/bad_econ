use crate::storage::layout::WORD_BYTES;
use cubecl::{prelude::*, server::BufferBinding};

#[derive(Default)]
pub struct FrameContents {
    pub(super) scalars: Scalars,
    pub(super) buffers: Vec<BufferBinding>,
}

#[derive(Clone, Default)]
pub(super) struct Scalars {
    pub words: Vec<u32>,
    pub decimals: Vec<f32>,
}

impl Scalars {
    pub fn zeros(count: ScalarCount) -> Self {
        Self {
            words: vec![0; count.words],
            decimals: vec![0.0; count.decimals],
        }
    }

    pub fn count(&self) -> ScalarCount {
        ScalarCount {
            words: self.words.len(),
            decimals: self.decimals.len(),
        }
    }

    pub fn bits(&self) -> impl Iterator<Item = u32> {
        let decimals = self.decimals.iter().map(|decimal| decimal.to_bits());
        self.words.iter().copied().chain(decimals)
    }

    pub fn register(self, launcher: &mut KernelLauncher) {
        self.words
            .into_iter()
            .for_each(|word| launcher.register_scalar(word));
        self.decimals
            .into_iter()
            .for_each(|decimal| launcher.register_scalar(decimal));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ScalarCount {
    pub words: usize,
    pub decimals: usize,
}

impl ScalarCount {
    pub fn all(self) -> usize {
        self.words + self.decimals
    }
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
        contents.scalars.words.push(*argument);
    }
}

impl FrameArg for f32 {
    fn record(argument: &mut Self::RuntimeArg, contents: &mut FrameContents) {
        contents.scalars.decimals.push(*argument);
    }
}

impl FrameArg for Box<[u32]> {
    fn record(argument: &mut Self::RuntimeArg, contents: &mut FrameContents) {
        contents.hold(argument);
    }
}

impl FrameArg for Box<[Atomic<u32>]> {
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
