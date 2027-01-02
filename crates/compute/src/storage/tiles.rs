use super::layout::{HIGH_WORD, LOW_WORD};
use super::words::{Ticks, native, plus, ticks};
use crate::system::{FrameArg, FrameContents, StandIn, shader::ShaderInput};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_shader::Buffer;

impl<'a> From<&'a mut WordsExpand> for &'a WordsExpand {
    fn from(words: &'a mut WordsExpand) -> Self {
        words
    }
}

#[derive(KernelType, Clone)]
#[expand(derive(Clone))]
pub struct Words {
    buffer: Box<[u32]>,
    base: u32,
    len: u32,
}

#[device_fn]
impl Words {
    #[allow(dead_code)]
    fn whole(buffer: Box<[u32]>) -> Words {
        let len = buffer.len() as u32;
        Words {
            buffer,
            base: 0u32,
            len,
        }
    }

    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn slice(&self) -> Box<[u32]> {
        self.buffer.clone()
    }

    pub fn window(&self, start: u32) -> Words {
        Words {
            buffer: self.buffer.clone(),
            base: self.base + start,
            len: self.len - min(self.len, start),
        }
    }

    pub fn get(&self, index: u32) -> u32 {
        let value = self.buffer[(self.base + index) as usize];
        select(index < self.len, value, 0u32)
    }

    pub fn wide(&self, index: u32) -> u64 {
        native(self.amount(index))
    }

    pub fn amount(&self, index: u32) -> Ticks {
        ticks(
            self.get(index + LOW_WORD as u32),
            self.get(index + HIGH_WORD as u32),
        )
    }

    pub fn set(&mut self, index: u32, value: u32) {
        if index < self.len {
            self.buffer[(self.base + index) as usize] = value;
        }
    }

    pub fn add_amount(&mut self, index: u32, value: Ticks) {
        let sum = plus(self.amount(index), value);
        self.set_amount(index, sum.value);
    }

    pub fn set_amount(&mut self, index: u32, value: Ticks) {
        self.set(index + LOW_WORD as u32, value.extract(LOW_WORD));
        self.set(index + HIGH_WORD as u32, value.extract(HIGH_WORD));
    }
}

#[derive(KernelType, Clone)]
pub struct Row {
    words: Words,
}

#[device_fn]
impl Row {
    pub fn of(table: &Words, row: u32, width: u32) -> Row {
        Row {
            words: table.window(row * width),
        }
    }

    pub fn number(&self, #[comptime] field: usize) -> u32 {
        self.words.get(comptime!(field as u32))
    }

    pub fn amount(&self, #[comptime] field: usize) -> Ticks {
        self.words.amount(comptime!(field as u32))
    }

    pub fn set_number(&mut self, #[comptime] field: usize, value: u32) {
        self.words.set(comptime!(field as u32), value);
    }

    pub fn set_amount(&mut self, #[comptime] field: usize, value: Ticks) {
        self.words.set_amount(comptime!(field as u32), value);
    }
}

impl Words {
    pub fn stand_in(label: &str) -> StandIn {
        StandIn::new::<Self>(label, ())
    }

    pub fn standing() -> <Self as LaunchArg>::CompilationArg {
        Default::default()
    }
}

impl LaunchArg for Words {
    type RuntimeArg = <Box<[u32]> as LaunchArg>::RuntimeArg;
    type CompilationArg = <Box<[u32]> as LaunchArg>::CompilationArg;

    fn register(arg: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg {
        launcher.register_buffer(arg);
    }

    fn expand(arg: &Self::CompilationArg, builder: &mut KernelBuilder) -> WordsExpand {
        let buffer = <Box<[u32]> as LaunchArg>::expand(arg, builder);
        Words::__expand_whole(&builder.scope, buffer)
    }
}

impl FrameArg for Words {
    fn record(argument: &mut Self::RuntimeArg, contents: &mut FrameContents) {
        <Box<[u32]> as FrameArg>::record(argument, contents);
    }
}

impl ShaderInput for Words {
    type Fields = Buffer;

    fn bind(input: &mut BufferArg, frame: &mut FrameContents) -> Option<Buffer> {
        frame.bind_words(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gpu::tensor::word_slice,
        system,
        system::{AsBufferArg, Config, Members, Tiling, dispatch},
    };

    const EXTENT: usize = 16;
    const GUARD: u32 = 0xA5A5_A5A5;

    #[derive(KernelType, KernelArgs)]
    struct OverhangInput {
        target: Words,
    }

    #[system(threads)]
    fn overhanging_writes(input: Config<OverhangInput>, members: Members) {
        let mut target = input.value.target;
        target.set(members.item, members.item);
        target.set(members.item + comptime!(EXTENT as u32), members.item);
    }

    #[system(threads)]
    fn alternatives(input: Config<OverhangInput>, members: Members) {
        let mut target = input.value.target;
        let row = members.item;
        let code = match target.get(row) {
            1 | 2 | 4 => 11u32,
            7 => 13u32,
            _ => 17u32,
        };
        target.set(row, code);
    }

    #[test]
    fn alternatives_compare_each_pattern_on_gpu() -> anyhow::Result<()> {
        let device = crate::testing::device(64)?;
        let target = device.tensor(&[0, 1, 2, 3, 4, 7, 8]);
        dispatch(
            &device,
            alternatives,
            Tiling::items(7),
            OverhangInputLaunch {
                target: target.buffer_arg(),
            },
        );
        assert_eq!(device.read(&target)?, [17, 11, 11, 17, 11, 13, 17]);
        Ok(())
    }

    #[system(threads)]
    fn conditional_window(input: Config<OverhangInput>, members: Members) {
        let target = input.value.target;
        let row = members.item;
        let mut window = target.window(row * 2);
        let original = window.get(0);
        let changed = original > 0 && {
            window.set(0, original + 1);
            true
        };
        let stored = changed || {
            window.set(0, 9u32);
            false
        };
        window.set(1, window.get(0) + stored as u32);
    }

    #[test]
    fn conditional_writes_preserve_slice_offsets_and_read_order_on_gpu() -> anyhow::Result<()> {
        for device in [crate::testing::device(64)?, crate::Device::portable(64)?] {
            let padded = device.tensor(&[GUARD, GUARD, 0, 0, 2, 0, 0, 0, 4, 0, GUARD]);
            let slice = word_slice(&word_slice(&padded, 1, 9), 1, 8);
            dispatch(
                &device,
                conditional_window,
                Tiling::items(4),
                OverhangInputLaunch {
                    target: slice.buffer_arg(),
                },
            );
            assert_eq!(
                device.read(&padded)?,
                [GUARD, GUARD, 9, 9, 3, 4, 9, 9, 5, 6, GUARD]
            );
        }
        Ok(())
    }

    #[system(threads)]
    fn private_slots(input: Config<OverhangInput>, members: Members) {
        let mut target = input.value.target;
        let row = members.item;
        let mut slots = Array::<u32>::new(3usize);
        slots[0usize] = row + 1;
        slots[1usize] = row + 2;
        slots[2usize] = row + 3;
        let first = slots[0usize];
        let second = slots[1usize];
        slots[(row % 3) as usize] = row * 4;
        let saved = slots[0usize];
        if row % 2 == 1 {
            slots[1usize] = first;
        }
        target.set(
            row,
            second + saved * 2 + slots[1usize] * 4 + slots[2usize] * 8 + saved,
        );
    }

    #[test]
    fn private_slots_keep_values_across_independent_and_aliasing_writes_on_gpu()
    -> anyhow::Result<()> {
        let device = crate::testing::device(64)?;
        let target = device.empty(64);
        dispatch(
            &device,
            private_slots,
            Tiling::items(64),
            OverhangInputLaunch {
                target: target.buffer_arg(),
            },
        );
        for (row, observed) in device.read(&target)?.into_iter().enumerate() {
            let n = row as u32;
            let mut slots = [n + 1, n + 2, n + 3];
            slots[row % 3] = n * 4;
            if n % 2 == 1 {
                slots[1] = n + 1;
            }
            assert_eq!(observed, n + 2 + slots[0] * 3 + slots[1] * 4 + slots[2] * 8);
        }
        Ok(())
    }

    #[test]
    fn writes_past_the_end_of_a_buffer_are_dropped_on_gpu() -> anyhow::Result<()> {
        let device = crate::testing::device(64)?;
        let padded = device.tensor(&[GUARD; 4 * EXTENT]);
        let target = word_slice(&padded, EXTENT, EXTENT);
        dispatch(&device, overhanging_writes, Tiling::items(EXTENT), {
            OverhangInputLaunch {
                target: target.buffer_arg(),
            }
        });
        let words = device.read(&padded)?;
        assert_eq!(words[..EXTENT], [GUARD; EXTENT]);
        assert_eq!(
            words[EXTENT..2 * EXTENT],
            (0..EXTENT as u32).collect::<Vec<_>>()
        );
        assert_eq!(words[2 * EXTENT..], [GUARD; 2 * EXTENT]);
        Ok(())
    }
}
