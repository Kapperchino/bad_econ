use super::tiles::Words;
use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use std::mem::offset_of;

pub const CONTROL_WORDS: usize = size_of::<ControlLayout>() / size_of::<u32>();
pub const FAULT_KINDS: usize = FaultFlags::all().bits().count_ones() as usize;
pub type FaultWords = [u32; FAULT_KINDS];
const _: () = assert!(FaultFlags::all().bits() == (1u32 << FAULT_KINDS) - 1);
pub const PROGRESS_WORD: usize = offset_of!(ControlLayout, progress) / size_of::<u32>();
pub const FAULT_WORD: usize = offset_of!(ControlLayout, faults) / size_of::<u32>();
pub const COMPLETED_WORD: usize = offset_of!(ControlLayout, completed) / size_of::<u32>();
pub const PHASE_DATA_WORD: usize = offset_of!(ControlLayout, phase_data) / size_of::<u32>();
pub const CONSTRUCTED_EVENTS_WORD: usize = PHASE_DATA_WORD;
pub const LATCH_WORD: usize = CONTROL_WORDS;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct ControlLayout {
    pub progress: u32,
    pub faults: FaultWords,
    pub completed: u32,
    pub phase_data: u32,
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct FaultFlags: u32 {
        const ARITHMETIC_OVERFLOW = 1 << 0;
        const INVALID_COORDINATE = 1 << 1;
        const TRANSIT_UNDERFLOW = 1 << 2;
        const TRANSIT_MISMATCH = 1 << 3;
        const UNSETTLED_COMMITMENTS = 1 << 4;
        const PAYROLL_MISMATCH = 1 << 5;
        const RESEARCH_MISMATCH = 1 << 6;
        const PROPERTY_CAPACITY = 1 << 7;
        const CLAIM_CAPACITY = 1 << 8;
    }
}
impl FaultFlags {
    pub fn new(bits: u32) -> Result<Self> {
        Self::from_bits(bits).with_context(|| format!("unknown compute fault bits: {bits:#x}"))
    }
    #[cfg(any(test, feature = "testing"))]
    pub fn words(self) -> FaultWords {
        std::array::from_fn(|kind| self.bits() & (1 << kind))
    }
    pub fn gather(words: &[u32]) -> Result<Self> {
        Self::new(words.iter().fold(0, |bits, word| bits | word))
    }
    pub fn read(words: &[u32]) -> Result<Self> {
        Self::gather(
            words
                .get(FAULT_WORD..FAULT_WORD + FAULT_KINDS)
                .context("missing compute fault words")?,
        )
    }
    pub fn into_result(self) -> Result<()> {
        self.is_empty()
            .then_some(())
            .ok_or_else(|| anyhow!("compute fault: {self:?}"))
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct KernelFaults {
    bits: u32,
}
#[cube]
impl KernelFaults {
    pub fn none() -> KernelFaults {
        KernelFaults {
            bits: comptime!(FaultFlags::empty().bits()),
        }
    }
    pub fn new(#[comptime] flags: FaultFlags) -> KernelFaults {
        KernelFaults {
            bits: comptime!(flags.bits()),
        }
    }
    pub fn union(&self, other: KernelFaults) -> KernelFaults {
        KernelFaults {
            bits: self.bits | other.bits,
        }
    }
    pub fn insert(&mut self, other: KernelFaults) {
        self.bits |= other.bits;
    }
    pub fn when(condition: bool, faults: KernelFaults) -> KernelFaults {
        KernelFaults {
            bits: select(condition, faults.bits, 0u32),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.bits == 0
    }
    pub fn bits(&self) -> u32 {
        self.bits
    }
    pub fn record(&self, control: &mut [u32]) {
        if !self.is_empty() {
            #[unroll]
            for kind in 0..FAULT_KINDS {
                if self.bits & comptime!(1u32 << kind) != 0 {
                    control[comptime!(FAULT_WORD + kind)] = comptime!(1u32 << kind);
                }
            }
        }
    }
    pub fn load(control: &[u32]) -> KernelFaults {
        let mut bits = 0u32;
        for kind in 0..FAULT_KINDS as u32 {
            bits |= control[(FAULT_WORD as u32 + kind) as usize];
        }
        KernelFaults { bits }
    }
    pub fn gather(words: &Words, first: u32) -> KernelFaults {
        let mut bits = 0u32;
        for kind in 0..FAULT_KINDS as u32 {
            bits |= words.get(first + FAULT_WORD as u32 + kind);
        }
        KernelFaults { bits }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::Members;
    use crate::{
        gpu::{control::ControlBuffer, device::TEST_WORKGROUP},
        system,
        system::{AsBufferArg, Config, Tiling, dispatch},
    };

    #[derive(CubeType, CubeLaunch)]
    struct FlagInput {
        control: Box<[u32]>,
    }

    #[system(threads)]
    fn concurrent_flags(input: Config<FlagInput>, members: Members) {
        let mut input = input.value;
        let control: &mut [u32] = &mut input.control;
        let id = members.item;
        let bit = 1u32 << (id % comptime!(u32::BITS));
        let faults = KernelFaults {
            bits: bit & comptime!(FaultFlags::all().bits()),
        };
        faults.record(control);
    }

    #[system(threads)]
    fn raise_overflow(input: Config<FlagInput>, members: Members) {
        let mut input = input.value;
        KernelFaults::when(
            members.item == 0,
            KernelFaults::new(FaultFlags::ARITHMETIC_OVERFLOW),
        )
        .record(&mut input.control);
    }

    #[system(threads)]
    fn raise_underflow(input: Config<FlagInput>, members: Members) {
        let mut input = input.value;
        KernelFaults::when(
            members.item == 0,
            KernelFaults::new(FaultFlags::TRANSIT_UNDERFLOW),
        )
        .record(&mut input.control);
    }

    #[test]
    fn a_clear_stays_between_the_faults_raised_around_it() -> Result<()> {
        let device = crate::testing::device(TEST_WORKGROUP)?;
        let control = ControlBuffer::new(&device);
        let tiling = || Tiling::over(TEST_WORKGROUP as usize, TEST_WORKGROUP);
        let input = || FlagInputLaunch {
            control: control.tensor().buffer_arg(),
        };
        let raised = || -> Result<FaultFlags> {
            FaultFlags::gather(&control.read(&device)?.layout()?.faults)
        };
        dispatch::<_, FlagInput>(&device, raise_overflow, tiling(), input);
        dispatch::<_, FlagInput>(&device, raise_underflow, tiling(), input);
        assert_eq!(
            raised()?,
            FaultFlags::ARITHMETIC_OVERFLOW | FaultFlags::TRANSIT_UNDERFLOW
        );
        dispatch::<_, FlagInput>(&device, raise_overflow, tiling(), input);
        control.clear(&device);
        dispatch::<_, FlagInput>(&device, raise_underflow, tiling(), input);
        assert_eq!(raised()?, FaultFlags::TRANSIT_UNDERFLOW);
        Ok(())
    }

    #[test]
    fn concurrent_flag_sets_survive_gpu_readback() -> Result<()> {
        let device = crate::testing::device(TEST_WORKGROUP)?;
        let control = ControlBuffer::new(&device);
        dispatch::<_, FlagInput>(
            &device,
            concurrent_flags,
            Tiling::over(8 * TEST_WORKGROUP as usize, TEST_WORKGROUP),
            || FlagInputLaunch {
                control: control.tensor().buffer_arg(),
            },
        );
        let result = control.read(&device)?.layout()?;
        assert_eq!(FaultFlags::gather(&result.faults)?, FaultFlags::all());
        assert_eq!(result.progress, 0);
        assert_eq!(result.completed, 0);
        Ok(())
    }
}
