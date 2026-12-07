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
        const DEMAND_OVERFLOW = 1 << 5;
        const PAYROLL_MISMATCH = 1 << 6;
        const RESEARCH_MISMATCH = 1 << 7;
        const PROPERTY_CAPACITY = 1 << 8;
        const CLAIM_CAPACITY = 1 << 9;
        const STAPLE_OBSERVATION_CAPACITY = 1 << 10;
    }
}
impl FaultFlags {
    pub fn new(bits: u32) -> Result<Self> {
        Self::from_bits(bits).with_context(|| format!("unknown compute fault bits: {bits:#x}"))
    }
    #[cfg(test)]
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
    pub fn of_bits(bits: u32) -> KernelFaults {
        KernelFaults { bits }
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
            self.store_kinds(control);
        }
    }
    fn store_kinds(&self, control: &mut [u32]) {
        for kind in 0..FAULT_KINDS as u32 {
            let bit = self.bits & (1u32 << kind);
            if bit != 0 {
                control[(FAULT_WORD as u32 + kind) as usize] = bit;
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
    pub fn gather(words: &Words) -> KernelFaults {
        let mut bits = 0u32;
        for kind in 0..FAULT_KINDS as u32 {
            bits |= words.get(FAULT_WORD as u32 + kind);
        }
        KernelFaults { bits }
    }
    pub fn merge(target: &mut [u32], source: &[u32]) {
        for kind in 0..FAULT_KINDS as u32 {
            let word = (FAULT_WORD as u32 + kind) as usize;
            target[word] |= source[word];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::system::{FLAG, Partitioning};
    use crate::simulation::{
        Device,
        gpu::{control::ControlBuffer, device::TEST_WORKGROUP},
        system::{AsBufferArg, Kernel, System, Tiling},
    };

    #[derive(CubeType, CubeLaunch)]
    struct FlagInput {
        control: Box<[u32]>,
    }

    struct ConcurrentFlags;

    #[cube]
    impl Kernel for ConcurrentFlags {
        type Input = FlagInput;

        fn execute(mut input: FlagInput, space: &Partitioning) {
            let control: &mut [u32] = &mut input.control;
            for group in space {
                for unit in &group {
                    let id = unit.origin(FLAG) as u32;
                    let bit = 1u32 << (id % comptime!(u32::BITS));
                    let faults = KernelFaults {
                        bits: bit & comptime!(FaultFlags::all().bits()),
                    };
                    faults.record(control);
                }
            }
        }
    }

    fn check_atomic_flags(device: Device) -> Result<()> {
        let control = ControlBuffer::new(&device);
        ConcurrentFlags::launch_tiled(
            &device,
            Tiling::over(FLAG, 8 * TEST_WORKGROUP as usize, TEST_WORKGROUP),
            |_| FlagInputLaunch {
                control: control.tensor().buffer_arg(),
            },
        );
        let result = control.read(&device)?.layout()?;
        assert_eq!(FaultFlags::gather(&result.faults)?, FaultFlags::all());
        assert_eq!(result.progress, 0);
        assert_eq!(result.completed, 0);
        Ok(())
    }

    #[test]
    fn concurrent_flag_sets_survive_gpu_readback() -> Result<()> {
        check_atomic_flags(crate::tests::support::device(TEST_WORKGROUP)?)
    }
}
