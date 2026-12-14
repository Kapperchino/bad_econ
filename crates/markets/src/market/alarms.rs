use crate::*;
use bad_econ_compute::{
    Device,
    gpu::tensor::word_slice,
    storage::flags::{FAULT_KINDS, FAULT_WORD},
    system::Tiling,
};
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Control, EconomyHost};
use burn_wgpu::CubeTensor;

const ALARM_WORDS: usize = FAULT_WORD + FAULT_KINDS;

pub struct Alarms {
    words: CubeTensor,
    stands: usize,
}

impl Alarms {
    pub fn new(device: &Device, stands: usize) -> Self {
        let words = device.empty(stands * ALARM_WORDS);
        device.clear(&words);
        Self { words, stands }
    }

    pub fn of(&self, stand: usize) -> CubeTensor {
        word_slice(&self.words, stand * ALARM_WORDS, ALARM_WORDS)
    }

    pub fn sound(&self, host: &EconomyHost<'_>) {
        host.dispatch::<_, AlarmInput>(
            sound_alarms,
            Tiling::whole(ITEMS, self.stands, host.device().workgroup()),
            |_| AlarmInputLaunch {
                words: self.words.buffer_arg(),
                stands: self.stands as u32,
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct AlarmInput {
    words: Words,
    stands: u32,
}

#[system(threads)]
fn sound_alarms(mut control: Control, input: Config<AlarmInput>, members: Members) {
    if members.item < input.value.stands {
        KernelFaults::gather(
            &input.value.words,
            members.item * comptime!(ALARM_WORDS as u32),
        )
        .record(&mut control.words);
    }
}
