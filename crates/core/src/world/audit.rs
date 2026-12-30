use crate::fault::{ClaimAudit, ClaimAuditLaunch};
use bad_econ_compute::{
    Device,
    system::{AsBufferArg, BoundArgument, Writers},
};
use burn_wgpu::CubeTensor;
use std::{collections::BTreeMap, sync::Mutex};

struct Marks {
    tensor: CubeTensor,
    words: usize,
    last: u32,
}

impl Marks {
    fn cleared(device: &Device, words: usize) -> Self {
        const EMPTY: [u32; 1024] = [0; 1024];
        let tensor = match EMPTY.get(..words.max(1)) {
            Some(initial) => device.tensor(initial),
            None => {
                let tensor = device.empty(words);
                device.clear(&tensor);
                tensor
            }
        };
        Self {
            tensor,
            words,
            last: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct ClaimMarks {
    marks: Mutex<BTreeMap<&'static str, Marks>>,
}

impl ClaimMarks {
    pub(super) fn audit(
        &self,
        device: &Device,
        owner: &'static str,
        words: usize,
        writers: Writers,
    ) -> BoundArgument {
        let count = writers
            .threads
            .checked_mul(writers.parts)
            .and_then(|count| u32::try_from(count).ok())
            .expect("claim writers exceed the device address space");
        let mut known = self.marks.lock().expect("claim marks");
        let marks = known
            .entry(owner)
            .or_insert_with(|| Marks::cleared(device, words));
        if marks.words < words || marks.last.checked_add(count).is_none() {
            *marks = Marks::cleared(device, words.max(marks.words));
        }
        let previous = marks.last;
        marks.last += count;
        BoundArgument::new::<ClaimAudit>(
            owner,
            ClaimAuditLaunch::reserved(marks.tensor.buffer_arg(), previous, writers),
        )
    }
}
