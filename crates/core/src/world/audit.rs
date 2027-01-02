use crate::fault::{ClaimAudit, ClaimAuditLaunch};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::{
    Device,
    storage::layout::WORD_BYTES,
    system::{AsBufferArg, BoundArgument, Cast, Writers},
};
use std::sync::Mutex;

#[derive(Clone, Debug, serde::Serialize)]
pub(super) struct ClaimPeak {
    pub bytes: usize,
    pub systems: Vec<&'static str>,
}

struct Marks {
    tensor: GpuBuffer,
    peak: ClaimPeak,
    last: u32,
}

impl Marks {
    fn cleared(device: &Device, peak: ClaimPeak) -> Self {
        let words = peak.bytes / WORD_BYTES;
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
            peak,
            last: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct ClaimMarks {
    marks: Mutex<Option<Marks>>,
}

impl ClaimMarks {
    pub(super) fn peak(&self) -> Option<ClaimPeak> {
        self.marks
            .lock()
            .expect("claim marks")
            .as_ref()
            .map(|marks| marks.peak.clone())
    }

    pub(super) fn audit(
        &self,
        device: &Device,
        words: usize,
        writers: Writers,
        casts: &[Cast],
    ) -> BoundArgument {
        let count = writers
            .threads
            .checked_mul(writers.parts)
            .and_then(|count| u32::try_from(count).ok())
            .expect("claim writers exceed the device address space");
        let mut known = self.marks.lock().expect("claim marks");
        let bytes = words * WORD_BYTES;
        let allocation = || {
            Marks::cleared(
                device,
                ClaimPeak {
                    bytes,
                    systems: casts.iter().map(|cast| cast.spec.name).collect(),
                },
            )
        };
        let marks = known.get_or_insert_with(allocation);
        match marks.peak.bytes < bytes {
            true => *marks = allocation(),
            false if marks.last.checked_add(count).is_none() => {
                *marks = Marks::cleared(device, marks.peak.clone());
            }
            false => {}
        }
        let previous = marks.last;
        marks.last += count;
        BoundArgument::new::<ClaimAudit>(
            "",
            ClaimAuditLaunch::reserved(marks.tensor.buffer_arg(), previous, writers),
        )
    }
}
