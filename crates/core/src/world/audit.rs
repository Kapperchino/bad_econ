use crate::fault::{ClaimAudit, ClaimAuditLaunch};
use bad_econ_compute::{
    Device,
    system::{AsBufferArg, BoundArgument},
};
use burn_wgpu::CubeTensor;
use std::{collections::BTreeMap, sync::Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Auditing {
    Off,
    On,
}

pub(super) const CLAIMS: Auditing = match cfg!(any(test, feature = "testing")) {
    true => Auditing::On,
    false => Auditing::Off,
};

const LAST_STAMP: u32 = 255;

struct Marks {
    tensor: CubeTensor,
    words: usize,
    stamp: u32,
}

impl Marks {
    fn cleared(device: &Device, words: usize) -> Self {
        Self {
            tensor: device.tensor(&vec![0; words.max(1)]),
            words,
            stamp: 0,
        }
    }

    fn next(self, device: &Device) -> Self {
        match self.stamp {
            LAST_STAMP => Self {
                stamp: 1,
                ..Self::cleared(device, self.words)
            },
            stamp => Self {
                stamp: stamp + 1,
                ..self
            },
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
        store: &CubeTensor,
    ) -> BoundArgument {
        let words = store.meta.num_elements();
        let mut known = self.marks.lock().expect("claim marks");
        let marks = known
            .remove(owner)
            .filter(|marks| marks.words == words)
            .unwrap_or_else(|| Marks::cleared(device, words))
            .next(device);
        let argument = BoundArgument::new::<ClaimAudit>(
            owner,
            ClaimAuditLaunch::stamped(marks.tensor.buffer_arg(), marks.stamp),
        );
        known.insert(owner, marks);
        argument
    }
}
