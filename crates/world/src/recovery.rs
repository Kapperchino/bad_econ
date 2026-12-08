use bad_econ_compute::Device;
use bad_econ_compute::gpu::snapshot::{AuditedBuffer, SnapshotCopy};

#[derive(Clone, Copy)]
pub enum CopyDirection {
    Save,
    Restore,
}

pub struct Recovery {
    pub audited: AuditedBuffer,
    pub snapshot_copy: SnapshotCopy,
}

impl Recovery {
    pub fn new(device: &Device, words: usize) -> Self {
        Self {
            audited: AuditedBuffer::default().extended(device, words),
            snapshot_copy: SnapshotCopy::new(device, words),
        }
    }
}
