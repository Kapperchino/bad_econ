use super::Command;
use super::batch::{Batch, Submission};
use super::staging::Pool;
use anyhow::Result;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue};
use std::collections::VecDeque;

const MAX_IN_FLIGHT: usize = 8;

pub(super) fn status(command: &Command) -> Result<()> {
    match command.status() {
        MTLCommandBufferStatus::Error => Err(anyhow::anyhow!(
            "Metal command failed: {}",
            command
                .error()
                .map_or_else(|| "unknown error".to_owned(), |error| error.to_string())
        )),
        _ => Ok(()),
    }
}

enum Retirement {
    Ready,
    All,
}

#[derive(Default)]
pub(super) struct Stream {
    open: Option<Batch>,
    pending: VecDeque<Submission>,
    error: Option<anyhow::Error>,
    pub pool: Pool,
}

unsafe impl Send for Stream {}

impl Stream {
    pub fn record<T>(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        encode: impl FnOnce(&mut Batch, &mut Pool) -> T,
    ) -> T {
        let batch = self.open.get_or_insert_with(|| {
            Batch::new(queue.commandBuffer().expect("Metal command buffer"))
        });
        let result = encode(batch, &mut self.pool);
        if batch.full() {
            self.commit();
        }
        result
    }

    pub fn commit(&mut self) {
        if let Some(batch) = self.open.take() {
            self.pending.push_back(batch.commit());
        }
        self.retire(Retirement::Ready);
    }

    fn retire(&mut self, mode: Retirement) {
        let keep = match mode {
            Retirement::Ready => MAX_IN_FLIGHT - 1,
            Retirement::All => 0,
        };
        while self.pending.len() > keep || self.pending.front().is_some_and(Submission::finished) {
            let submission = self.pending.pop_front().unwrap();
            if !submission.finished() {
                submission.command.waitUntilCompleted();
            }
            if let Err(error) = status(&submission.command) {
                self.error.get_or_insert(error);
            }
        }
    }

    pub fn flush(&mut self) -> Result<()> {
        self.commit();
        self.error.take().map_or(Ok(()), Err)
    }

    pub fn sync(&mut self) -> Result<()> {
        self.commit();
        self.retire(Retirement::All);
        self.error.take().map_or(Ok(()), Err)
    }
}
