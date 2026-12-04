use crate::domain::{Checkpoint, State};
use crate::runtime::{ProfileChannel, StageTimer};
use crate::simulation::{Device, Simulation, gpu::tensor};
use anyhow::Result;

#[derive(Clone, Copy)]
pub(in crate::simulation) enum CopyDirection {
    Save,
    Restore,
}

pub(in crate::simulation) struct Recovery {
    pub(in crate::simulation) audited: tensor::AuditedBuffer,
    pub(in crate::simulation) snapshot_copy: tensor::SnapshotCopy,
}

impl Recovery {
    pub(in crate::simulation) fn new(device: &Device, words: usize) -> Self {
        Self {
            audited: tensor::AuditedBuffer::default().extended(device, words),
            snapshot_copy: tensor::SnapshotCopy::new(device, words),
        }
    }
}

impl Simulation {
    fn read_state(&mut self, direction: CopyDirection) -> Result<Vec<u64>> {
        let mut values = match direction {
            CopyDirection::Save => {
                let mut ticks = Vec::new();
                self.device
                    .read_ticks_into(&self.economy.state, &mut ticks)?;
                ticks
            }
            CopyDirection::Restore => self
                .recovery
                .audited
                .read_ticks(&self.device, &self.economy.state)?,
        };
        let count = self.metadata.actors.len();
        let stride = self.economy.config.state_stride as usize;
        if stride != count {
            for field in 1..self.scenario.fields() {
                values.copy_within(field * stride..field * stride + count, field * count);
            }
            values.truncate(count * self.scenario.fields());
        }
        Ok(values)
    }
    pub(in crate::simulation) fn state_snapshot(
        &mut self,
        direction: CopyDirection,
    ) -> Result<State> {
        let values = self.read_state(direction)?;
        let research = self
            .runtimes
            .research
            .as_ref()
            .map(|research| match direction {
                CopyDirection::Save => research.snapshot(&self.device),
                CopyDirection::Restore => research.audited_snapshot(&self.device),
            })
            .transpose()?;
        Ok(State {
            people: self
                .runtimes
                .demography
                .download(&self.device, &self.metadata, direction)?,
            day: match direction {
                CopyDirection::Save => self.clock.day,
                CopyDirection::Restore => self.clock.audited_day,
            },
            values,
            research,
            commercial_history: self
                .economy
                .config
                .commercial_history(&self.device, direction)?,
            ..self.metadata.clone()
        })
    }
    pub fn download(&mut self) -> Result<State> {
        self.state_snapshot(CopyDirection::Save)
    }
    pub(in crate::simulation) fn copy_audited(&mut self, direction: CopyDirection) -> Result<()> {
        let started = StageTimer::on_day(ProfileChannel::Stages, self.clock.day);
        if started.is_running() {
            eprintln!(
                "COPYSHAPE words={} modulo={}",
                self.economy.state.meta.num_elements(),
                self.economy.state.meta.num_elements() % 4
            );
        }
        started.synced(&self.device)?.report("COPYWAIT");
        match direction {
            CopyDirection::Save => self.recovery.snapshot_copy.save_state(
                &self.device,
                &self.economy.state,
                &self.recovery.audited,
                self.economy.config.state_stride as usize,
                self.scenario.ring(),
            ),
            CopyDirection::Restore => {
                self.recovery
                    .audited
                    .restore(&self.device, &self.economy.state);
                if let Some(mask) = self.recovery.snapshot_copy.ring_mask() {
                    tensor::reset_ring_mask(&self.device, mask, tensor::RingMaskState::Unknown);
                }
            }
        }
        if let (Some(live), Some(audited)) = (
            self.economy.config.commercial_buffer(CopyDirection::Save),
            self.economy
                .config
                .commercial_buffer(CopyDirection::Restore),
        ) {
            match direction {
                CopyDirection::Save => tensor::copy_contiguous(&self.device, &live, &audited),
                CopyDirection::Restore => {
                    tensor::copy_contiguous(&self.device, &audited, &live);
                    crate::simulation::economy::market::search::exchange::restore_topology(self);
                }
            }
        }
        started.synced(&self.device)?.report("COPYSTATE");
        let research_started = started.restarted();
        if let Some(research) = &self.runtimes.research {
            match direction {
                CopyDirection::Save => research.save_audited(&self.device)?,
                CopyDirection::Restore => research.restore_audited(&self.device)?,
            }
        }
        research_started
            .synced(&self.device)?
            .report("COPYRESEARCH");
        let demography_started = started.restarted();
        self.runtimes.demography.copy(&self.device, direction);
        self.device.sync()?;
        demography_started.report("COPYDEMOGRAPHY");
        started.report(format_args!("AUDIT {} Copy", self.clock.day));
        Ok(())
    }

    pub fn checkpoint(&mut self) -> Result<Checkpoint> {
        let state = self.state_snapshot(CopyDirection::Restore)?;
        Checkpoint::new(&self.scenario, &state)
    }
}
