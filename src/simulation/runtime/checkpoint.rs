use super::snapshot::{AuditedBuffer, RingMaskState, SnapshotCopy, reset_ring_mask};
use crate::domain::{Checkpoint, State};
use crate::simulation::{Device, Simulation, gpu::tensor};
use anyhow::Result;

#[derive(Clone, Copy)]
pub(crate) enum CopyDirection {
    Save,
    Restore,
}

pub(crate) struct Recovery {
    pub(crate) audited: AuditedBuffer,
    pub(crate) snapshot_copy: SnapshotCopy,
}

impl Recovery {
    pub(crate) fn new(device: &Device, words: usize) -> Self {
        Self {
            audited: AuditedBuffer::default().extended(device, words),
            snapshot_copy: SnapshotCopy::new(device, words),
        }
    }
}

pub(crate) struct StateTransfer<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> StateTransfer<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
    }

    fn read_state(&mut self, direction: CopyDirection) -> Result<Vec<u64>> {
        let mut values = match direction {
            CopyDirection::Save => {
                let mut ticks = Vec::new();
                self.simulation
                    .device
                    .read_ticks_into(&self.simulation.economy.state, &mut ticks)?;
                ticks
            }
            CopyDirection::Restore => self
                .simulation
                .recovery
                .audited
                .read_ticks(&self.simulation.device, &self.simulation.economy.state)?,
        };
        let count = self.simulation.metadata.actors.len();
        let stride = self.simulation.economy.config.state_stride as usize;
        if stride != count {
            for field in 1..self.simulation.scenario.fields() {
                values.copy_within(field * stride..field * stride + count, field * count);
            }
            values.truncate(count * self.simulation.scenario.fields());
        }
        Ok(values)
    }

    pub(crate) fn state_snapshot(&mut self, direction: CopyDirection) -> Result<State> {
        let values = self.read_state(direction)?;
        let research = self
            .simulation
            .runtimes
            .research
            .as_ref()
            .map(|research| match direction {
                CopyDirection::Save => research.snapshot(&self.simulation.device),
                CopyDirection::Restore => research.audited_snapshot(&self.simulation.device),
            })
            .transpose()?;
        Ok(State {
            people: self.simulation.runtimes.demography.download(
                &self.simulation.device,
                &self.simulation.metadata,
                direction,
            )?,
            day: match direction {
                CopyDirection::Save => self.simulation.clock.day,
                CopyDirection::Restore => self.simulation.clock.audited_day,
            },
            values,
            research,
            commercial_history: self
                .simulation
                .economy
                .config
                .commercial_history(&self.simulation.device, direction)?,
            ..self.simulation.metadata.clone()
        })
    }

    pub(crate) fn download(&mut self) -> Result<State> {
        self.state_snapshot(CopyDirection::Save)
    }

    pub(crate) fn copy_audited(&mut self, direction: CopyDirection) -> Result<()> {
        match direction {
            CopyDirection::Save => self.simulation.recovery.snapshot_copy.save_state(
                &self.simulation.device,
                &self.simulation.economy.state,
                &self.simulation.recovery.audited,
                self.simulation.economy.config.state_stride as usize,
                self.simulation.scenario.layout(),
            ),
            CopyDirection::Restore => {
                self.simulation
                    .recovery
                    .audited
                    .restore(&self.simulation.device, &self.simulation.economy.state);
                if let Some(mask) = self.simulation.recovery.snapshot_copy.ring_mask() {
                    reset_ring_mask(&self.simulation.device, mask, RingMaskState::Unknown);
                }
            }
        }
        if let (Some(live), Some(audited)) = (
            self.simulation
                .economy
                .config
                .commercial_buffer(CopyDirection::Save),
            self.simulation
                .economy
                .config
                .commercial_buffer(CopyDirection::Restore),
        ) {
            match direction {
                CopyDirection::Save => {
                    tensor::copy_contiguous(&self.simulation.device, &live, &audited)
                }
                CopyDirection::Restore => {
                    tensor::copy_contiguous(&self.simulation.device, &audited, &live);
                    crate::simulation::economy::market::search::exchange::restore_topology(
                        self.simulation,
                    );
                }
            }
        }
        if let Some(research) = &self.simulation.runtimes.research {
            match direction {
                CopyDirection::Save => research.save_audited(&self.simulation.device)?,
                CopyDirection::Restore => research.restore_audited(&self.simulation.device)?,
            }
        }
        self.simulation
            .runtimes
            .demography
            .copy(&self.simulation.device, direction);
        self.simulation.device.sync()?;
        Ok(())
    }

    pub(crate) fn checkpoint(&mut self) -> Result<Checkpoint> {
        let state = self.state_snapshot(CopyDirection::Restore)?;
        Checkpoint::new(&self.simulation.scenario, &state)
    }
}
