use crate::domain::{Checkpoint, State};
use crate::runtime::{ProfileChannel, StageTimer};
use crate::simulation::{Simulation, gpu::tensor, storage::layout::TICK_BYTES};
use anyhow::Result;

#[derive(Clone, Copy)]
pub(in crate::simulation) enum CopyDirection {
    Save,
    Restore,
}

impl Simulation {
    fn read_state(&mut self, direction: CopyDirection) -> Result<Vec<u64>> {
        let mut values = match direction {
            CopyDirection::Save => {
                let mut ticks = Vec::new();
                self.device.read_ticks_into(&self.state, &mut ticks)?;
                ticks
            }
            CopyDirection::Restore => self.audited.read_ticks(&self.device, &self.state)?,
        };
        self.readback_bytes += (values.len() * TICK_BYTES) as u64;
        let count = self.metadata.actors.len();
        let stride = self.config.state_stride as usize;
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
            .research
            .as_ref()
            .map(|research| match direction {
                CopyDirection::Save => research.snapshot(&self.device),
                CopyDirection::Restore => research.audited_snapshot(&self.device),
            })
            .transpose()?;
        self.account_research_readbacks();
        Ok(State {
            people: self
                .demography
                .download(&self.device, &self.metadata, direction)?,
            day: match direction {
                CopyDirection::Save => self.day,
                CopyDirection::Restore => self.audited_day,
            },
            values,
            research,
            commercial_history: self.config.commercial_history(&self.device, direction)?,
            ..self.metadata.clone()
        })
    }
    pub fn download(&mut self) -> Result<State> {
        self.state_snapshot(CopyDirection::Save)
    }
    pub(in crate::simulation) fn copy_audited(&mut self, direction: CopyDirection) -> Result<()> {
        let started = StageTimer::on_day(ProfileChannel::Stages, self.day);
        if started.is_running() {
            eprintln!(
                "COPYSHAPE words={} modulo={}",
                self.state.meta.num_elements(),
                self.state.meta.num_elements() % 4
            );
        }
        started.synced(&self.device)?.report("COPYWAIT");
        match direction {
            CopyDirection::Save => self.snapshot_copy.save_state(
                &self.device,
                &self.state,
                &self.audited,
                self.config.state_stride as usize,
                self.scenario.ring(),
            ),
            CopyDirection::Restore => {
                self.audited.restore(&self.device, &self.state);
                if let Some(mask) = self.snapshot_copy.ring_mask() {
                    tensor::reset_ring_mask(&self.device, mask, tensor::RingMaskState::Unknown);
                }
            }
        }
        if let (Some(live), Some(audited)) = (
            self.config.commercial_buffer(CopyDirection::Save),
            self.config.commercial_buffer(CopyDirection::Restore),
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
        if let Some(research) = &self.research {
            match direction {
                CopyDirection::Save => research.save_audited(&self.device)?,
                CopyDirection::Restore => research.restore_audited(&self.device)?,
            }
        }
        self.account_research_readbacks();
        research_started
            .synced(&self.device)?
            .report("COPYRESEARCH");
        let demography_started = started.restarted();
        self.demography.copy(&self.device, direction);
        self.device.sync()?;
        demography_started.report("COPYDEMOGRAPHY");
        started.report(format_args!("AUDIT {} Copy", self.day));
        Ok(())
    }

    pub fn checkpoint(&mut self) -> Result<Checkpoint> {
        let state = self.state_snapshot(CopyDirection::Restore)?;
        Checkpoint::new(&self.scenario, &state)
    }
}
