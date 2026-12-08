use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::gpu::snapshot::{RingMaskState, reset_ring_mask};
use bad_econ_domain::{Checkpoint, State};
use bad_econ_economy::recovery::CopyDirection;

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
                    .world
                    .device
                    .read_ticks_into(&self.simulation.world.economy.state, &mut ticks)?;
                ticks
            }
            CopyDirection::Restore => self.simulation.world.recovery.audited.read_ticks(
                &self.simulation.world.device,
                &self.simulation.world.economy.state,
            )?,
        };
        let count = self.simulation.world.metadata.actors.len();
        let stride = self.simulation.world.economy.config.state_stride as usize;
        if stride != count {
            for field in 1..self.simulation.world.scenario.fields() {
                values.copy_within(field * stride..field * stride + count, field * count);
            }
            values.truncate(count * self.simulation.world.scenario.fields());
        }
        Ok(values)
    }

    pub(crate) fn state_snapshot(&mut self, direction: CopyDirection) -> Result<State> {
        let values = self.read_state(direction)?;
        let world = &self.simulation.world;
        let mut state = State {
            day: match direction {
                CopyDirection::Save => world.clock.day,
                CopyDirection::Restore => world.clock.audited_day,
            },
            values,
            ..world.metadata.clone()
        };
        self.simulation
            .subsystems
            .all()
            .into_iter()
            .try_for_each(|subsystem| subsystem.record(world, direction, &mut state))?;
        Ok(state)
    }

    pub(crate) fn download(&mut self) -> Result<State> {
        self.state_snapshot(CopyDirection::Save)
    }

    pub(crate) fn copy_audited(&mut self, direction: CopyDirection) -> Result<()> {
        match direction {
            CopyDirection::Save => self.simulation.world.recovery.snapshot_copy.save_state(
                &self.simulation.world.device,
                &self.simulation.world.economy.state,
                &self.simulation.world.recovery.audited,
                self.simulation.world.economy.config.state_stride as usize,
                self.simulation.world.scenario.layout(),
            ),
            CopyDirection::Restore => {
                self.simulation.world.recovery.audited.restore(
                    &self.simulation.world.device,
                    &self.simulation.world.economy.state,
                );
                if let Some(mask) = self.simulation.world.recovery.snapshot_copy.ring_mask() {
                    reset_ring_mask(&self.simulation.world.device, mask, RingMaskState::Unknown);
                }
            }
        }
        let world = &self.simulation.world;
        self.simulation
            .subsystems
            .all()
            .into_iter()
            .try_for_each(|subsystem| subsystem.preserve(world, direction))?;
        self.simulation.world.device.sync()?;
        Ok(())
    }

    pub(crate) fn checkpoint(&mut self) -> Result<Checkpoint> {
        let state = self.state_snapshot(CopyDirection::Restore)?;
        Checkpoint::new(&self.simulation.world.scenario, &state)
    }
}
