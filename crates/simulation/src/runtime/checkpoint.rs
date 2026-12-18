use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::gpu::snapshot::{RingMaskState, reset_ring_mask};
use bad_econ_domain::{Checkpoint, State};
use bad_econ_economy::recovery::CopyDirection;

pub(crate) struct StateTransfer<'a> {
    simulation: &'a Simulation,
}

impl<'a> StateTransfer<'a> {
    pub(crate) fn new(simulation: &'a Simulation) -> Self {
        Self { simulation }
    }

    fn read_state(&self, direction: CopyDirection) -> Result<Vec<u64>> {
        let world = &self.simulation.world;
        let live = &world.economy.state;
        let cells = match direction {
            CopyDirection::Save => {
                let mut ticks = Vec::new();
                world.device.read_ticks_into(live, &mut ticks)?;
                ticks
            }
            CopyDirection::Restore => world.recovery.audited.read_ticks(&world.device, live)?,
        };
        Ok(world
            .economy
            .config
            .shape()
            .load(&cells, world.metadata.actors.len()))
    }

    fn state_snapshot(&self, direction: CopyDirection) -> Result<State> {
        let Simulation {
            world, subsystems, ..
        } = self.simulation;
        let (day, legislation) = match direction {
            CopyDirection::Save => (world.clock.day, world.economy.config.legislation),
            CopyDirection::Restore => (world.clock.audited_day, world.metadata.legislation),
        };
        let mut state = State {
            day,
            legislation,
            bill: world.metadata.bill.filter(|bill| *bill != legislation),
            values: self.read_state(direction)?,
            ..world.metadata.clone()
        };
        subsystems
            .all()
            .into_iter()
            .try_for_each(|subsystem| subsystem.record(world, direction, &mut state))?;
        Ok(state)
    }

    pub(crate) fn download(&self) -> Result<State> {
        self.state_snapshot(CopyDirection::Save)
    }

    pub(crate) fn copy_audited(&self, direction: CopyDirection) -> Result<()> {
        let Simulation {
            world, subsystems, ..
        } = self.simulation;
        let recovery = &world.recovery;
        let live = &world.economy.state;
        match direction {
            CopyDirection::Save => recovery.snapshot_copy.save_state(
                &world.device,
                live,
                &recovery.audited,
                world.economy.config.shape().ring_words(),
            ),
            CopyDirection::Restore => {
                recovery.audited.restore(&world.device, live);
                if let Some(mask) = recovery.snapshot_copy.ring_mask() {
                    reset_ring_mask(&world.device, mask, RingMaskState::Unknown);
                }
            }
        }
        subsystems
            .all()
            .into_iter()
            .try_for_each(|subsystem| subsystem.preserve(world, direction))?;
        world.device.sync()
    }

    pub(crate) fn checkpoint(&self) -> Result<Checkpoint> {
        let state = self.state_snapshot(CopyDirection::Restore)?;
        Checkpoint::new(&self.simulation.world.scenario, &state)
    }
}
