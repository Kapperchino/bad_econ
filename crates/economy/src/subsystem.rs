use super::recovery::CopyDirection;
use super::world::World;
use anyhow::Result;
use bad_econ_domain::{Phase, PhaseEvidence, State};

#[derive(Clone, Copy, Debug)]
pub enum Trace {
    Record,
    Discard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Prepare,
    Open,
    Main,
    Close,
}

#[derive(Clone, Copy)]
pub struct Step {
    pub phase: Phase,
    pub slot: Slot,
    pub trace: Trace,
}

pub trait Subsystem {
    fn step(&mut self, world: &mut World, step: Step, evidence: &mut PhaseEvidence) -> Result<()>;

    fn preserve(&self, _world: &World, _direction: CopyDirection) -> Result<()> {
        Ok(())
    }

    fn record(&self, _world: &World, _direction: CopyDirection, _state: &mut State) -> Result<()> {
        Ok(())
    }
}

impl<T: Subsystem> Subsystem for Option<T> {
    fn step(&mut self, world: &mut World, step: Step, evidence: &mut PhaseEvidence) -> Result<()> {
        self.as_mut()
            .map_or(Ok(()), |subsystem| subsystem.step(world, step, evidence))
    }

    fn preserve(&self, world: &World, direction: CopyDirection) -> Result<()> {
        self.as_ref()
            .map_or(Ok(()), |subsystem| subsystem.preserve(world, direction))
    }

    fn record(&self, world: &World, direction: CopyDirection, state: &mut State) -> Result<()> {
        self.as_ref().map_or(Ok(()), |subsystem| {
            subsystem.record(world, direction, state)
        })
    }
}
