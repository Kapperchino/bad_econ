use crate::{
    Simulation,
    registry::{MigrationRegistry, settlement::SettlementBatch},
};
use anyhow::Result;
use bad_econ_core::world::Version;
use bad_econ_demography::DemographyRuntime;
use bad_econ_domain::{ActorRows, NextIdentity, OccupiedGround, State};

#[derive(Default)]
pub(crate) struct Revision {
    pub metadata: Option<State>,
    pub actors: Option<ActorRows>,
    pub settlement: Option<SettlementBatch>,
    pub ground: Option<Vec<OccupiedGround>>,
    pub next_identity: Option<NextIdentity>,
    pub demography: Option<DemographyRuntime>,
}

pub(crate) enum Undo {
    Revised(Box<Revision>),
    Rebuilt(Box<Simulation>),
}

impl Revision {
    pub fn reverse(self, simulation: &mut Simulation) -> Result<()> {
        let metadata = &mut simulation.world.metadata;
        if let Some(mut settlement) = self.settlement {
            settlement.exchange_shares(metadata);
        }
        if let Some(actors) = self.actors {
            metadata.actors = actors;
        }
        if let Some(ground) = self.ground {
            metadata.ground = ground;
        }
        if let Some(next_identity) = self.next_identity {
            metadata.next_identity = next_identity;
        }
        if let Some(held) = self.metadata {
            *metadata = held;
        }
        if let Some(demography) = self.demography {
            simulation.demography = demography;
        }
        let audited = State {
            values: simulation.world.ledger(Version::Audited)?,
            ..simulation.world.metadata.clone()
        };
        simulation.migrations = MigrationRegistry::new(&audited);
        Ok(())
    }
}
