use super::layout::{
    LabState, MachineState, ProjectState, SnapshotRow, SnapshotTable, StockState, StrikeState,
};
use super::{
    strikes::StrikeScore,
    tables::{AttemptOutcome, StrikeParticipation},
};
use anyhow::{Context, Result};
use bad_econ_domain::{
    Good,
    codes::WordCode,
    research::{ResearchConfig, ResearchSnapshot},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquipmentObservation {
    pub remaining_service: u64,
    pub condition: u32,
    pub maintenance_consumed: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabObservation {
    pub discovered: u32,
    pub mastered: u32,
    pub permitted: u32,
    pub adopted: u32,
    pub consumed: [u64; Good::COUNT],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectObservation {
    pub attempts: u64,
    pub discoveries: u64,
    pub exposure: u32,
    pub outcome: AttemptOutcome,
    pub probability: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StockObservation {
    pub stock: u32,
    pub extracted: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrikeObservation {
    pub score: i32,
    pub probability: u32,
    pub participation: StrikeParticipation,
}

struct SnapshotLayout {
    labs: SnapshotTable,
    projects: SnapshotTable,
    machines: SnapshotTable,
    stocks: SnapshotTable,
    strikes: SnapshotTable,
}

impl SnapshotLayout {
    fn new(config: &ResearchConfig) -> Self {
        let labs = SnapshotTable::new(0, config.labs.len());
        let projects = SnapshotTable::new(
            labs.end::<LabState>(),
            config.labs.iter().map(|lab| lab.projects.len()).sum(),
        );
        let machines = SnapshotTable::new(projects.end::<ProjectState>(), config.equipment.len());
        let stocks =
            SnapshotTable::new(machines.end::<MachineState>(), config.natural_stocks.len());
        let strikes = SnapshotTable::new(stocks.end::<StockState>(), config.strikes.len());
        Self {
            labs,
            projects,
            machines,
            stocks,
            strikes,
        }
    }

    fn project(&self, config: &ResearchConfig, lab: usize, project: usize) -> Option<SnapshotRow> {
        let preceding = config
            .labs
            .get(..lab)?
            .iter()
            .map(|lab| lab.projects.len())
            .sum::<usize>();
        config
            .labs
            .get(lab)
            .filter(|lab| project < lab.projects.len())
            .and_then(|_| self.projects.row(preceding + project))
    }
}

pub struct SnapshotReader<'a> {
    config: &'a ResearchConfig,
    words: &'a [u32],
    layout: SnapshotLayout,
}

impl<'a> SnapshotReader<'a> {
    pub fn new(config: &'a ResearchConfig, snapshot: &'a ResearchSnapshot) -> Self {
        Self {
            config,
            words: &snapshot.words,
            layout: SnapshotLayout::new(config),
        }
    }

    pub fn lab(&self, index: usize) -> Result<LabObservation> {
        let row = self
            .layout
            .labs
            .row(index)
            .context("unknown lab observation")?;
        let state = LabState::read(self.words, row)?;
        Ok(LabObservation {
            discovered: state.discovered,
            mastered: state.mastered,
            permitted: state.permitted,
            adopted: state.adopted,
            consumed: state.consumed.map(u64::from),
        })
    }

    pub fn project(&self, lab: usize, project: usize) -> Result<ProjectObservation> {
        let row = self
            .layout
            .project(self.config, lab, project)
            .context("unknown project observation")?;
        let state = ProjectState::read(self.words, row)?;
        Ok(ProjectObservation {
            attempts: state.attempts.into(),
            discoveries: state.discoveries.into(),
            exposure: state.exposure,
            outcome: AttemptOutcome::decode(state.outcome)?,
            probability: state.probability,
        })
    }

    pub fn stock(&self, index: usize) -> Result<StockObservation> {
        let row = self
            .layout
            .stocks
            .row(index)
            .context("unknown stock observation")?;
        let state = StockState::read(self.words, row)?;
        Ok(StockObservation {
            stock: state.stock,
            extracted: state.extracted.into(),
        })
    }

    pub fn strike(&self, index: usize) -> Result<StrikeObservation> {
        let row = self
            .layout
            .strikes
            .row(index)
            .context("unknown strike observation")?;
        let state = StrikeState::read(self.words, row)?;
        Ok(StrikeObservation {
            score: StrikeScore::stored(state.score).signed(),
            probability: state.probability,
            participation: StrikeParticipation::decode(state.participation)?,
        })
    }

    pub fn equipment(&self, index: usize) -> Result<EquipmentObservation> {
        let row = self
            .layout
            .machines
            .row(index)
            .context("unknown equipment observation")?;
        let state = MachineState::read(self.words, row)?;
        Ok(EquipmentObservation {
            remaining_service: state.remaining.into(),
            condition: state.condition,
            maintenance_consumed: state.consumed.into(),
        })
    }
}
