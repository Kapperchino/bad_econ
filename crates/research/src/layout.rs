use super::access::{ResearchParameters, ResearchParametersLaunch};
use super::actor_index;
use anyhow::Result;
pub use bad_econ_compute::storage::rows::{row_layout, word_layout};
use bad_econ_domain::ledger::TickLayout;
use bad_econ_domain::{
    Good, MillModel, ProductionMethod, Scenario, State,
    codes::WordCode,
    research::{Equipment, NaturalStock, ResearchProject, ResearchSummary, StrikePolicy},
};
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

macro_rules! state_layout {
    ($rows:ident, $record:ident { $($field:ident : $ty:ty => $constant:ident),+ $(,)? }) => {
        row_layout!($rows, $record { $($field: $ty => $constant),+ });
        impl $record {
            pub fn read(words: &[u32], row: SnapshotRow) -> anyhow::Result<Self> {
                Ok(Self {
                    $($field: row.field(words, Self::$constant)?),+
                })
            }
        }
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResearchTable {
    Lab,
    Project,
    Machine,
    Stock,
    Strike,
}

#[repr(C)]
#[derive(CubeType, CubeLaunch, Clone, Copy, Pod, Zeroable)]
#[expand(derive(Clone))]
pub struct ResearchTables {
    pub lab_count: u32,
    pub project_count: u32,
    pub machine_count: u32,
    pub stock_count: u32,
    pub strike_count: u32,
    pub labs: u32,
    pub methods: u32,
    pub method_count: u32,
    pub projects: u32,
    pub machines: u32,
    pub stocks: u32,
    pub strikes: u32,
    pub lab_state: u32,
    pub project_state: u32,
    pub machine_state: u32,
    pub stock_state: u32,
    pub strike_state: u32,
}

impl ResearchTables {
    fn launch(self, records: u32) -> ResearchTablesLaunch {
        ResearchTablesLaunch {
            lab_count: self.lab_count,
            project_count: self.project_count,
            machine_count: self.machine_count,
            stock_count: self.stock_count,
            strike_count: self.strike_count,
            labs: self.labs - records,
            methods: self.methods - records,
            method_count: self.method_count,
            projects: self.projects - records,
            machines: self.machines - records,
            stocks: self.stocks - records,
            strikes: self.strikes - records,
            lab_state: self.lab_state,
            project_state: self.project_state,
            machine_state: self.machine_state,
            stock_state: self.stock_state,
            strike_state: self.strike_state,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Header {
    pub actors: u32,
    pub tables: ResearchTables,
    pub seed: TickLayout,
}

impl Header {
    pub const WORDS: usize = size_of::<Self>() / size_of::<u32>();

    pub fn launch(self, state_stride: u32, mills: MillModel) -> ResearchParametersLaunch {
        ResearchParametersLaunch {
            mills,
            state_stride,
            tables: self.tables.launch(Self::WORDS as u32),
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct KernelResearchConfig {
    pub parameters: ResearchParameters,
    pub records: TileTensor<'static>,
}

row_layout!(LabLayoutRows, LabLayout {
    owner: u32 => OWNER,
    first_method: u32 => FIRST_METHOD,
    method_count: u32 => METHOD_COUNT,
    researcher: u32 => RESEARCHER,
    first_project: u32 => FIRST_PROJECT,
    project_count: u32 => PROJECT_COUNT,
    adoption: u32 => ADOPTION,
    consent: u32 => CONSENT,
    production_requirements: u32 => PRODUCTION_REQUIREMENTS,
    discovered: u32 => DISCOVERED,
    mastered: u32 => MASTERED,
    permitted: u32 => PERMITTED,
    adopted: u32 => ADOPTED,
});

row_layout!(ProjectLayoutRows, ProjectLayout {
    prerequisites: u32 => PREREQUISITES,
    outcomes: u32 => OUTCOMES,
    inputs: [u32; Good::COUNT] => INPUTS,
    labor_minutes: u32 => LABOR_MINUTES,
    minimum_effort: u32 => MINIMUM_EFFORT,
    pioneer_effort: u32 => PIONEER_EFFORT,
    capacity: u32 => CAPACITY,
    relatedness: u32 => RELATEDNESS,
    shape: u32 => SHAPE,
    signal: u32 => SIGNAL,
});

row_layout!(MachineLayoutRows, MachineLayout {
    firm: u32 => FIRM,
    initial_service: TickLayout => INITIAL_SERVICE,
    maximum_packets: u32 => MAXIMUM_PACKETS,
    nameplate: u32 => NAMEPLATE,
    downtime: u32 => DOWNTIME,
    wear: u32 => WEAR,
    maintenance_good: u32 => MAINTENANCE_GOOD,
    maintenance_ticks: u32 => MAINTENANCE_TICKS,
    restoration: u32 => RESTORATION,
});

row_layout!(StockLayoutRows, StockLayout {
    firm: u32 => FIRM,
    maximum_packets: u32 => MAXIMUM_PACKETS,
    capacity: u32 => CAPACITY,
    renewal: u32 => RENEWAL,
    extraction: u32 => EXTRACTION,
});

row_layout!(StrikeLayoutRows, StrikeLayout {
    household: u32 => HOUSEHOLD,
    grievance: u32 => GRIEVANCE,
    solidarity: u32 => SOLIDARITY,
    trust: u32 => TRUST,
    efficacy: u32 => EFFICACY,
    peers: u32 => PEERS,
    cost: u32 => COST,
    risk: u32 => RISK,
});

state_layout!(LabStateRows, LabState {
    discovered: u32 => DISCOVERED,
    mastered: u32 => MASTERED,
    permitted: u32 => PERMITTED,
    adopted: u32 => ADOPTED,
    consumed: [TickLayout; Good::COUNT] => CONSUMED,
});

state_layout!(ProjectStateRows, ProjectState {
    attempts: TickLayout => ATTEMPTS,
    discoveries: TickLayout => DISCOVERIES,
    exposure: u32 => EXPOSURE,
    outcome: u32 => OUTCOME,
    probability: u32 => PROBABILITY,
});

state_layout!(MachineStateRows, MachineState {
    remaining: TickLayout => REMAINING,
    condition: u32 => CONDITION,
    produced_before: TickLayout => PRODUCED_BEFORE,
    consumed: TickLayout => CONSUMED,
    maintenance_restoration: u32 => MAINTENANCE_RESTORATION,
});

state_layout!(StockStateRows, StockState {
    stock: u32 => STOCK,
    produced_before: TickLayout => PRODUCED_BEFORE,
    extracted: TickLayout => EXTRACTED,
});

state_layout!(StrikeStateRows, StrikeState {
    score: u32 => SCORE,
    probability: u32 => PROBABILITY,
    participation: u32 => PARTICIPATION,
});

word_layout!(SummaryLayout {
    consumed: [TickLayout; Good::COUNT] => CONSUMED,
    attempts: TickLayout => ATTEMPTS,
    discoveries: TickLayout => DISCOVERIES,
    remaining_service: TickLayout => REMAINING_SERVICE,
    natural_stock: TickLayout => NATURAL_STOCK,
    striking: TickLayout => STRIKING,
});

impl SummaryLayout {
    pub fn research_summary(&self) -> ResearchSummary {
        ResearchSummary {
            consumed: self.consumed.map(u64::from).into(),
            attempts: self.attempts.into(),
            discoveries: self.discoveries.into(),
            remaining_service: self.remaining_service.into(),
            natural_stock: self.natural_stock.into(),
            striking: self.striking.into(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SnapshotTable {
    offset: usize,
    count: usize,
}

impl SnapshotTable {
    pub fn new(offset: usize, count: usize) -> Self {
        Self { offset, count }
    }

    pub fn end<T>(self) -> usize {
        self.offset + self.count * size_of::<T>() / size_of::<u32>()
    }

    pub fn row(self, index: usize) -> Option<SnapshotRow> {
        (index < self.count).then_some(SnapshotRow { table: self, index })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SnapshotRow {
    table: SnapshotTable,
    index: usize,
}

impl SnapshotRow {
    fn field<T: Pod>(self, words: &[u32], column: usize) -> anyhow::Result<T> {
        use anyhow::Context;
        let width = size_of::<T>() / size_of::<u32>();
        let start = self.table.offset + column * self.table.count + self.index * width;
        let value = words
            .get(start..start + width)
            .context("incomplete research observation")?;
        Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(value)))
    }
}

row_layout!(MethodLayoutRows, MethodLayout {
    identity: u32 => IDENTITY,
    requirements: u32 => REQUIREMENTS,
    labor_minutes: u32 => LABOR_MINUTES,
    input_ticks: u32 => INPUT_TICKS,
    output_ticks: u32 => OUTPUT_TICKS,
    first_input: u32 => FIRST_INPUT,
    second_input: u32 => SECOND_INPUT,
});

impl MethodLayout {
    pub(super) fn configured(
        scenario: &Scenario,
        method: ProductionMethod,
        good: Good,
        firm: usize,
    ) -> Self {
        let recipe = bad_econ_domain::food::configured_upgrade(
            scenario.config(),
            method,
            good,
            scenario.configured_technique(firm),
        );
        Self {
            identity: method.word(),
            requirements: method.technology().word(),
            labor_minutes: recipe.technique.labor_minutes,
            input_ticks: recipe.technique.input_ticks,
            output_ticks: recipe.technique.output_ticks,
            first_input: recipe.inputs[0].map_or(0, Good::word),
            second_input: recipe.inputs[1].map_or(0, Good::word),
        }
    }
}

impl From<&ResearchProject> for ProjectLayout {
    fn from(project: &ResearchProject) -> Self {
        Self {
            prerequisites: project.prerequisites,
            outcomes: project.outcomes,
            inputs: project.inputs,
            labor_minutes: project.labor_minutes,
            minimum_effort: project.minimum_effort,
            pioneer_effort: project.pioneer_effort,
            capacity: project.capacity,
            relatedness: project.relatedness,
            shape: project.shape,
            signal: project.exposure_signal,
        }
    }
}

impl MachineLayout {
    pub(super) fn configured(
        machine: &Equipment,
        scenario: &Scenario,
        initial: &State,
    ) -> Result<Self> {
        let firm = actor_index(scenario, machine.firm)?;
        Ok(Self {
            firm: firm as u32,
            initial_service: machine.remaining_service.into(),
            maximum_packets: initial.actors.at(firm).capacity,
            nameplate: machine.nameplate,
            downtime: machine.downtime,
            wear: machine.wear_per_packet,
            maintenance_good: machine.maintenance_good.word(),
            maintenance_ticks: machine.maintenance_ticks,
            restoration: machine.restoration_per_tick,
        })
    }
}

impl StockLayout {
    pub(super) fn configured(
        stock: &NaturalStock,
        scenario: &Scenario,
        initial: &State,
    ) -> Result<Self> {
        let firm = actor_index(scenario, stock.firm)?;
        Ok(Self {
            firm: firm as u32,
            maximum_packets: initial.actors.at(firm).capacity,
            capacity: stock.capacity,
            renewal: stock.renewal_rate,
            extraction: stock.extraction_per_packet,
        })
    }
}

impl StrikeLayout {
    pub(super) fn configured(strike: &StrikePolicy, scenario: &Scenario) -> Result<Self> {
        Ok(Self {
            household: actor_index(scenario, strike.household)? as u32,
            grievance: strike.grievance,
            solidarity: strike.solidarity,
            trust: strike.trust,
            efficacy: strike.efficacy,
            peers: strike.peers,
            cost: strike.cost,
            risk: strike.risk,
        })
    }
}
