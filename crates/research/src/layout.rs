use super::encoding::actor_index;
use anyhow::Result;
use bad_econ_compute::storage::{layout::TICK_WORDS, rows::row_layout};
use bad_econ_domain::ledger::TickLayout;
use bad_econ_domain::{
    Good, ProductionMethod, Scenario, State,
    codes::WordCode,
    research::{Equipment, NaturalStock, ResearchProject, StrikePolicy},
};
use bytemuck::{Pod, Zeroable};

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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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
    pub fn consumption(&self) -> Consumption {
        let labs = self.lab_count as usize;
        Consumption {
            start: self.lab_state as usize + LabState::CONSUMED * labs,
            labs,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Consumption {
    start: usize,
    labs: usize,
}

#[derive(Clone, Copy)]
struct Grid {
    rows: usize,
    columns: usize,
}

impl Consumption {
    pub fn saved(self, stored: &[u32]) -> Vec<u32> {
        self.turned(
            stored,
            Grid {
                rows: Good::COUNT,
                columns: self.labs,
            },
        )
    }

    pub fn stored(self, saved: &[u32]) -> Vec<u32> {
        self.turned(
            saved,
            Grid {
                rows: self.labs,
                columns: Good::COUNT,
            },
        )
    }

    fn turned(self, words: &[u32], grid: Grid) -> Vec<u32> {
        let (before, rest) = words.split_at(self.start);
        let (amounts, after) = rest.split_at(grid.rows * grid.columns * TICK_WORDS);
        let turned = (0..grid.columns).flat_map(|column| {
            (0..grid.rows).flat_map(move |row| {
                let at = (row * grid.columns + column) * TICK_WORDS;
                &amounts[at..at + TICK_WORDS]
            })
        });
        before.iter().chain(turned).chain(after).copied().collect()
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
    first_input_ticks: u32 => FIRST_INPUT_TICKS,
    second_input_ticks: u32 => SECOND_INPUT_TICKS,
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
        let [first_input, second_input] = recipe.inputs.map(|input| input.map_or(0, Good::word));
        Self {
            identity: method.word(),
            requirements: method.technology().word(),
            labor_minutes: recipe.technique.labor_minutes,
            first_input_ticks: recipe.technique.input_ticks.first(),
            second_input_ticks: recipe.technique.input_ticks.second(),
            output_ticks: recipe.technique.output_ticks,
            first_input,
            second_input,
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
