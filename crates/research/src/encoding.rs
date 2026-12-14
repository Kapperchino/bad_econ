use super::layout::*;
use anyhow::{Context, Result};
use bad_econ_domain::{Identity, Row, Scenario, State, arithmetic::hex, research::*};
use bytemuck::Zeroable;
use sha2::{Digest, Sha256};

pub(super) struct Definitions {
    pub labs: Vec<LabLayout>,
    pub methods: Vec<MethodLayout>,
    pub projects: Vec<ProjectLayout>,
    pub machines: Vec<MachineLayout>,
    pub stocks: Vec<StockLayout>,
    pub strikes: Vec<StrikeLayout>,
}

impl Definitions {
    pub fn method_labs(&self) -> Vec<u32> {
        owners(self.labs.iter().map(|lab| lab.method_count))
    }

    pub fn project_labs(&self) -> Vec<u32> {
        owners(self.labs.iter().map(|lab| lab.project_count))
    }
}

fn owners(counts: impl Iterator<Item = u32>) -> Vec<u32> {
    (0u32..)
        .zip(counts)
        .flat_map(|(lab, count)| std::iter::repeat_n(lab, count as usize))
        .collect()
}

pub(super) struct EncodedResearch {
    pub definitions: Definitions,
    pub tables: ResearchTables,
    pub state: Vec<u32>,
    pub draws: usize,
    pub configuration_hash: String,
}

fn append(words: &mut Vec<u32>, values: &[u32]) -> Result<u32> {
    let offset = u32::try_from(words.len()).context("research buffer capacity exceeded")?;
    words.extend_from_slice(values);
    Ok(offset)
}

pub(super) fn actor_index(scenario: &Scenario, identity: Identity) -> Result<usize> {
    scenario
        .row_of(identity)
        .map(|Row(row)| row)
        .context("unknown research actor")
}

#[derive(Default)]
struct LabTables {
    labs: Vec<LabLayout>,
    methods: Vec<MethodLayout>,
    states: LabStateRows,
    projects: Vec<ProjectLayout>,
    project_states: ProjectStateRows,
}

impl LabTables {
    fn encode(config: &ResearchConfig, scenario: &Scenario, initial: &State) -> Result<Self> {
        config.labs.iter().try_fold(Self::default(), |tables, lab| {
            tables.with(lab, scenario, initial)
        })
    }

    fn with(mut self, lab: &ResearchLab, scenario: &Scenario, initial: &State) -> Result<Self> {
        let first_method = self.methods.len() as u32;
        let firm = actor_index(scenario, lab.owner)?;
        let good = initial
            .actors
            .kind(firm)
            .good()
            .context("research labs require a firm owner")?;
        self.methods.extend(
            lab.methods
                .iter()
                .map(|&method| MethodLayout::configured(scenario, method, good, firm)),
        );
        self.labs.push(LabLayout {
            first_method,
            method_count: self.methods.len() as u32 - first_method,
            owner: firm as u32,
            researcher: actor_index(scenario, lab.researcher)? as u32,
            first_project: self.projects.len() as u32,
            project_count: lab.projects.len() as u32,
            adoption: lab.adoption.into(),
            consent: lab.consent.into(),
            production_requirements: lab.production_requirements,
            discovered: lab.discovered,
            mastered: lab.mastered,
            permitted: lab.permitted,
            adopted: lab.adopted,
        });
        self.states.push(LabState {
            discovered: lab.discovered,
            mastered: lab.mastered,
            permitted: lab.permitted,
            adopted: lab.adopted,
            ..LabState::zeroed()
        });
        self.projects
            .extend(lab.projects.iter().map(ProjectLayout::from));
        self.project_states
            .extend(lab.projects.iter().map(|project| ProjectState {
                exposure: project.exposure,
                ..ProjectState::zeroed()
            }));
        Ok(self)
    }
}

fn configuration_hash(
    config: &ResearchConfig,
    configuration: &[u32],
    state: &[u32],
) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(b"bad-econ/research-configuration/ResearchCubekV4\0");
    hash.update(serde_json::to_vec(config)?);
    configuration
        .iter()
        .skip(1)
        .chain(state)
        .for_each(|word| hash.update(word.to_le_bytes()));
    Ok(hex(&hash.finalize()))
}

impl EncodedResearch {
    pub fn new(config: &ResearchConfig, scenario: &Scenario, initial: &State) -> Result<Self> {
        let config = ResearchConfig::new(config.clone(), &initial.actors)?;
        let labs = LabTables::encode(&config, scenario, initial)?;
        let machines = config
            .equipment
            .iter()
            .map(|machine| MachineLayout::configured(machine, scenario, initial))
            .collect::<Result<Vec<_>>>()?;
        let machine_states = config
            .equipment
            .iter()
            .map(|machine| MachineState {
                remaining: machine.remaining_service.into(),
                condition: machine.condition,
                ..MachineState::zeroed()
            })
            .collect::<MachineStateRows>();
        let stocks = config
            .natural_stocks
            .iter()
            .map(|stock| StockLayout::configured(stock, scenario, initial))
            .collect::<Result<Vec<_>>>()?;
        let stock_states = config
            .natural_stocks
            .iter()
            .map(|stock| StockState {
                stock: stock.stock,
                ..StockState::zeroed()
            })
            .collect::<StockStateRows>();
        let strikes = config
            .strikes
            .iter()
            .map(|strike| StrikeLayout::configured(strike, scenario))
            .collect::<Result<Vec<_>>>()?;
        let strike_states =
            std::iter::repeat_n(StrikeState::zeroed(), strikes.len()).collect::<StrikeStateRows>();
        let mut configuration = vec![0; Header::WORDS];
        let mut state = Vec::new();
        let header = Header {
            actors: initial.actors.len() as u32,
            tables: ResearchTables {
                lab_count: labs.labs.len() as u32,
                project_count: labs.projects.len() as u32,
                machine_count: machines.len() as u32,
                stock_count: stocks.len() as u32,
                strike_count: strikes.len() as u32,
                labs: append(
                    &mut configuration,
                    &labs.labs.iter().copied().collect::<LabLayoutRows>().words(),
                )?,
                methods: append(
                    &mut configuration,
                    &labs
                        .methods
                        .iter()
                        .copied()
                        .collect::<MethodLayoutRows>()
                        .words(),
                )?,
                method_count: labs.methods.len() as u32,
                projects: append(
                    &mut configuration,
                    &labs
                        .projects
                        .iter()
                        .copied()
                        .collect::<ProjectLayoutRows>()
                        .words(),
                )?,
                machines: append(
                    &mut configuration,
                    &machines
                        .iter()
                        .copied()
                        .collect::<MachineLayoutRows>()
                        .words(),
                )?,
                stocks: append(
                    &mut configuration,
                    &stocks.iter().copied().collect::<StockLayoutRows>().words(),
                )?,
                strikes: append(
                    &mut configuration,
                    &strikes
                        .iter()
                        .copied()
                        .collect::<StrikeLayoutRows>()
                        .words(),
                )?,
                lab_state: append(&mut state, &labs.states.words())?,
                project_state: append(&mut state, &labs.project_states.words())?,
                machine_state: append(&mut state, &machine_states.words())?,
                stock_state: append(&mut state, &stock_states.words())?,
                strike_state: append(&mut state, &strike_states.words())?,
            },
            seed: scenario.config().seed.into(),
        };
        configuration[..Header::WORDS].copy_from_slice(bytemuck::cast_slice(&[header]));
        state.resize(state.len().max(1), 0);
        let draws = [
            labs.labs.len(),
            labs.projects.len(),
            machines.len(),
            stocks.len(),
            strikes.len(),
            1,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        Ok(Self {
            configuration_hash: configuration_hash(&config, &configuration, &state)?,
            tables: header.tables,
            definitions: Definitions {
                labs: labs.labs,
                methods: labs.methods,
                projects: labs.projects,
                machines,
                stocks,
                strikes,
            },
            state,
            draws,
        })
    }
}
