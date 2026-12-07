use crate::simulation::system::AsBufferArg;
mod access;
pub mod capabilities;
mod capacity;
mod kernels;
mod layout;
mod monitor;
mod nonlinear;
mod projects;

use self::{
    kernels::{ResearchInputLaunch, ResearchStage, ResearchSystem, WORD, WORK},
    layout::*,
};
use super::{
    Device,
    gpu::control::{ControlBuffer, ControlWords},
    storage::{codes::ConsentCode, flags::CONTROL_WORDS, layout::WORD_BYTES},
    system::{System, Tiling},
};
use crate::arithmetic::hex;
use crate::domain::{
    Good, MillModel, Phase, ProductionMethod, Scenario, State, codes::WordCode, research::*,
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use bytemuck::Zeroable;
use kernels::AdoptionCode;
pub use kernels::{AttemptOutcome, StrikeParticipation, StrikeScore};
use sha2::{Digest, Sha256};
use std::sync::Arc;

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

impl From<&SummaryLayout> for ResearchSummary {
    fn from(summary: &SummaryLayout) -> Self {
        Self {
            consumed: summary.consumed.map(u64::from).into(),
            attempts: summary.attempts.into(),
            discoveries: summary.discoveries.into(),
            remaining_service: summary.remaining_service.into(),
            natural_stock: summary.natural_stock.into(),
            striking: summary.striking.into(),
        }
    }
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

impl ResearchSnapshot {
    pub fn lab(&self, config: &ResearchConfig, index: usize) -> Result<LabObservation> {
        let row = SnapshotLayout::new(config)
            .labs
            .row(index)
            .context("unknown lab observation")?;
        let state = LabState::read(&self.words, row)?;
        Ok(LabObservation {
            discovered: state.discovered,
            mastered: state.mastered,
            permitted: state.permitted,
            adopted: state.adopted,
            consumed: state.consumed.map(u64::from),
        })
    }

    pub fn project(
        &self,
        config: &ResearchConfig,
        lab: usize,
        project: usize,
    ) -> Result<ProjectObservation> {
        let row = SnapshotLayout::new(config)
            .project(config, lab, project)
            .context("unknown project observation")?;
        let state = ProjectState::read(&self.words, row)?;
        Ok(ProjectObservation {
            attempts: state.attempts.into(),
            discoveries: state.discoveries.into(),
            exposure: state.exposure,
            outcome: AttemptOutcome::decode(state.outcome)?,
            probability: state.probability,
        })
    }

    pub fn stock(&self, config: &ResearchConfig, index: usize) -> Result<StockObservation> {
        let row = SnapshotLayout::new(config)
            .stocks
            .row(index)
            .context("unknown stock observation")?;
        let state = StockState::read(&self.words, row)?;
        Ok(StockObservation {
            stock: state.stock,
            extracted: state.extracted.into(),
        })
    }

    pub fn strike(&self, config: &ResearchConfig, index: usize) -> Result<StrikeObservation> {
        let row = SnapshotLayout::new(config)
            .strikes
            .row(index)
            .context("unknown strike observation")?;
        let state = StrikeState::read(&self.words, row)?;
        Ok(StrikeObservation {
            score: StrikeScore::stored(state.score).signed(),
            probability: state.probability,
            participation: StrikeParticipation::decode(state.participation)?,
        })
    }

    pub fn equipment(&self, config: &ResearchConfig, index: usize) -> Result<EquipmentObservation> {
        let row = SnapshotLayout::new(config)
            .machines
            .row(index)
            .context("unknown equipment observation")?;
        let state = MachineState::read(&self.words, row)?;
        Ok(EquipmentObservation {
            remaining_service: state.remaining.into(),
            condition: state.condition,
            maintenance_consumed: state.consumed.into(),
        })
    }
}

struct EncodedResearch {
    header: Header,
    configuration: Vec<u32>,
    state: Vec<u32>,
    work_items: usize,
    configuration_hash: String,
}

struct ResearchLaunch<'a> {
    control: &'a CubeTensor,
    main: &'a CubeTensor,
    state: &'a CubeTensor,
    stage: ResearchStage,
    day: u32,
}

fn word_count(tensor: &CubeTensor) -> usize {
    tensor.meta.num_elements() * tensor.elem_size() / WORD_BYTES
}

fn append(words: &mut Vec<u32>, values: &[u32]) -> Result<u32> {
    let offset = u32::try_from(words.len()).context("research buffer capacity exceeded")?;
    words.extend_from_slice(values);
    Ok(offset)
}

fn actor_index(scenario: &Scenario, identity: u64) -> Result<usize> {
    scenario
        .index_of(identity)
        .context("unknown research actor")
}

impl MethodLayout {
    fn configured(scenario: &Scenario, method: ProductionMethod, good: Good, firm: usize) -> Self {
        let recipe = crate::domain::food::configured_upgrade(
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

#[derive(Default)]
struct LabTables {
    labs: LabLayoutRows,
    methods: MethodLayoutRows,
    states: LabStateRows,
    projects: ProjectLayoutRows,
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
            adoption: AdoptionCode::from(lab.adoption).into(),
            consent: ConsentCode::from(lab.consent).into(),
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

impl MachineLayout {
    fn configured(machine: &Equipment, scenario: &Scenario, initial: &State) -> Result<Self> {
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
    fn configured(stock: &NaturalStock, scenario: &Scenario, initial: &State) -> Result<Self> {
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
    fn configured(strike: &StrikePolicy, scenario: &Scenario) -> Result<Self> {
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
    fn new(config: &ResearchConfig, scenario: &Scenario, initial: &State) -> Result<Self> {
        let config = ResearchConfig::new(config.clone(), &initial.actors)?;
        let labs = LabTables::encode(&config, scenario, initial)?;
        let machines = config
            .equipment
            .iter()
            .map(|machine| MachineLayout::configured(machine, scenario, initial))
            .collect::<Result<MachineLayoutRows>>()?;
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
            .collect::<Result<StockLayoutRows>>()?;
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
            .collect::<Result<StrikeLayoutRows>>()?;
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
                labs: append(&mut configuration, &labs.labs.words())?,
                methods: append(&mut configuration, &labs.methods.words())?,
                method_count: labs.methods.len() as u32,
                projects: append(&mut configuration, &labs.projects.words())?,
                machines: append(&mut configuration, &machines.words())?,
                stocks: append(&mut configuration, &stocks.words())?,
                strikes: append(&mut configuration, &strikes.words())?,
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
        let work_items = [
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
            header,
            configuration_hash: configuration_hash(&config, &configuration, &state)?,
            configuration,
            state,
            work_items,
        })
    }
}

#[derive(Clone)]
pub struct ResearchRuntime {
    historical_mills: u32,
    header: Header,
    state_stride: u32,
    configuration: CubeTensor,
    state: CubeTensor,
    audited: CubeTensor,
    table: CubeTensor,
    seed: u64,
    summary: CubeTensor,
    summary_shards: CubeTensor,
    control: ControlBuffer,
    dummy: CubeTensor,
    work_items: usize,
    state_words: usize,
    configuration_hash: String,
    capacity_limits: Arc<[CapacityLimit]>,
}

struct CapacityLimit {
    actor: usize,
    maximum: u32,
}

impl ResearchRuntime {
    pub fn new(
        device: &Device,
        config: &ResearchConfig,
        scenario: &Scenario,
        initial: &State,
    ) -> Result<Self> {
        let encoded = EncodedResearch::new(config, scenario, initial)?;
        let capacity_limits = config
            .equipment
            .iter()
            .map(|machine| machine.firm)
            .chain(config.natural_stocks.iter().map(|stock| stock.firm))
            .map(|identity| {
                let actor = scenario
                    .index_of(identity)
                    .context("unknown research actor")?;
                Ok(CapacityLimit {
                    actor,
                    maximum: initial.actors.at(actor).capacity,
                })
            })
            .collect::<Result<Arc<[_]>>>()?;
        let runtime = Self {
            historical_mills: u32::from(
                scenario.config().historical_mills() == MillModel::Historical,
            ),
            header: encoded.header,
            state_stride: initial.actors.len() as u32,
            configuration: device.tensor(&encoded.configuration[Header::WORDS..]),
            state: device.tensor(&encoded.state),
            audited: device.empty(encoded.state.len()),
            table: device.tensor(&nonlinear::HAZARD_TABLE),
            seed: u64::from(encoded.header.seed),
            summary: device.empty(SummaryLayout::WORDS),
            summary_shards: device
                .empty(SummaryLayout::WORDS * encoded.work_items.div_ceil(128).clamp(1, 256)),
            control: ControlBuffer::new(device),
            dummy: device.tensor(&[0; 2]),
            work_items: encoded.work_items,
            state_words: encoded.state.len(),
            configuration_hash: encoded.configuration_hash,
            capacity_limits,
        };
        runtime.save_audited(device)?;
        Ok(runtime)
    }

    pub fn restore(
        device: &Device,
        config: &ResearchConfig,
        scenario: &Scenario,
        initial: &State,
        snapshot: &ResearchSnapshot,
    ) -> Result<Self> {
        let runtime = Self::new(device, config, scenario, initial)?;
        let admitted = snapshot.profile == RESEARCH_PROFILE
            && snapshot.table_hash == RESEARCH_TABLE_HASH
            && snapshot.words.len() == runtime.state_words
            && snapshot.configuration_hash == runtime.configuration_hash;
        admitted
            .then_some(())
            .context("research checkpoint profile, table, configuration or shape mismatch")?;
        device.write(&runtime.state, &snapshot.words);
        runtime.run(device, &runtime.dummy, &[ResearchStage::Audit], 0)?;
        (runtime.summary(device)? == snapshot.summary)
            .then_some(())
            .context("research checkpoint summary mismatch")?;
        runtime.save_audited(device)?;
        Ok(runtime)
    }

    fn run(
        &self,
        device: &Device,
        main: &CubeTensor,
        stages: &[ResearchStage],
        day: u32,
    ) -> Result<()> {
        match stages {
            [] => Ok(()),
            stages => {
                self.control.clear(device);
                self.enqueue(device, main, self.control.tensor(), stages, day)?;
                self.control.check(device)
            }
        }
    }

    fn enqueue(
        &self,
        device: &Device,
        main: &CubeTensor,
        control: &CubeTensor,
        stages: &[ResearchStage],
        day: u32,
    ) -> Result<()> {
        stages.iter().try_for_each(|&stage| {
            self.dispatch(
                device,
                ResearchLaunch {
                    main,
                    state: &self.state,
                    control,
                    stage,
                    day,
                },
            )
        })
    }

    fn dispatch(&self, device: &Device, launch: ResearchLaunch<'_>) -> Result<()> {
        let samples = match launch.stage {
            ResearchStage::Strike => super::gpu::random::samples(
                device,
                self.seed,
                u64::from(launch.day),
                super::gpu::random::Stream::Strikes,
                [self.work_items],
            )?,
            ResearchStage::Attempt => super::gpu::random::samples(
                device,
                self.seed,
                u64::from(launch.day),
                super::gpu::random::Stream::Research,
                [self.work_items],
            )?,
            _ => super::gpu::tensor::empty(device, [0]),
        };
        let count = match launch.stage {
            ResearchStage::Summary => self.summary_shards.meta.shape()[0] / 2,
            _ => self.work_items,
        };
        let output = match launch.stage {
            ResearchStage::Summary => &self.summary_shards,
            _ => &self.summary,
        };
        let operands = [
            launch.main,
            launch.state,
            &self.configuration,
            &self.table,
            &samples,
            output,
        ];
        let span = operands
            .iter()
            .map(|tensor| word_count(tensor))
            .max()
            .unwrap_or(1);
        ResearchSystem::launch_tiled(
            device,
            Tiling::over(WORK, count, device.workgroup).axis(WORD, span),
            |binder| ResearchInputLaunch {
                main: binder.bind(launch.main, &[WORD], &[word_count(launch.main)]),
                state: binder.bind(launch.state, &[WORD], &[word_count(launch.state)]),
                config: KernelResearchConfigLaunch {
                    parameters: self.header.launch(self.state_stride, self.historical_mills),
                    records: binder.bind(
                        &self.configuration,
                        &[WORD],
                        &[word_count(&self.configuration)],
                    ),
                },
                table: binder.bind(&self.table, &[WORD], &[word_count(&self.table)]),
                samples: binder.bind(&samples, &[WORD], &[word_count(&samples)]),
                output: binder.bind(output, &[WORD], &[word_count(output)]),
                control: launch.control.buffer_arg(),
                shards: (word_count(output) / SummaryLayout::WORDS) as u32,
                stage: launch.stage,
            },
        );
        if let ResearchStage::Summary = launch.stage {
            let shards = self.summary_shards.meta.shape()[0] / SummaryLayout::WORDS;
            let input = cubecl::std::tensor::TensorHandle::new_contiguous(
                [shards, SummaryLayout::WORDS / 2],
                self.summary_shards.handle.clone(),
                <u64 as cubecl::prelude::Scalar>::elem_type_native(),
            );
            let totals = super::reduction::sum_ticks(device, &input, 0, launch.control)?;
            let output = cubecl::std::tensor::TensorHandle::new_contiguous(
                [1, SummaryLayout::WORDS / 2],
                self.summary.handle.clone(),
                <u64 as cubecl::prelude::Scalar>::elem_type_native(),
            );
            cubecl::std::tensor::copy_into(
                &device.client,
                totals.binding(),
                output.binding(),
                <u64 as cubecl::prelude::Scalar>::elem_type_native(),
            );
        }
        Ok(())
    }

    pub(super) fn with_actors(
        &self,
        actors: &crate::domain::ActorRows,
        state_stride: u32,
    ) -> Result<Self> {
        let unchanged = self
            .capacity_limits
            .iter()
            .all(|limit| actors.at(limit.actor).capacity == limit.maximum);
        unchanged
            .then_some(())
            .context("research checkpoint profile, table, configuration or shape mismatch")?;
        Ok(Self {
            state_stride,
            header: Header {
                actors: u32::try_from(actors.len())?,
                ..self.header
            },
            ..self.clone()
        })
    }

    fn before_stages(phase: Phase) -> &'static [ResearchStage] {
        match phase {
            Phase::PhysicalClose => &[ResearchStage::Maintenance, ResearchStage::Attempt],
            _ => &[],
        }
    }

    fn phase_stages(phase: Phase) -> &'static [ResearchStage] {
        match phase {
            Phase::Opening => &[ResearchStage::Opening],
            Phase::Observation => &[ResearchStage::Strike],
            Phase::Proposal => &[
                ResearchStage::ProductionReadiness,
                ResearchStage::MachineCapacity,
                ResearchStage::StockCapacity,
            ],
            Phase::PhysicalClose => &[ResearchStage::MachineClose, ResearchStage::StockClose],
            Phase::Audit => &[ResearchStage::Audit],
            _ => &[],
        }
    }

    pub(super) fn enqueue_before_phase(
        &self,
        device: &Device,
        main: &CubeTensor,
        control: &CubeTensor,
        phase: Phase,
        day: u64,
    ) -> Result<()> {
        self.enqueue(
            device,
            main,
            control,
            Self::before_stages(phase),
            u32::try_from(day)?,
        )
    }

    pub(super) fn enqueue_phase(
        &self,
        device: &Device,
        main: &CubeTensor,
        control: &CubeTensor,
        phase: Phase,
        day: u64,
    ) -> Result<()> {
        self.enqueue(
            device,
            main,
            control,
            Self::phase_stages(phase),
            u32::try_from(day)?,
        )
    }

    fn summarize_state(&self, device: &Device, state: &CubeTensor) -> Result<ResearchSummary> {
        self.control.clear(device);
        self.summary_buffer(device, state, self.control.tensor())?;
        let [control, words] = device.read_prefixes([
            (self.control.tensor(), CONTROL_WORDS),
            (&self.summary, SummaryLayout::WORDS),
        ])?;
        ControlWords::from(control).faults()?;
        Ok(Self::decode_summary(&words))
    }

    fn summary_buffer(
        &self,
        device: &Device,
        state: &CubeTensor,
        control: &CubeTensor,
    ) -> Result<&CubeTensor> {
        self.dispatch(
            device,
            ResearchLaunch {
                main: &self.dummy,
                control,
                state,
                stage: ResearchStage::Summary,
                day: 0,
            },
        )?;
        Ok(&self.summary)
    }

    pub(super) fn observation_buffer(
        &self,
        device: &Device,
        control: &CubeTensor,
    ) -> Result<&CubeTensor> {
        self.summary_buffer(device, &self.state, control)
    }

    pub(super) fn decode_summary(words: &[u32]) -> ResearchSummary {
        let summary: SummaryLayout = bytemuck::pod_read_unaligned(bytemuck::cast_slice(words));
        (&summary).into()
    }

    pub fn summary(&self, device: &Device) -> Result<ResearchSummary> {
        self.summarize_state(device, &self.state)
    }

    fn snapshot_from(&self, words: Vec<u32>, summary: ResearchSummary) -> ResearchSnapshot {
        ResearchSnapshot {
            profile: RESEARCH_PROFILE.into(),
            table_hash: RESEARCH_TABLE_HASH.into(),
            configuration_hash: self.configuration_hash.clone(),
            words,
            summary,
        }
    }

    pub fn snapshot(&self, device: &Device) -> Result<ResearchSnapshot> {
        let words = device.read(&self.state)?;
        Ok(self.snapshot_from(words, self.summary(device)?))
    }

    pub fn audited_snapshot(&self, device: &Device) -> Result<ResearchSnapshot> {
        let summary = self.summarize_state(device, &self.audited)?;
        Ok(self.snapshot_from(device.read(&self.audited)?, summary))
    }

    pub fn save_audited(&self, device: &Device) -> Result<()> {
        super::gpu::tensor::copy(device, &self.state, &self.audited);
        Ok(())
    }

    pub fn restore_audited(&self, device: &Device) -> Result<()> {
        super::gpu::tensor::copy(device, &self.audited, &self.state);
        self.control.clear(device);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::Experiment;

    #[test]
    fn research_growth_preserves_capacity_constraints_without_gpu_readback() -> Result<()> {
        let scenario = Scenario::baseline(48, 42, Experiment::Baseline)?;
        let initial = scenario.initial()?;
        let firms = initial.actors.firm_indices().take(2).collect::<Vec<_>>();
        let config = ResearchConfig {
            equipment: vec![Equipment {
                firm: initial.actors.at(firms[0]).identity,
                remaining_service: 20,
                condition: 500,
                nameplate: 10,
                downtime: 0,
                wear_per_packet: 100,
                maintenance_good: Good::Bread,
                maintenance_ticks: 1,
                restoration_per_tick: 100,
            }],
            natural_stocks: vec![NaturalStock {
                firm: initial.actors.at(firms[1]).identity,
                stock: 8,
                capacity: 10,
                renewal_rate: 1000,
                extraction_per_packet: 2,
            }],
            ..ResearchConfig::default()
        };
        let device = crate::simulation::tests::device(64)?.metered();
        let runtime = ResearchRuntime::new(&device, &config, &scenario, &initial)?;
        let expected = runtime.snapshot(&device)?;
        let readback = device.readbacks.bytes();
        let mut actors = initial.actors.clone();
        let mut addition = actors.at(firms[0]);
        addition.identity = actors.identities().iter().max().copied().unwrap_or(0) + 1;
        actors.extend([addition]);
        let grown = runtime.with_actors(&actors, actors.len() as u32)?;
        assert_eq!(grown.header.actors as usize, actors.len());
        assert_eq!(device.readbacks.bytes(), readback);
        assert_eq!(grown.snapshot(&device)?, expected);
        assert_eq!(grown.audited_snapshot(&device)?, expected);
        for firm in firms {
            let mut changed = actors.clone();
            let mut actor = changed.at(firm);
            actor.capacity += 1;
            changed.set(firm, actor);
            assert!(grown.with_actors(&changed, changed.len() as u32).is_err());
        }
        Ok(())
    }
}
