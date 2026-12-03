use crate::domain::Good;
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
    kernels::{ResearchInputLaunch, ResearchStage, ResearchSystem},
    layout::*,
};
use super::{
    Device,
    storage::flags::{CONTROL_WORDS, FaultFlags},
    system::System,
};
use crate::arithmetic::hex;
use crate::domain::{Phase, Scenario, State, research::*};
use anyhow::{Context, Result, anyhow};
use burn_wgpu::CubeTensor;
use bytemuck::Zeroable;
pub use kernels::{AttemptOutcome, Participation};
use sha2::{Digest, Sha256};
use std::cell::Cell;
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
    pub participation: Participation,
}

impl From<&SummaryLayout> for ResearchSummary {
    fn from(summary: &SummaryLayout) -> Self {
        Self {
            consumed: summary.consumed.map(u64::from),
            attempts: summary.attempts.into(),
            discoveries: summary.discoveries.into(),
            remaining_service: summary.remaining_service.into(),
            natural_stock: summary.natural_stock.into(),
            striking: summary.striking.into(),
        }
    }
}

struct SnapshotOffsets {
    projects: usize,
    machines: usize,
    stocks: usize,
    strikes: usize,
}
impl SnapshotOffsets {
    fn new(config: &ResearchConfig) -> Self {
        let projects = config.labs.len() * LabState::WORDS;
        let project_count = config
            .labs
            .iter()
            .map(|lab| lab.projects.len())
            .sum::<usize>();
        let machines = projects + project_count * ProjectState::WORDS;
        let stocks = machines + config.equipment.len() * MachineState::WORDS;
        let strikes = stocks + config.natural_stocks.len() * StockState::WORDS;
        Self {
            projects,
            machines,
            stocks,
            strikes,
        }
    }
}

impl ResearchSnapshot {
    pub fn lab(&self, config: &ResearchConfig, index: usize) -> Result<LabObservation> {
        let _ = config.labs.get(index).context("unknown lab observation")?;
        let state: LabState = LabState::from_rows(&self.words, 0, config.labs.len(), index)?;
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
        let _ = config
            .labs
            .get(lab)
            .and_then(|lab| lab.projects.get(project))
            .context("unknown project observation")?;
        let index = config.labs[..lab]
            .iter()
            .map(|lab| lab.projects.len())
            .sum::<usize>()
            + project;
        let offset = SnapshotOffsets::new(config).projects;
        let state: ProjectState = ProjectState::from_rows(
            &self.words,
            offset,
            config.labs.iter().map(|lab| lab.projects.len()).sum(),
            index,
        )?;
        let outcome = match state.outcome {
            0 => AttemptOutcome::Idle,
            1 => AttemptOutcome::Ineligible,
            2 => AttemptOutcome::MissingResources,
            3 => AttemptOutcome::NoTime,
            4 => AttemptOutcome::Failed,
            5 => AttemptOutcome::Discovered,
            _ => Err(anyhow!("unknown research attempt outcome"))?,
        };
        Ok(ProjectObservation {
            attempts: state.attempts.into(),
            discoveries: state.discoveries.into(),
            exposure: state.exposure,
            outcome,
            probability: state.probability,
        })
    }

    pub fn stock(&self, config: &ResearchConfig, index: usize) -> Result<StockObservation> {
        let _ = config
            .natural_stocks
            .get(index)
            .context("unknown stock observation")?;
        let offset = SnapshotOffsets::new(config).stocks;
        let state: StockState =
            StockState::from_rows(&self.words, offset, config.natural_stocks.len(), index)?;
        Ok(StockObservation {
            stock: state.stock,
            extracted: state.extracted.into(),
        })
    }

    pub fn strike(&self, config: &ResearchConfig, index: usize) -> Result<StrikeObservation> {
        let _ = config
            .strikes
            .get(index)
            .context("unknown strike observation")?;
        let offset = SnapshotOffsets::new(config).strikes;
        let state: StrikeState =
            StrikeState::from_rows(&self.words, offset, config.strikes.len(), index)?;
        let participation = match state.participation {
            0 => Participation::Working,
            1 => Participation::Striking,
            _ => Err(anyhow!("unknown strike participation"))?,
        };
        Ok(StrikeObservation {
            score: state.score as i32 - 4500,
            probability: state.probability,
            participation,
        })
    }
    pub fn equipment(&self, config: &ResearchConfig, index: usize) -> Result<EquipmentObservation> {
        let _ = config
            .equipment
            .get(index)
            .context("unknown equipment observation")?;
        let offset = SnapshotOffsets::new(config).machines;
        let state: MachineState =
            MachineState::from_rows(&self.words, offset, config.equipment.len(), index)?;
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

fn append(words: &mut Vec<u32>, values: &[u32]) -> Result<u32> {
    let offset = u32::try_from(words.len()).context("research buffer capacity exceeded")?;
    words.extend_from_slice(values);
    Ok(offset)
}

impl EncodedResearch {
    fn new(config: &ResearchConfig, scenario: &Scenario, initial: &State) -> Result<Self> {
        let config = ResearchConfig::new(config.clone(), &initial.actors)?;
        let actor_index = |identity| {
            scenario
                .index_of(identity)
                .context("unknown research actor")
        };
        let mut labs = LabLayoutRows::default();
        let mut methods = MethodLayoutRows::default();
        let mut lab_states = LabStateRows::default();
        let mut projects = ProjectLayoutRows::default();
        let mut project_states = ProjectStateRows::default();
        for lab in &config.labs {
            let first_method = methods.len() as u32;
            let firm = actor_index(lab.owner)?;
            let good = initial
                .actors
                .kind(firm)
                .good()
                .context("research labs require a firm owner")?;
            for method in &lab.methods {
                let recipe = crate::domain::food::configured_upgrade(
                    scenario.config(),
                    *method,
                    good,
                    scenario.configured_technique(firm),
                );
                methods.push(MethodLayout {
                    identity: *method as u32,
                    requirements: method.technology() as u32,
                    labor_minutes: recipe.technique.labor_minutes,
                    input_ticks: recipe.technique.input_ticks,
                    output_ticks: recipe.technique.output_ticks,
                    first_input: recipe.inputs[0].map_or(0, |good| good as u32),
                    second_input: recipe.inputs[1].map_or(0, |good| good as u32),
                });
            }
            labs.push(LabLayout {
                first_method,
                method_count: methods.len() as u32 - first_method,
                owner: firm as u32,
                researcher: actor_index(lab.researcher)? as u32,
                first_project: projects.len() as u32,
                project_count: lab.projects.len() as u32,
                adoption: match lab.adoption {
                    AdoptionPolicy::Manual => 0,
                    AdoptionPolicy::MasterAndAdoptPermitted => 1,
                },
                consent: match lab.consent {
                    ResearchConsent::Granted => 1,
                    ResearchConsent::Withheld => 0,
                },
                production_requirements: lab.production_requirements,
                discovered: lab.discovered,
                mastered: lab.mastered,
                permitted: lab.permitted,
                adopted: lab.adopted,
            });
            lab_states.push(LabState {
                discovered: lab.discovered,
                mastered: lab.mastered,
                permitted: lab.permitted,
                adopted: lab.adopted,
                ..LabState::zeroed()
            });
            for project in &lab.projects {
                projects.push(ProjectLayout {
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
                });
                project_states.push(ProjectState {
                    exposure: project.exposure,
                    ..ProjectState::zeroed()
                });
            }
        }
        let machines = config
            .equipment
            .iter()
            .map(|machine| {
                let firm = actor_index(machine.firm)?;
                Ok(MachineLayout {
                    firm: firm as u32,
                    initial_service: machine.remaining_service.into(),
                    maximum_packets: initial.actors.at(firm).capacity,
                    nameplate: machine.nameplate,
                    downtime: machine.downtime,
                    wear: machine.wear_per_packet,
                    maintenance_good: machine.maintenance_good as u32,
                    maintenance_ticks: machine.maintenance_ticks,
                    restoration: machine.restoration_per_tick,
                })
            })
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
            .map(|stock| {
                let firm = actor_index(stock.firm)?;
                Ok(StockLayout {
                    firm: firm as u32,
                    maximum_packets: initial.actors.at(firm).capacity,
                    capacity: stock.capacity,
                    renewal: stock.renewal_rate,
                    extraction: stock.extraction_per_packet,
                })
            })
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
            .map(|strike| {
                Ok(StrikeLayout {
                    household: actor_index(strike.household)? as u32,
                    grievance: strike.grievance,
                    solidarity: strike.solidarity,
                    trust: strike.trust,
                    efficacy: strike.efficacy,
                    peers: strike.peers,
                    cost: strike.cost,
                    risk: strike.risk,
                })
            })
            .collect::<Result<StrikeLayoutRows>>()?;
        let strike_states =
            std::iter::repeat_n(StrikeState::zeroed(), strikes.len()).collect::<StrikeStateRows>();
        let mut configuration = vec![0; Header::WORDS];
        let mut state = Vec::new();
        let header = Header {
            actors: initial.actors.len() as u32,
            lab_count: labs.len() as u32,
            project_count: projects.len() as u32,
            machine_count: machines.len() as u32,
            stock_count: stocks.len() as u32,
            strike_count: strikes.len() as u32,
            labs: append(&mut configuration, &labs.words())?,
            methods: append(&mut configuration, &methods.words())?,
            method_count: methods.len() as u32,
            projects: append(&mut configuration, &projects.words())?,
            machines: append(&mut configuration, &machines.words())?,
            stocks: append(&mut configuration, &stocks.words())?,
            strikes: append(&mut configuration, &strikes.words())?,
            lab_state: append(&mut state, &lab_states.words())?,
            project_state: append(&mut state, &project_states.words())?,
            machine_state: append(&mut state, &machine_states.words())?,
            stock_state: append(&mut state, &stock_states.words())?,
            strike_state: append(&mut state, &strike_states.words())?,
            seed: scenario.config().seed.into(),
        };
        configuration[..Header::WORDS].copy_from_slice(bytemuck::cast_slice(&[header]));
        state.resize(state.len().max(1), 0);
        let work_items = [
            labs.len(),
            projects.len(),
            machines.len(),
            stocks.len(),
            strikes.len(),
            1,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let mut hash = Sha256::new();
        hash.update(b"bad-econ/research-configuration/ResearchCubekV4\0");
        hash.update(serde_json::to_vec(&config)?);
        for &word in configuration.iter().skip(1).chain(&state) {
            hash.update(word.to_le_bytes());
        }
        Ok(Self {
            header,
            configuration,
            state,
            work_items,
            configuration_hash: hex(&hash.finalize()),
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
    control: CubeTensor,
    dummy: CubeTensor,
    work_items: usize,
    state_words: usize,
    readback_bytes: Cell<u64>,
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
            historical_mills: u32::from(scenario.config().historical_mills()),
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
            control: device.tensor(&[0; CONTROL_WORDS]),
            dummy: device.tensor(&[0; 2]),
            work_items: encoded.work_items,
            state_words: encoded.state.len(),
            readback_bytes: Cell::new(0),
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
        match admitted {
            false => Err(anyhow!(
                "research checkpoint profile, table, configuration or shape mismatch"
            )),
            true => {
                device.write(&runtime.state, &snapshot.words);
                runtime.run(device, &runtime.dummy, &[ResearchStage::Audit], 0)?;
                match runtime.summary(device)? == snapshot.summary {
                    true => {
                        runtime.save_audited(device)?;
                        Ok(runtime)
                    }
                    false => Err(anyhow!("research checkpoint summary mismatch")),
                }
            }
        }
    }

    fn run(
        &self,
        device: &Device,
        main: &CubeTensor,
        stages: &[ResearchStage],
        day: u32,
    ) -> Result<()> {
        if !stages.is_empty() {
            device.clear(&self.control);
            self.enqueue(device, main, &self.control, stages, day)?;
            self.count_readback(CONTROL_WORDS);
            FaultFlags::read(&device.read(&self.control)?)?.into_result()?;
        }
        Ok(())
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
        ResearchSystem::launch_elements(
            device,
            count,
            ResearchInputLaunch {
                main: launch.main.buffer_arg(),
                state: launch.state.buffer_arg(),
                config: KernelResearchConfigLaunch {
                    parameters: self.header.launch(self.state_stride, self.historical_mills),
                    records: self.configuration.buffer_arg(),
                },
                table: self.table.buffer_arg(),
                samples: samples.buffer_arg(),
                output: match launch.stage {
                    ResearchStage::Summary => &self.summary_shards,
                    _ => &self.summary,
                }
                .buffer_arg(),
                control: launch.control.buffer_arg(),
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
        match unchanged {
            true => (),
            false => Err(anyhow!(
                "research checkpoint profile, table, configuration or shape mismatch"
            ))?,
        }
        Ok(Self {
            state_stride,
            header: Header {
                actors: u32::try_from(actors.len())?,
                ..self.header
            },
            ..self.clone()
        })
    }

    pub fn before_phase(
        &self,
        device: &Device,
        main: &CubeTensor,
        phase: Phase,
        day: u64,
    ) -> Result<()> {
        self.run(
            device,
            main,
            Self::before_stages(phase),
            u32::try_from(day)?,
        )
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

    pub fn phase(&self, device: &Device, main: &CubeTensor, phase: Phase, day: u64) -> Result<()> {
        self.run(device, main, Self::phase_stages(phase), u32::try_from(day)?)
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

    fn count_readback(&self, words: usize) {
        self.readback_bytes
            .set(self.readback_bytes.get() + (words * size_of::<u32>()) as u64);
    }

    fn summarize_state(&self, device: &Device, state: &CubeTensor) -> Result<ResearchSummary> {
        device.clear(&self.control);
        self.summary_buffer(device, state, &self.control)?;
        let [control, words] = device.read_prefixes([
            (&self.control, CONTROL_WORDS),
            (&self.summary, SummaryLayout::WORDS),
        ])?;
        self.count_readback(CONTROL_WORDS + SummaryLayout::WORDS);
        FaultFlags::read(&control)?.into_result()?;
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
        self.count_readback(self.state_words);
        let words = device.read(&self.state)?;
        Ok(self.snapshot_from(words, self.summary(device)?))
    }

    pub fn audited_snapshot(&self, device: &Device) -> Result<ResearchSnapshot> {
        let summary = self.summarize_state(device, &self.audited)?;
        self.count_readback(self.state_words);
        Ok(self.snapshot_from(device.read(&self.audited)?, summary))
    }

    pub fn readback_bytes(&self) -> u64 {
        self.readback_bytes.get()
    }

    pub fn save_audited(&self, device: &Device) -> Result<()> {
        super::gpu::tensor::copy(device, &self.state, &self.audited);
        Ok(())
    }

    pub fn restore_audited(&self, device: &Device) -> Result<()> {
        super::gpu::tensor::copy(device, &self.audited, &self.state);
        device.clear(&self.control);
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
        let device = crate::simulation::tests::device(64)?;
        let runtime = ResearchRuntime::new(&device, &config, &scenario, &initial)?;
        let expected = runtime.snapshot(&device)?;
        let readback = runtime.readback_bytes();
        let mut actors = initial.actors.clone();
        let mut addition = actors.at(firms[0]);
        addition.identity = actors.identities().iter().max().copied().unwrap_or(0) + 1;
        actors.extend([addition]);
        let grown = runtime.with_actors(&actors, actors.len() as u32)?;
        assert_eq!(grown.header.actors as usize, actors.len());
        assert_eq!(grown.readback_bytes(), readback);
        assert_eq!(runtime.readback_bytes(), readback);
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
