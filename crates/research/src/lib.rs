use bad_econ_compute::gpu::device::WordRange;
use bad_econ_compute::gpu::random::Stream;
use bad_econ_compute::system::{AsBufferArg, WORK};
use bad_econ_core::schedule::{HostStage, Schedule};
use bad_econ_core::system::System;
use bad_econ_world::buffers::DeviceEconomy;
use bad_econ_world::host::EconomyHost;
use bad_econ_world::recovery::CopyDirection;
use bad_econ_world::subsystem::{Hosts, Placed, Slot, Subsystem, Turn, hosted_stage};
use bad_econ_world::world::World;
mod access;
mod capacity;
mod kernels;
mod layout;
mod monitor;
mod nonlinear;
mod projects;
mod snapshot;

use self::{
    access::{ResearchStore, ResearchStoreLaunch, ResearchWords},
    kernels::*,
    layout::*,
};
use anyhow::{Context, Result, anyhow};
pub use bad_econ_compute::{
    Device,
    gpu::control::{ControlBuffer, ControlWords},
    storage::{flags::CONTROL_WORDS, layout::TICK_WORDS},
    system::{Tiling, word_count},
};
use bad_econ_domain::arithmetic::hex;
use bad_econ_domain::{Identity, MillModel, Phase, Row, Scenario, State, research::*};
use burn_wgpu::CubeTensor;
use bytemuck::Zeroable;
pub use kernels::{AttemptOutcome, StrikeParticipation};
use sha2::{Digest, Sha256};
pub use snapshot::{
    EquipmentObservation, LabObservation, ProjectObservation, SnapshotReader, StockObservation,
    StrikeObservation,
};
use std::sync::Arc;

struct EncodedResearch {
    header: Header,
    configuration: Vec<u32>,
    state: Vec<u32>,
    work_items: usize,
    configuration_hash: String,
}

fn append(words: &mut Vec<u32>, values: &[u32]) -> Result<u32> {
    let offset = u32::try_from(words.len()).context("research buffer capacity exceeded")?;
    words.extend_from_slice(values);
    Ok(offset)
}

fn actor_index(scenario: &Scenario, identity: Identity) -> Result<usize> {
    scenario
        .row_of(identity)
        .map(|Row(row)| row)
        .context("unknown research actor")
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
    mills: MillModel,
    header: Header,
    configuration: CubeTensor,
    state: CubeTensor,
    audited: CubeTensor,
    table: CubeTensor,
    summary: CubeTensor,
    summary_shards: CubeTensor,
    control: ControlBuffer,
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
                let actor = actor_index(scenario, identity)?;
                Ok(CapacityLimit {
                    actor,
                    maximum: initial.actors.at(actor).capacity,
                })
            })
            .collect::<Result<Arc<[_]>>>()?;
        let runtime = Self {
            mills: scenario.config().mill_model(),
            header: encoded.header,
            configuration: device.tensor(&encoded.configuration[Header::WORDS..]),
            state: device.tensor(&encoded.state),
            audited: device.empty(encoded.state.len()),
            table: device.tensor(&nonlinear::HAZARD_TABLE),
            summary: device.empty(SummaryLayout::WORDS),
            summary_shards: device
                .empty(SummaryLayout::WORDS * encoded.work_items.div_ceil(128).clamp(1, 256)),
            control: ControlBuffer::new(device),
            work_items: encoded.work_items,
            state_words: encoded.state.len(),
            configuration_hash: encoded.configuration_hash,
            capacity_limits,
        };
        runtime.save_audited(device)?;
        Ok(runtime)
    }

    pub fn restore(
        economy: DeviceEconomy<'_>,
        config: &ResearchConfig,
        scenario: &Scenario,
        initial: &State,
        snapshot: &ResearchSnapshot,
    ) -> Result<Self> {
        let device = economy.device;
        let runtime = Self::new(device, config, scenario, initial)?;
        let admitted = snapshot.profile == RESEARCH_PROFILE
            && snapshot.table_hash == RESEARCH_TABLE_HASH
            && snapshot.words.len() == runtime.state_words
            && snapshot.configuration_hash == runtime.configuration_hash;
        admitted
            .then_some(())
            .context("research checkpoint profile, table, configuration or shape mismatch")?;
        device.write(&runtime.state, &snapshot.words);
        runtime.control.clear(device);
        runtime.visit(&economy.hosted(runtime.control.tensor(), 0), audit_research);
        runtime.control.check(device)?;
        (runtime.summary(economy)? == snapshot.summary)
            .then_some(())
            .context("research checkpoint summary mismatch")?;
        runtime.save_audited(device)?;
        Ok(runtime)
    }

    fn store(&self, state: &CubeTensor) -> ResearchStoreLaunch {
        ResearchStoreLaunch {
            parameters: self.header.launch(self.mills),
            records: ResearchWords::launch(&self.configuration),
            state: ResearchWords::launch(state),
        }
    }

    fn tiling(&self, device: &Device) -> Tiling {
        Tiling::over(WORK, self.work_items, device.workgroup())
    }

    fn visit<S: System>(&self, host: &EconomyHost<'_>, system: S) {
        host.dispatch::<_, ResearchStore>(system, self.tiling(host.device()), |_| {
            self.store(&self.state)
        });
    }

    fn experiment<S: System>(
        &self,
        host: &EconomyHost<'_>,
        system: S,
        stream: Stream,
    ) -> Result<()> {
        let samples = bad_econ_compute::gpu::random::samples(
            host.device(),
            u64::from(self.header.seed),
            u64::from(host.core().moment.day),
            stream,
            [self.work_items],
        )?;
        host.dispatch::<_, TrialInput>(system, self.tiling(host.device()), |_| TrialInputLaunch {
            store: self.store(&self.state),
            table: self.table.buffer_arg(),
            samples: samples.buffer_arg(),
        });
        Ok(())
    }

    fn reduce_shards(&self, device: &Device, control: &CubeTensor) -> Result<()> {
        let shards = self.summary_shards.meta.shape()[0] / SummaryLayout::WORDS;
        let input = cubecl::std::tensor::TensorHandle::new_contiguous(
            [shards, SummaryLayout::WORDS / TICK_WORDS],
            self.summary_shards.handle.clone(),
            <u64 as cubecl::prelude::Scalar>::elem_type_native(),
        );
        let totals = bad_econ_compute::parallel::reduction::sum_ticks(device, &input, 0, control)?;
        let output = cubecl::std::tensor::TensorHandle::new_contiguous(
            [1, SummaryLayout::WORDS / TICK_WORDS],
            self.summary.handle.clone(),
            <u64 as cubecl::prelude::Scalar>::elem_type_native(),
        );
        cubecl::std::tensor::copy_into(
            &device.client,
            totals.binding(),
            output.binding(),
            <u64 as cubecl::prelude::Scalar>::elem_type_native(),
        );
        Ok(())
    }

    pub fn with_actors(&self, actors: &bad_econ_domain::ActorRows) -> Result<Self> {
        self.capacity_limits
            .iter()
            .find(|limit| actors.at(limit.actor).capacity != limit.maximum)
            .map_or(Ok(()), |limit| {
                Err(anyhow!(
                    "research capacity limit of actor row {} is {}, but its capacity changed to {}",
                    limit.actor,
                    limit.maximum,
                    actors.at(limit.actor).capacity
                ))
            })?;
        Ok(Self {
            header: Header {
                actors: u32::try_from(actors.len())?,
                ..self.header
            },
            ..self.clone()
        })
    }

    pub fn schedule<C: Hosts<Option<Self>>>(schedule: &mut Schedule<C>) {
        schedule
            .stage(
                "open_research",
                research_stage(|research, host| {
                    research.visit(host, open_research);
                    Ok(())
                }),
            )
            .within(Phase::Opening, Slot::Close);
        schedule
            .stage(
                "call_strikes",
                research_stage(|research, host| {
                    research.experiment(host, call_strikes, Stream::Strikes)
                }),
            )
            .within(Phase::Observation, Slot::Close);
        schedule
            .stage(
                "cap_plans",
                research_stage(|research, host| {
                    research.visit(host, require_mastered_methods);
                    research.visit(host, cap_machine_plans);
                    research.visit(host, cap_extraction_plans);
                    Ok(())
                }),
            )
            .within(Phase::Proposal, Slot::Close);
        schedule
            .stage(
                "run_laboratories",
                research_stage(|research, host| {
                    research.visit(host, maintain_machines);
                    research.experiment(host, attempt_discoveries, Stream::Research)
                }),
            )
            .within(Phase::PhysicalClose, Slot::Open);
        schedule
            .stage(
                "wear_equipment",
                research_stage(|research, host| {
                    research.visit(host, wear_machines);
                    research.visit(host, regrow_stocks);
                    Ok(())
                }),
            )
            .within(Phase::PhysicalClose, Slot::Close);
        schedule
            .stage(
                "audit_research",
                research_stage(|research, host| {
                    research.visit(host, audit_research);
                    Ok(())
                }),
            )
            .within(Phase::Audit, Slot::Main);
    }

    fn summarize_state(
        &self,
        economy: DeviceEconomy<'_>,
        state: &CubeTensor,
    ) -> Result<ResearchSummary> {
        let device = economy.device;
        let control = self.control.tensor();
        self.control.clear(device);
        self.summary_buffer(&economy.hosted(control, 0), state, control)?;
        let [control, words] = device.read_ranges([
            WordRange::prefix(control, CONTROL_WORDS),
            WordRange::prefix(&self.summary, SummaryLayout::WORDS),
        ])?;
        ControlWords::from(control).faults()?;
        Ok(Self::decode_summary(&words))
    }

    fn summary_buffer(
        &self,
        host: &EconomyHost<'_>,
        state: &CubeTensor,
        control: &CubeTensor,
    ) -> Result<&CubeTensor> {
        let device = host.device();
        let words = word_count(&self.summary_shards);
        host.dispatch::<_, SummaryInput>(
            summarize_research,
            Tiling::over(WORK, words / TICK_WORDS, device.workgroup()),
            |_| SummaryInputLaunch {
                store: self.store(state),
                output: self.summary_shards.buffer_arg(),
                shards: (words / SummaryLayout::WORDS) as u32,
            },
        );
        self.reduce_shards(device, control)?;
        Ok(&self.summary)
    }

    pub fn observation_buffer(
        &self,
        host: &EconomyHost<'_>,
        control: &CubeTensor,
    ) -> Result<&CubeTensor> {
        self.summary_buffer(host, &self.state, control)
    }

    pub fn decode_summary(words: &[u32]) -> ResearchSummary {
        let summary: SummaryLayout = bytemuck::pod_read_unaligned(bytemuck::cast_slice(words));
        summary.research_summary()
    }

    pub fn summary(&self, economy: DeviceEconomy<'_>) -> Result<ResearchSummary> {
        self.summarize_state(economy, &self.state)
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

    pub fn snapshot(&self, economy: DeviceEconomy<'_>) -> Result<ResearchSnapshot> {
        let words = economy.device.read(&self.state)?;
        Ok(self.snapshot_from(words, self.summary(economy)?))
    }

    pub fn audited_snapshot(&self, economy: DeviceEconomy<'_>) -> Result<ResearchSnapshot> {
        let summary = self.summarize_state(economy, &self.audited)?;
        Ok(self.snapshot_from(economy.device.read(&self.audited)?, summary))
    }

    pub fn save_audited(&self, device: &Device) -> Result<()> {
        bad_econ_compute::gpu::tensor::copy(device, &self.state, &self.audited);
        Ok(())
    }

    pub fn restore_audited(&self, device: &Device) -> Result<()> {
        bad_econ_compute::gpu::tensor::copy(device, &self.audited, &self.state);
        self.control.clear(device);
        Ok(())
    }
}

fn research_stage<C: Hosts<Option<ResearchRuntime>>>(
    run: fn(&ResearchRuntime, &EconomyHost<'_>) -> Result<()>,
) -> HostStage<C> {
    hosted_stage(move |turn: Turn<'_, Option<ResearchRuntime>>| {
        turn.runtime
            .iter()
            .try_for_each(|research| run(research, &turn.world.hosted()?))
    })
}

impl Subsystem for ResearchRuntime {
    fn preserve(&self, world: &World, direction: CopyDirection) -> Result<()> {
        match direction {
            CopyDirection::Save => self.save_audited(&world.device),
            CopyDirection::Restore => self.restore_audited(&world.device),
        }
    }

    fn record(&self, world: &World, direction: CopyDirection, state: &mut State) -> Result<()> {
        state.research = Some(match direction {
            CopyDirection::Save => self.snapshot(world.gpu()),
            CopyDirection::Restore => self.audited_snapshot(world.gpu()),
        }?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_compute::storage::layout::encode;
    use bad_econ_domain::{Experiment, Good};
    use bad_econ_world::{configuration::Configuration, layout::ActorMetadataRows};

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
        let device = bad_econ_compute::testing::device(64)?.metered();
        let economy = DeviceEconomy {
            device: &device,
            state: &device.tensor(bytemuck::cast_slice(&encode(&initial.values))),
            actors: &device
                .tensor(&ActorMetadataRows::from_actors(&scenario, &initial.actors).words()),
            config: &Configuration::new(
                &device,
                &scenario,
                &initial,
                &bad_econ_routing::Transports,
            ),
        };
        let runtime = ResearchRuntime::new(&device, &config, &scenario, &initial)?;
        let expected = runtime.snapshot(economy)?;
        let readback = device.readbacks.bytes();
        let mut actors = initial.actors.clone();
        let mut addition = actors.at(firms[0]);
        addition.identity = Identity(
            actors
                .identities()
                .iter()
                .max()
                .map_or(0, |identity| identity.0)
                + 1,
        );
        actors.extend([addition]);
        let grown = runtime.with_actors(&actors)?;
        assert_eq!(grown.header.actors as usize, actors.len());
        assert_eq!(device.readbacks.bytes(), readback);
        assert_eq!(grown.snapshot(economy)?, expected);
        assert_eq!(grown.audited_snapshot(economy)?, expected);
        for firm in firms {
            let mut changed = actors.clone();
            let mut actor = changed.at(firm);
            actor.capacity += 1;
            changed.set(firm, actor);
            let error = grown
                .with_actors(&changed)
                .err()
                .context("a research capacity change is refused")?
                .to_string();
            assert!(
                error.contains("research capacity limit") && !error.contains("checkpoint"),
                "{error}"
            );
        }
        Ok(())
    }
}
