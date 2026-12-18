mod audit;
mod encoding;
mod equipment;
mod labs;
mod layout;
mod nonlinear;
mod snapshot;
mod strikes;
mod tables;

pub use snapshot::{
    EquipmentObservation, LabObservation, ProjectObservation, SnapshotReader, StockObservation,
    StrikeObservation,
};
pub use tables::{AttemptOutcome, StrikeParticipation};

use anyhow::{Context, Result, anyhow};
use audit::*;
use bad_econ_compute::{
    Device,
    gpu::{
        control::ControlBuffer,
        random::{self, Stream},
        tensor,
    },
};
use bad_econ_core::{
    schedule::Schedule,
    table::{ColumnMarker, Extents, Storage},
    world::{TableShape, TableStore},
};
use bad_econ_domain::{ActorRows, Good, MillModel, Phase, Scenario, State, research::*};
use bad_econ_world::{
    buffers::DeviceEconomy,
    host::EconomyHost,
    recovery::CopyDirection,
    subsystem::{Hosts, Placed, Slot, Subsystem},
    world::World,
};
use burn_wgpu::CubeTensor;
use encoding::{Definitions, EncodedResearch, actor_index};
use equipment::*;
use labs::*;
use layout::*;
use std::sync::Arc;
use strikes::call_strikes;
use tables::*;

const STATE: &str = "research";

#[derive(Clone)]
pub struct ResearchRuntime {
    mills: MillModel,
    seed: u64,
    layout: ResearchTables,
    live: StateTables,
    audited: StateTables,
    hazards: CubeTensor,
    control: ControlBuffer,
    draws: usize,
    state_words: usize,
    configuration_hash: String,
    capacity_limits: Arc<[CapacityLimit]>,
}

struct CapacityLimit {
    actor: usize,
    maximum: u32,
}

fn definitions(device: &Device, definitions: &Definitions) -> [TableStore; 7] {
    [
        TableStore::filled::<LabRule, LabRuleMirror, _>(
            device,
            &definitions.labs,
            |rules, row, lab| {
                rules.set_owner(row, lab.owner);
                rules.set_researcher(row, lab.researcher);
                rules.set_adoption(row, lab.adoption);
                rules.set_consent(row, lab.consent);
                rules.set_production_requirements(row, lab.production_requirements);
                rules.set_discovered(row, lab.discovered);
                rules.set_mastered(row, lab.mastered);
                rules.set_permitted(row, lab.permitted);
                rules.set_adopted(row, lab.adopted);
            },
        ),
        TableStore::filled::<Method, MethodMirror, _>(
            device,
            definitions.method_labs().iter().zip(&definitions.methods),
            |methods, row, (&lab, method)| {
                methods.set_lab(row, lab);
                methods.set_identity(row, method.identity);
                methods.set_requirements(row, method.requirements);
                methods.set_labor_minutes(row, method.labor_minutes);
                methods.set_first_input_ticks(row, method.first_input_ticks);
                methods.set_second_input_ticks(row, method.second_input_ticks);
                methods.set_output_ticks(row, method.output_ticks);
                methods.set_first_input(row, method.first_input);
                methods.set_second_input(row, method.second_input);
            },
        ),
        TableStore::filled::<ProjectRule, ProjectRuleMirror, _>(
            device,
            definitions.project_labs().iter().zip(&definitions.projects),
            |rules, row, (&lab, project)| {
                rules.set_lab(row, lab);
                rules.set_prerequisites(row, project.prerequisites);
                rules.set_outcomes(row, project.outcomes);
                project
                    .inputs
                    .iter()
                    .enumerate()
                    .for_each(|(good, &input)| rules.set_inputs(row, good, input));
                rules.set_labor_minutes(row, project.labor_minutes);
                rules.set_minimum_effort(row, project.minimum_effort);
                rules.set_pioneer_effort(row, project.pioneer_effort);
                rules.set_capacity(row, project.capacity);
                rules.set_relatedness(row, project.relatedness);
                rules.set_shape(row, project.shape);
                rules.set_signal(row, project.signal);
            },
        ),
        TableStore::filled::<MachineRule, MachineRuleMirror, _>(
            device,
            &definitions.machines,
            |rules, row, machine| {
                rules.set_firm(row, machine.firm);
                rules.set_initial_service(row, machine.initial_service.into());
                rules.set_maximum_packets(row, machine.maximum_packets);
                rules.set_nameplate(row, machine.nameplate);
                rules.set_downtime(row, machine.downtime);
                rules.set_wear(row, machine.wear);
                rules.set_maintenance_good(row, machine.maintenance_good);
                rules.set_maintenance_ticks(row, machine.maintenance_ticks);
                rules.set_restoration(row, machine.restoration);
            },
        ),
        TableStore::filled::<MachineReport, MachineReportMirror, _>(
            device,
            &definitions.machines,
            |_, _, _| (),
        ),
        TableStore::filled::<StockRule, StockRuleMirror, _>(
            device,
            &definitions.stocks,
            |rules, row, stock| {
                rules.set_firm(row, stock.firm);
                rules.set_maximum_packets(row, stock.maximum_packets);
                rules.set_capacity(row, stock.capacity);
                rules.set_renewal(row, stock.renewal);
                rules.set_extraction(row, stock.extraction);
            },
        ),
        TableStore::filled::<StrikeRule, StrikeRuleMirror, _>(
            device,
            &definitions.strikes,
            |rules, row, strike| {
                rules.set_household(row, strike.household);
                rules.set_grievance(row, strike.grievance);
                rules.set_solidarity(row, strike.solidarity);
                rules.set_trust(row, strike.trust);
                rules.set_efficacy(row, strike.efficacy);
                rules.set_peers(row, strike.peers);
                rules.set_cost(row, strike.cost);
                rules.set_risk(row, strike.risk);
            },
        ),
    ]
}

fn tables_over(
    state: &CubeTensor,
    layout: &ResearchTables,
    definitions: &[TableStore],
) -> Arc<[TableStore]> {
    let extents = Extents::default();
    let held = |shape: TableShape, first: u32, rows: u32| {
        TableStore::within(
            &shape,
            state.clone(),
            Storage { owner: STATE },
            first as usize,
            rows as usize,
        )
    };
    [
        held(
            TableShape::of::<Lab>(&extents),
            layout.lab_state,
            layout.lab_count,
        ),
        held(
            TableShape::of::<Project>(&extents),
            layout.project_state,
            layout.project_count,
        ),
        held(
            TableShape::of::<Machine>(&extents),
            layout.machine_state,
            layout.machine_count,
        ),
        held(
            TableShape::of::<Stock>(&extents),
            layout.stock_state,
            layout.stock_count,
        ),
        held(
            TableShape::of::<Strike>(&extents),
            layout.strike_state,
            layout.strike_count,
        ),
    ]
    .into_iter()
    .chain(definitions.iter().cloned())
    .collect()
}

#[derive(Clone)]
struct StateTables {
    words: CubeTensor,
    tables: Arc<[TableStore]>,
}

impl StateTables {
    fn new(words: CubeTensor, layout: &ResearchTables, definitions: &[TableStore]) -> Self {
        Self {
            tables: tables_over(&words, layout, definitions),
            words,
        }
    }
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
        let stored = encoded.tables.consumption().stored(&encoded.state);
        let definitions = definitions(device, &encoded.definitions);
        let ledger = |words| StateTables::new(words, &encoded.tables, &definitions);
        let runtime = Self {
            mills: scenario.config().mill_model(),
            seed: scenario.config().seed,
            layout: encoded.tables,
            live: ledger(device.tensor(&stored)),
            audited: ledger(device.empty(stored.len())),
            hazards: device.tensor(&nonlinear::HAZARD_TABLE),
            control: ControlBuffer::new(device),
            draws: encoded.draws,
            state_words: stored.len(),
            configuration_hash: encoded.configuration_hash,
            capacity_limits,
        };
        runtime.save_audited(device);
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
        device.write(
            &runtime.live.words,
            &runtime.layout.consumption().stored(&snapshot.words),
        );
        runtime.control.clear(device);
        let host = economy
            .hosted(runtime.control.tensor(), 0)
            .adopting(runtime.live.tables.to_vec());
        host.run(audit_labs);
        host.run(audit_projects);
        host.run(audit_machines);
        host.run(audit_stocks);
        host.run(audit_strikes);
        host.core().check()?;
        (runtime.summary(economy, &runtime.live)? == snapshot.summary)
            .then_some(())
            .context("research checkpoint summary mismatch")?;
        runtime.save_audited(device);
        Ok(runtime)
    }

    fn samples(&self, device: &Device, day: u32, stream: Stream) -> Result<CubeTensor> {
        random::samples(device, self.seed, u64::from(day), stream, [self.draws])
    }

    pub fn with_actors(&self, actors: &ActorRows) -> Result<Self> {
        self.capacity_limits
            .iter()
            .find(|limit| actors.at(limit.actor).capacity != limit.maximum)
            .map_or(Ok(self.clone()), |limit| {
                Err(anyhow!(
                    "research capacity limit of actor row {} is {}, but its capacity changed to {}",
                    limit.actor,
                    limit.maximum,
                    actors.at(limit.actor).capacity
                ))
            })
    }

    fn summarize(&self, host: EconomyHost<'_>, ledger: &StateTables) -> Result<ResearchSummary> {
        let host = host.adopting(ledger.tables.to_vec());
        host.run(report_maintenance);
        let sums = host.core().sum_columns(&[
            lab::consumed::ID,
            machine_report::consumed::ID,
            project::attempts::ID,
            project::discoveries::ID,
            machine::remaining::ID,
            stock::stock::ID,
            strike::participation::ID,
        ])?;
        host.core().check()?;
        let consumed = sums
            .keys::<lab::consumed>()
            .iter()
            .zip(sums.keys::<machine_report::consumed>())
            .map(|(&researched, &maintained)| {
                researched
                    .checked_add(maintained)
                    .context("research consumption overflow")
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ResearchSummary {
            consumed: <[u64; Good::COUNT]>::try_from(consumed)
                .map_err(|_| anyhow!("research consumption does not cover every good"))?
                .into(),
            attempts: sums.total::<project::attempts>()?,
            discoveries: sums.total::<project::discoveries>()?,
            remaining_service: sums.total::<machine::remaining>()?,
            natural_stock: sums.total::<stock::stock>()?,
            striking: sums.total::<strike::participation>()?,
        })
    }

    pub fn observe(&self, host: EconomyHost<'_>) -> Result<ResearchSummary> {
        self.summarize(host, &self.live)
    }

    fn summary(&self, economy: DeviceEconomy<'_>, ledger: &StateTables) -> Result<ResearchSummary> {
        self.control.clear(economy.device);
        self.summarize(economy.hosted(self.control.tensor(), 0), ledger)
    }

    fn snapshot_of(
        &self,
        economy: DeviceEconomy<'_>,
        ledger: &StateTables,
    ) -> Result<ResearchSnapshot> {
        Ok(ResearchSnapshot {
            profile: RESEARCH_PROFILE.into(),
            table_hash: RESEARCH_TABLE_HASH.into(),
            configuration_hash: self.configuration_hash.clone(),
            words: self
                .layout
                .consumption()
                .saved(&economy.device.read(&ledger.words)?),
            summary: self.summary(economy, ledger)?,
        })
    }

    pub fn snapshot(&self, economy: DeviceEconomy<'_>) -> Result<ResearchSnapshot> {
        self.snapshot_of(economy, &self.live)
    }

    pub fn audited_snapshot(&self, economy: DeviceEconomy<'_>) -> Result<ResearchSnapshot> {
        self.snapshot_of(economy, &self.audited)
    }

    pub fn save_audited(&self, device: &Device) {
        tensor::copy(device, &self.live.words, &self.audited.words);
    }

    pub fn restore_audited(&self, device: &Device) {
        tensor::copy(device, &self.audited.words, &self.live.words);
        self.control.clear(device);
    }

    pub fn schedule<C: Hosts<Option<Self>>>(schedule: &mut Schedule<C>) {
        schedule
            .config::<MillRule>(|context: &mut C| {
                Ok(MillRuleLaunch {
                    mills: running(context)?.mills,
                })
            })
            .config::<WorkdayRule>(|context: &mut C| {
                Ok(WorkdayRuleLaunch {
                    limit: context.world().economy.config.legislation.workday(),
                })
            })
            .resource::<HazardTable>(|context: &mut C| {
                Ok(HazardTable::launch(&running(context)?.hazards))
            })
            .resource::<StrikeSamples>(|context: &mut C| {
                drawn(context, Stream::Strikes).map(|samples| StrikeSamples::launch(&samples))
            })
            .resource::<DiscoverySamples>(|context: &mut C| {
                drawn(context, Stream::Research).map(|samples| DiscoverySamples::launch(&samples))
            })
            .stage("apply_methods", apply_methods)
            .within(Phase::Opening, Slot::Close)
            .stage("open_machines", open_machines)
            .within(Phase::Opening, Slot::Close)
            .stage("open_stocks", open_stocks)
            .within(Phase::Opening, Slot::Close)
            .stage("open_projects", open_projects)
            .within(Phase::Opening, Slot::Close)
            .stage("call_strikes", call_strikes)
            .within(Phase::Observation, Slot::Close)
            .stage("require_mastered_methods", require_mastered_methods)
            .within(Phase::Proposal, Slot::Close)
            .stage("cap_machine_plans", cap_machine_plans)
            .within(Phase::Proposal, Slot::Close)
            .stage("cap_extraction_plans", cap_extraction_plans)
            .within(Phase::Proposal, Slot::Close)
            .stage("maintain_machines", maintain_machines)
            .within(Phase::PhysicalClose, Slot::Open)
            .stage("attempt_discoveries", attempt_discoveries)
            .within(Phase::PhysicalClose, Slot::Open)
            .stage("wear_machines", wear_machines)
            .within(Phase::PhysicalClose, Slot::Close)
            .stage("regrow_stocks", regrow_stocks)
            .within(Phase::PhysicalClose, Slot::Close)
            .stage("audit_labs", audit_labs)
            .within(Phase::Audit, Slot::Main)
            .stage("audit_projects", audit_projects)
            .within(Phase::Audit, Slot::Main)
            .stage("audit_machines", audit_machines)
            .within(Phase::Audit, Slot::Main)
            .stage("audit_stocks", audit_stocks)
            .within(Phase::Audit, Slot::Main)
            .stage("audit_strikes", audit_strikes)
            .within(Phase::Audit, Slot::Main);
    }
}

fn running<C: Hosts<Option<ResearchRuntime>>>(context: &mut C) -> Result<&mut ResearchRuntime> {
    context
        .turn()
        .runtime
        .as_mut()
        .context("the scenario runs no research")
}

fn drawn<C: Hosts<Option<ResearchRuntime>>>(context: &mut C, stream: Stream) -> Result<CubeTensor> {
    let device = context.world().device.clone();
    let day = context.world().clock.kernel_day()?;
    running(context)?.samples(&device, day, stream)
}

impl Subsystem for ResearchRuntime {
    fn tables(&self, _world: &World) -> Vec<TableStore> {
        self.live.tables.to_vec()
    }

    fn preserve(&self, world: &World, direction: CopyDirection) -> Result<()> {
        match direction {
            CopyDirection::Save => self.save_audited(&world.device),
            CopyDirection::Restore => self.restore_audited(&world.device),
        }
        Ok(())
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
    use bad_econ_domain::{Experiment, Identity};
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

    #[test]
    fn restored_labs_keep_what_each_one_consumed_of_every_good_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(48, 42, Experiment::Baseline)?;
        let initial = scenario.initial()?;
        let households = initial
            .actors
            .iter()
            .filter(|actor| actor.kind.is_household())
            .map(|actor| actor.identity)
            .collect::<Vec<_>>();
        let labs = initial
            .actors
            .firm_indices()
            .zip(households)
            .take(3)
            .map(|(firm, researcher)| ResearchLab {
                methods: Vec::new(),
                owner: initial.actors.at(firm).identity,
                researcher,
                discovered: 0,
                mastered: 0,
                permitted: 0,
                adopted: 0,
                consent: Consent::Granted,
                production_requirements: 0,
                adoption: AdoptionPolicy::Manual,
                projects: Vec::new(),
            })
            .collect::<Vec<_>>();
        let config = ResearchConfig {
            labs,
            ..ResearchConfig::default()
        };
        let device = bad_econ_compute::testing::device(64)?;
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
        let mut saved =
            ResearchRuntime::new(&device, &config, &scenario, &initial)?.snapshot(economy)?;
        let consumed = |lab: usize, good: usize| (100 * lab + good + 1) as u32;
        let first = LabState::CONSUMED * config.labs.len();
        (0..config.labs.len()).for_each(|lab| {
            (0..Good::COUNT).for_each(|good| {
                saved.words[first + (lab * Good::COUNT + good) * 2] = consumed(lab, good);
            });
        });
        saved.summary.consumed = std::array::from_fn(|good| {
            (0..config.labs.len())
                .map(|lab| u64::from(consumed(lab, good)))
                .sum()
        })
        .into();
        let restored = ResearchRuntime::restore(economy, &config, &scenario, &initial, &saved)?;
        assert_eq!(restored.snapshot(economy)?, saved);
        assert_eq!(restored.audited_snapshot(economy)?, saved);
        let reader = SnapshotReader::new(&config, &saved);
        assert_eq!(reader.lab(2)?.consumed[5], u64::from(consumed(2, 5)));
        Ok(())
    }
}
