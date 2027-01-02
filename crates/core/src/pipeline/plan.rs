use super::{
    Emission, KeyWidth, PipelineStep, StreamCapacity, StreamIndex, SystemStep, Until, bindings,
};
use crate::{
    memory::{Lifetime, Placement, place},
    operator::{OperatorRun, Posted},
    stream::{Counts, StreamStore},
    system::SystemInstance,
    world::{StreamSet, World},
};
use anyhow::{Error, Result};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::{gpu::device::PendingWord, parallel::group::key_bits};
use std::collections::{BTreeSet, VecDeque};

const ROUNDS_IN_FLIGHT: u32 = 2;
const READBACK_SLOTS: u32 = ROUNDS_IN_FLIGHT + 1;

struct Command<'a> {
    step: &'a SystemStep,
    instance: SystemInstance,
}

enum Repetition<'a> {
    Recorded(Vec<Command<'a>>),
    Dynamic(&'a [PipelineStep]),
}

impl<'a> Repetition<'a> {
    fn of(
        body: &'a [PipelineStep],
        plan: &CompiledPipeline,
        world: &World,
        streams: &StreamSet,
    ) -> Self {
        let recordable = body.iter().all(|step| {
            matches!(step,
            PipelineStep::System(system) if system.input.is_some()
                && system.spec.configs.is_empty() && system.spec.spare.configs.is_empty())
        });
        match recordable {
            true => Self::Recorded(
                body.iter()
                    .filter_map(|step| match step {
                        PipelineStep::System(step) => Some(Command {
                            step,
                            instance: plan.bind(step, world, streams),
                        }),
                        _ => None,
                    })
                    .collect(),
            ),
            false => Self::Dynamic(body),
        }
    }

    fn run(&self, plan: &CompiledPipeline, world: &World, streams: &StreamSet) -> Result<()> {
        match self {
            Self::Recorded(commands) => {
                for command in commands {
                    plan.run_system(command.step, &command.instance, world, streams);
                }
                Ok(())
            }
            Self::Dynamic(body) => plan.run_steps(body, world, streams),
        }
    }
}

enum Halt {
    Finished,
    Failed(Error),
}

struct Rounds<'a> {
    world: &'a World,
    streams: &'a StreamSet,
    log: GpuBuffer,
    slot: usize,
    limit: u32,
}

impl Rounds<'_> {
    fn request(&self, round: u32) -> PendingWord {
        let device = &self.world.device;
        let round = round % READBACK_SLOTS;
        self.streams
            .counts
            .note(device, self.slot, &self.log, round as usize);
        device.request_word(&self.log, round as usize)
    }

    fn advance(
        &self,
        round: u32,
        mut pending: VecDeque<PendingWord>,
    ) -> Result<VecDeque<PendingWord>, Halt> {
        if round < self.limit.saturating_sub(READBACK_SLOTS) {
            pending.push_back(self.request(round));
        }
        let settled = match round >= ROUNDS_IN_FLIGHT {
            true => pending.pop_front(),
            false => None,
        };
        match settled.map(PendingWord::wait).transpose() {
            Ok(Some(0)) => Err(Halt::Finished),
            Ok(_) => Ok(pending),
            Err(error) => Err(Halt::Failed(error)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StreamDeclaration {
    pub record: &'static str,
    pub record_words: usize,
    pub capacity: StreamCapacity,
}

fn lifetimes(steps: &[PipelineStep], streams: &mut [Lifetime], clock: &mut usize) {
    steps.iter().for_each(|step| {
        let start = *clock;
        let mut touch = |index: StreamIndex, at: usize| {
            streams[index.0] = streams[index.0].touched(at);
        };
        match step {
            PipelineStep::System(system) => {
                system
                    .input
                    .iter()
                    .chain(&system.looks)
                    .for_each(|&input| touch(input, start));
                system.emission.iter().for_each(|emission| {
                    touch(emission.raw, start);
                    touch(emission.raw, start + 1);
                    touch(emission.dense, start + 1);
                });
            }
            PipelineStep::Sort { input, output, .. }
            | PipelineStep::Allocate { input, output, .. } => {
                touch(*input, start);
                touch(*output, start);
            }
            PipelineStep::Scatter { input, .. } => touch(*input, start),
            PipelineStep::Operate {
                inputs, emission, ..
            } => {
                inputs.iter().for_each(|&input| touch(input, start));
                touch(emission.raw, start);
                touch(emission.raw, start + 1);
                touch(emission.dense, start + 1);
            }
            PipelineStep::Repeat {
                input,
                output,
                body,
                ..
            } => {
                touch(*input, start);
                *clock += 1;
                lifetimes(body, streams, clock);
                let end = *clock;
                streams[input.0] = streams[input.0].touched(end);
                streams[output.0] = streams[output.0].touched(end);
                streams
                    .iter_mut()
                    .filter(|lifetime| lifetime.first < start)
                    .for_each(|lifetime| *lifetime = lifetime.spanning(start, end));
            }
        }
        *clock += 2;
    });
}

pub struct CompiledPipeline {
    workload: Option<crate::table::ColumnId>,
    streams: Vec<StreamDeclaration>,
    steps: Vec<PipelineStep>,
    lifetimes: Vec<Lifetime>,
    output: StreamIndex,
}

impl CompiledPipeline {
    pub(crate) fn new(
        streams: Vec<StreamDeclaration>,
        steps: Vec<PipelineStep>,
        output: StreamIndex,
    ) -> Self {
        let mut spans = vec![Lifetime::UNUSED; streams.len()];
        let mut clock = 0;
        lifetimes(&steps, &mut spans, &mut clock);
        spans[output.0] = spans[output.0].touched(clock);
        Self {
            streams,
            steps,
            workload: None,
            lifetimes: spans,
            output,
        }
    }

    pub(crate) fn by_count(
        mut self,
        world: &World,
        id: crate::table::ColumnId,
        rule: &'static str,
        work: usize,
    ) -> Self {
        let table = world.table(id.table);
        if let Some(column) = table.schema.column(id)
            && column.measure == crate::table::Measure::Count
            && column.share.is_none()
            && table.layout.span(id).row_words() == 1
            && table.rows > 0
            && table.origin == 0
            && matches!(&self.steps[..], [PipelineStep::System(_)])
            && self.streams[self.output.0].record_words == 1
            && world.device.row_packing.groups(rule, table.rows, work)
        {
            self.workload = Some(id);
        }
        self
    }

    pub fn output(&self) -> StreamIndex {
        self.output
    }

    fn capacities(&self, world: &World) -> Vec<usize> {
        self.streams
            .iter()
            .fold(Vec::new(), |mut capacities, stream| {
                let capacity = match stream.capacity {
                    StreamCapacity::Rows { table, keys } => {
                        (world.table(table).rows * world.extents.count(keys) as usize).max(1)
                    }
                    StreamCapacity::Like(index) => capacities[index.0],
                    StreamCapacity::Sum(left, right) => capacities[left.0] + capacities[right.0],
                };
                capacities.push(capacity);
                capacities
            })
    }

    pub fn placement(&self, world: &World) -> Placement {
        self.place(&self.capacities(world))
    }

    fn place(&self, capacities: &[usize]) -> Placement {
        let sizes = self
            .streams
            .iter()
            .zip(capacities.iter().copied())
            .map(|(stream, capacity)| StreamStore::raw_words(stream.record_words, capacity))
            .collect::<Vec<_>>();
        place(&self.lifetimes, &sizes)
    }

    pub fn run(&self, world: &World) -> Result<StreamSet> {
        let capacities = self.capacities(world);
        let placement = self.place(&capacities);
        let buffers = placement
            .words
            .iter()
            .map(|&words| world.device.empty(words))
            .collect::<Vec<GpuBuffer>>();
        self.execute(world, &capacities, &placement, &buffers)
    }

    pub(crate) fn run_stage(&self, world: &World) -> Result<()> {
        let capacities = self.capacities(world);
        let placement = self.place(&capacities);
        world.with_stream_buffers(&placement.words, |buffers| {
            self.execute(world, &capacities, &placement, buffers)
                .map(drop)
        })
    }

    fn execute(
        &self,
        world: &World,
        capacities: &[usize],
        placement: &Placement,
        buffers: &[GpuBuffer],
    ) -> Result<StreamSet> {
        let counts = Counts::new(&world.device, self.streams.len());
        let stores = self
            .streams
            .iter()
            .zip(capacities.iter().copied())
            .enumerate()
            .map(|(at, (stream, capacity))| {
                StreamStore::over(
                    buffers[placement.buffers[at]].clone(),
                    &format!("{}#{at}", stream.record),
                    stream.record_words,
                    capacity,
                    at,
                )
            })
            .collect::<Vec<_>>();
        let streams = StreamSet {
            counts,
            stores,
            records: self.streams.iter().map(|stream| stream.record).collect(),
        };
        self.run_steps(&self.steps, world, &streams)?;
        Ok(streams)
    }

    fn run_steps(&self, steps: &[PipelineStep], world: &World, streams: &StreamSet) -> Result<()> {
        let device = &world.device;
        let counts = &streams.counts;
        let store = |index: StreamIndex| &streams.stores[index.0];
        steps.iter().try_for_each(|step| match step {
            PipelineStep::System(system) => {
                let instance = self.bind(system, world, streams);
                self.run_system(system, &instance, world, streams);
                Ok(())
            }
            PipelineStep::Sort {
                input,
                output,
                field,
                width,
                run,
            } => {
                let bits = match width {
                    KeyWidth::Bits(bits) => *bits,
                    KeyWidth::Rows(table) => key_bits(world.table(table).rows.max(1)),
                };
                run(device, counts, store(*input), store(*output), *field, bits);
                Ok(())
            }
            PipelineStep::Allocate {
                input,
                output,
                allocation,
                run,
            } => {
                run(
                    allocation,
                    device,
                    counts,
                    world.home(allocation.capacity),
                    store(*input),
                    store(*output),
                );
                Ok(())
            }
            PipelineStep::Scatter { input, scatter } => {
                let table = world.home(scatter.column);
                scatter.run(
                    device,
                    &Posted {
                        counts,
                        table,
                        stream: store(*input),
                        faults: &world.faults,
                        kinds: &world.fault_kinds,
                    },
                );
                world.wrote(&BTreeSet::from([scatter.column]));
                Ok(())
            }
            PipelineStep::Operate {
                inputs,
                emission,
                access,
                run,
            } => {
                let inputs = inputs.iter().map(|&input| store(input)).collect::<Vec<_>>();
                store(emission.raw).clear_flags(device);
                run(
                    OperatorRun {
                        world,
                        counts,
                        output: store(emission.raw),
                    },
                    &inputs,
                )?;
                self.compact(emission, world, streams);
                world.wrote(&access.written());
                Ok(())
            }
            PipelineStep::Repeat {
                rounds,
                until,
                input,
                output,
                carry,
                body,
            } => {
                let commands = Repetition::of(body, self, world, streams);
                let round = || {
                    commands.run(self, world, streams)?;
                    if input != output {
                        carry(device, counts, store(*output), store(*input));
                    }
                    Ok(())
                };
                match until {
                    Until::Rounds => (0..*rounds).try_for_each(|_| round()),
                    Until::Empty if *rounds <= READBACK_SLOTS => {
                        (0..*rounds).try_for_each(|_| round())
                    }
                    Until::Empty => {
                        let log = Rounds {
                            world,
                            streams,
                            log: device.empty(READBACK_SLOTS as usize),
                            limit: *rounds,
                            slot: store(*input).slot,
                        };
                        let outcome = (0..*rounds).try_fold(VecDeque::new(), |pending, at| {
                            round().map_err(Halt::Failed)?;
                            log.advance(at, pending)
                        });
                        match outcome {
                            Ok(_) | Err(Halt::Finished) => Ok(()),
                            Err(Halt::Failed(error)) => Err(error),
                        }
                    }
                }
            }
        })
    }

    fn compact(&self, emission: &Emission, world: &World, streams: &StreamSet) {
        let raw = &streams.stores[emission.raw.0];
        let dense = &streams.stores[emission.dense.0];
        match self.workload {
            Some(id) if world.table(id.table).rows == raw.capacity => {
                crate::operator::workload::partition(
                    &world.device,
                    &streams.counts,
                    raw,
                    dense,
                    &world.table(id.table).column(id),
                )
            }
            _ => (emission.compact)(&world.device, &streams.counts, raw, dense),
        }
    }

    fn bind(&self, step: &SystemStep, world: &World, streams: &StreamSet) -> SystemInstance {
        (step.instantiate)(world, bindings(step, &streams.stores, &self.streams))
    }

    fn run_system(
        &self,
        step: &SystemStep,
        instance: &SystemInstance,
        world: &World,
        streams: &StreamSet,
    ) {
        let covered = instance
            .spec
            .visits_all_rows()
            .map(|table| world.table(table).rows);
        step.emission.iter().for_each(|emission| {
            let store = &streams.stores[emission.raw.0];
            if covered != Some(store.capacity) {
                store.clear_flags(&world.device);
            }
        });
        world.launch_over(std::slice::from_ref(instance), streams);
        step.emission
            .iter()
            .for_each(|emission| self.compact(emission, world, streams));
    }
}
