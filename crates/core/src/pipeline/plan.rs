use super::{KeyWidth, PipelineStep, StreamCapacity, StreamIndex, SystemStep, bindings};
use crate::{
    stream::{Counts, StreamStore},
    system::SystemInstance,
    world::{StreamSet, World, Wrote},
};
use burn_wgpu::CubeTensor;

#[derive(Clone, Copy, Debug)]
pub struct StreamDeclaration {
    pub record: &'static str,
    pub record_words: usize,
    pub capacity: StreamCapacity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lifetime {
    first: usize,
    last: usize,
}

impl Lifetime {
    fn touched(self, at: usize) -> Self {
        Self {
            first: self.first.min(at),
            last: self.last.max(at),
        }
    }

    fn spanning(self, start: usize, end: usize) -> Self {
        let escapes = self.first <= end && self.last >= start && self.first != usize::MAX;
        match escapes {
            true => self.touched(start).touched(end),
            false => self,
        }
    }
}

struct SharedBuffer {
    words: usize,
    free_after: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamPlacement {
    pub buffers: Vec<usize>,
    pub words: Vec<usize>,
}

fn lifetimes(steps: &[PipelineStep], streams: &mut [Lifetime], clock: &mut usize) {
    steps.iter().for_each(|step| {
        let start = *clock;
        let mut touch = |index: StreamIndex, at: usize| {
            streams[index.0] = streams[index.0].touched(at);
        };
        match step {
            PipelineStep::System(system) => {
                system.input.iter().for_each(|&input| touch(input, start));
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

fn place(lifetimes: &[Lifetime], sizes: &[usize]) -> StreamPlacement {
    let mut order = (0..lifetimes.len()).collect::<Vec<_>>();
    order.sort_by_key(|&stream| (lifetimes[stream].first, stream));
    let mut buffers = Vec::<SharedBuffer>::new();
    let mut placed = vec![0; lifetimes.len()];
    order.into_iter().for_each(|stream| {
        let lifetime = lifetimes[stream];
        let free = buffers
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.free_after < lifetime.first)
            .max_by_key(|(_, buffer)| buffer.words)
            .map(|(at, _)| at);
        let at = free.unwrap_or(buffers.len());
        match free {
            Some(at) => {
                buffers[at].words = buffers[at].words.max(sizes[stream]);
                buffers[at].free_after = lifetime.last;
            }
            None => buffers.push(SharedBuffer {
                words: sizes[stream],
                free_after: lifetime.last,
            }),
        }
        placed[stream] = at;
    });
    StreamPlacement {
        buffers: placed,
        words: buffers.into_iter().map(|buffer| buffer.words).collect(),
    }
}

pub struct CompiledPipeline {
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
        let mut spans = vec![
            Lifetime {
                first: usize::MAX,
                last: 0,
            };
            streams.len()
        ];
        let mut clock = 0;
        lifetimes(&steps, &mut spans, &mut clock);
        spans[output.0] = spans[output.0].touched(clock);
        Self {
            streams,
            steps,
            lifetimes: spans,
            output,
        }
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
                };
                capacities.push(capacity);
                capacities
            })
    }

    pub fn placement(&self, world: &World) -> StreamPlacement {
        let sizes = self
            .streams
            .iter()
            .zip(self.capacities(world))
            .map(|(stream, capacity)| StreamStore::raw_words(stream.record_words, capacity))
            .collect::<Vec<_>>();
        place(&self.lifetimes, &sizes)
    }

    pub fn run(&self, world: &World) -> StreamSet {
        let placement = self.placement(world);
        let buffers = placement
            .words
            .iter()
            .map(|&words| world.device.empty(words))
            .collect::<Vec<CubeTensor>>();
        let counts = Counts::new(&world.device, self.streams.len());
        let stores = self
            .streams
            .iter()
            .zip(self.capacities(world))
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
        self.run_steps(&self.steps, world, &streams);
        streams
    }

    fn run_steps(&self, steps: &[PipelineStep], world: &World, streams: &StreamSet) {
        let device = &world.device;
        let counts = &streams.counts;
        let store = |index: StreamIndex| &streams.stores[index.0];
        steps.iter().for_each(|step| match step {
            PipelineStep::System(system) => self.run_system(system, world, streams),
            PipelineStep::Sort {
                input,
                output,
                field,
                width,
                run,
            } => {
                let bits = match width {
                    KeyWidth::Bits(bits) => *bits,
                    KeyWidth::Rows(table) => {
                        usize::BITS - world.table(table).rows.max(1).leading_zeros()
                    }
                };
                run(device, counts, store(*input), store(*output), *field, bits);
            }
            PipelineStep::Allocate {
                input,
                output,
                allocation,
                run,
            } => run(
                allocation,
                device,
                counts,
                world.table(allocation.capacity.table),
                store(*input),
                store(*output),
            ),
            PipelineStep::Scatter { input, scatter } => {
                scatter.run(
                    device,
                    counts,
                    world.table(scatter.column.table),
                    store(*input),
                    &world.faults,
                    &world.fault_kinds,
                );
                world.wrote(|column| match column == scatter.column {
                    true => Wrote::Changed,
                    false => Wrote::Untouched,
                });
            }
            PipelineStep::Repeat {
                rounds,
                input,
                output,
                carry,
                body,
            } => (0..*rounds).for_each(|_| {
                self.run_steps(body, world, streams);
                carry(device, counts, store(*output), store(*input));
            }),
        });
    }

    fn run_system(&self, step: &SystemStep, world: &World, streams: &StreamSet) {
        let instance: SystemInstance =
            (step.instantiate)(world, bindings(step, &streams.stores, &self.streams));
        step.emission.iter().for_each(|emission| {
            streams.stores[emission.raw.0].clear_flags(&world.device);
        });
        world.launch_over(&[instance], streams);
        step.emission.iter().for_each(|emission| {
            (emission.compact)(
                &world.device,
                &streams.counts,
                &streams.stores[emission.raw.0],
                &streams.stores[emission.dense.0],
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_share_memory_only_when_their_lifetimes_do_not_overlap() {
        let spans =
            [(0, 1), (1, 3), (3, 4), (4, 6), (5, 6)].map(|(first, last)| Lifetime { first, last });
        let placement = place(&spans, &[100, 80, 120, 90, 10]);
        spans.iter().enumerate().for_each(|(a, left)| {
            spans.iter().enumerate().skip(a + 1).for_each(|(b, right)| {
                let overlap = left.first <= right.last && right.first <= left.last;
                assert!(!overlap || placement.buffers[a] != placement.buffers[b]);
            })
        });
        assert_eq!(placement.words.len(), 2);
    }
}
