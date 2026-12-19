use super::{
    AsBufferArg, Binding, BoundArgument, ConfigId, ProgramBuilder, ProgramHost, Stage, System,
    argument::{CompiledArgument, FrameShape},
    program::{Gathering, Linked, Planned, RosterLaunch, Work},
    stage::Seating,
};
use crate::storage::layout::WORD_BYTES;
use cubecl::{
    ir::{
        AddressType, ElemType, UIntKind,
        settings::{ExecutionMode, KernelSettings},
    },
    prelude::*,
    server::{BufferBinding, KernelResource},
};
use std::ops::Range;

struct InstanceArgument {
    config: ConfigId,
    argument: BoundArgument,
}

#[derive(Default)]
pub struct Instance {
    counts: Vec<usize>,
    arguments: Vec<InstanceArgument>,
}

impl Instance {
    pub fn counting(counts: impl Into<Vec<usize>>) -> Self {
        Self {
            counts: counts.into(),
            arguments: Vec::new(),
        }
    }

    pub fn of<C: LaunchArg>(items: usize, input: C::RuntimeArg) -> Self
    where
        C::RuntimeArg: 'static,
    {
        Self::counting([items]).with::<C>(input)
    }

    pub fn with<C: LaunchArg>(mut self, input: C::RuntimeArg) -> Self
    where
        C::RuntimeArg: 'static,
    {
        self.arguments.push(InstanceArgument {
            config: ConfigId::of::<C>(),
            argument: ConfigId::argument::<C>(input),
        });
        self
    }
}

#[derive(Clone, Copy)]
struct ScalarBytes {
    ty: ElemType,
    bytes: usize,
}

struct ProbedArgument {
    config: ConfigId,
    compiled: CompiledArgument,
    buffers: Vec<BufferBinding>,
    sizes: Vec<ScalarBytes>,
    scalars: Vec<u32>,
}

impl ProbedArgument {
    fn of(instance: InstanceArgument) -> Self {
        let mut launcher = KernelLauncher::new(KernelSettings::new(
            CubeDim::new_single().into(),
            ExecutionMode::Checked,
            AddressType::U32,
        ));
        let compiled = instance.argument.register(&mut launcher);
        let sizes = launcher
            .scalar_sizes()
            .into_iter()
            .map(|(ty, bytes)| ScalarBytes { ty, bytes })
            .collect::<Vec<_>>();
        assert!(
            sizes
                .iter()
                .all(|size| size.ty == ElemType::UInt(UIntKind::U32)),
            "an instanced launch takes only u32 scalars"
        );
        let arguments = launcher.into_bindings();
        let words = sizes.iter().map(|size| size.bytes / WORD_BYTES).sum();
        let info: &[u32] = bytemuck::cast_slice(&arguments.info.data);
        Self {
            config: instance.config,
            scalars: info[..words].to_vec(),
            buffers: arguments
                .resources
                .into_iter()
                .map(|resource| match resource {
                    KernelResource::Buffer(binding) => binding,
                    _ => panic!("an instanced launch binds only plain buffers"),
                })
                .collect(),
            compiled,
            sizes,
        }
    }

    fn shares(&self, other: &Self) -> bool {
        self.compiled == other.compiled
            && self
                .buffers
                .iter()
                .zip(&other.buffers)
                .all(|(own, other)| own.memory.id() == other.memory.id())
    }

    fn shape(&self, start: usize) -> FrameShape {
        FrameShape {
            start,
            scalars: self.scalars.len(),
            buffers: self.buffers.len(),
        }
    }

    fn row(&self, spans: &[Range<u64>]) -> impl Iterator<Item = u32> {
        let buffers = self.buffers.iter().zip(spans).flat_map(|(buffer, span)| {
            let range = buffer.range();
            [range.start - span.start, range.end - range.start]
                .map(|bytes| (bytes / WORD_BYTES as u64) as u32)
        });
        self.scalars.iter().copied().chain(buffers)
    }

    fn bound(&self) -> BoundArgument {
        let buffers = self
            .buffers
            .iter()
            .map(|buffer| spanning(buffer, &buffer.range()))
            .collect::<Vec<_>>();
        let sizes = self.sizes.clone();
        let scalars = self.scalars.clone();
        self.compiled.bound(move |launcher| {
            buffers
                .into_iter()
                .for_each(|buffer| launcher.register_buffer(buffer, WORD_BYTES, 1));
            let bytes = bytemuck::cast_slice::<u32, u8>(&scalars);
            sizes.iter().fold(0, |start, size| {
                let end = start + size.bytes;
                launcher.register_scalar_raw(&bytes[start..end], size.ty);
                end
            });
        })
    }

    fn framed(&self, framing: &Framing) -> BoundArgument {
        let buffers = self
            .buffers
            .iter()
            .zip(&framing.spans)
            .map(|(buffer, span)| spanning(buffer, span))
            .collect::<Vec<_>>();
        let sizes = self.sizes.clone();
        self.compiled.framed(framing.shape, move |launcher| {
            buffers
                .into_iter()
                .for_each(|buffer| launcher.register_buffer(buffer, WORD_BYTES, 1));
            sizes.iter().for_each(|size| {
                launcher.register_scalar_raw(&vec![0; size.bytes], size.ty);
            });
        })
    }
}

fn spanning(buffer: &BufferBinding, span: &Range<u64>) -> BufferArg {
    let binding = BufferBinding {
        offset_start: Some(span.start),
        offset_end: Some(buffer.size - span.end),
        ..buffer.clone()
    };
    let words = (span.end - span.start) as usize / WORD_BYTES;
    unsafe { BufferArg::from_raw_parts_binding(binding, words) }
}

struct Framing {
    shape: FrameShape,
    spans: Vec<Range<u64>>,
}

struct Probed {
    counts: Vec<usize>,
    arguments: Vec<ProbedArgument>,
}

impl Probed {
    fn of(instance: Instance) -> Self {
        Self {
            counts: instance.counts,
            arguments: instance
                .arguments
                .into_iter()
                .map(ProbedArgument::of)
                .collect(),
        }
    }

    fn shares(&self, other: &Self) -> bool {
        self.arguments
            .iter()
            .zip(&other.arguments)
            .all(|(own, other)| own.shares(other))
    }

    fn bindings(&self) -> Vec<Binding<'_>> {
        self.arguments
            .iter()
            .map(|argument| Binding::bound(argument.config, || argument.bound()))
            .collect()
    }

    fn row(&self, framings: &[Framing]) -> impl Iterator<Item = u32> {
        self.arguments
            .iter()
            .zip(framings)
            .flat_map(|(argument, framing)| argument.row(&framing.spans))
    }
}

struct Batch {
    instances: Vec<Probed>,
}

impl Batch {
    fn framings(&self) -> Vec<Framing> {
        let span = |argument: usize, buffer: usize| {
            self.instances
                .iter()
                .map(|instance| instance.arguments[argument].buffers[buffer].range())
                .reduce(|span, range| span.start.min(range.start)..span.end.max(range.end))
                .unwrap_or_default()
        };
        self.instances[0]
            .arguments
            .iter()
            .enumerate()
            .scan(0, |start, (at, argument)| {
                let shape = argument.shape(*start);
                *start = shape.end();
                Some(Framing {
                    shape,
                    spans: (0..argument.buffers.len())
                        .map(|buffer| span(at, buffer))
                        .collect(),
                })
            })
            .collect()
    }

    fn launch(&self, host: &impl ProgramHost, links: &[Linked]) {
        let device = host.device();
        let counts = self
            .instances
            .iter()
            .map(|instance| instance.counts.as_slice())
            .collect::<Vec<_>>();
        let builder = ProgramBuilder::counted(device, links, &counts);
        match self.instances.as_slice() {
            [alone] => builder.build().run(host, &alone.bindings()),
            _ => self.launch_framed(host, builder.planned()),
        }
    }

    fn launch_framed(&self, host: &impl ProgramHost, planned: Planned) {
        let device = host.device();
        let Planned { launches, table } = planned;
        let framings = self.framings();
        let rows = self
            .instances
            .iter()
            .flat_map(|instance| instance.row(&framings));
        let first = table.len() as u32;
        let stride = framings.last().map_or(0, |framing| framing.shape.end());
        let table = device.tensor(&table.iter().copied().chain(rows).collect::<Vec<_>>());
        let arguments = &self.instances[0].arguments;
        launches.into_iter().for_each(|launch| {
            let mut tables = SequenceArg::new();
            tables.push(table.buffer_arg());
            let seating = Seating {
                roster: RosterLaunch {
                    counts: SequenceArg::new(),
                    tables,
                    first: launch.links[0] as u32,
                    parts: self.instances.len() as u32,
                    past_groups: launch.past_groups,
                    gathering: Gathering::Many,
                },
                first,
                stride: stride as u32,
                width: launch.width,
                fusing: launch.pace.fusing(),
            };
            let framed = arguments
                .iter()
                .zip(&framings)
                .filter(|(argument, _)| launch.takes(argument.config))
                .map(|(argument, framing)| argument.framed(framing))
                .collect::<Vec<_>>();
            host.host(&launch.casts, |standing| {
                framed
                    .into_iter()
                    .chain(standing)
                    .fold(Stage::new(launch.systems), Stage::bind)
                    .launch_instances(device, launch.groups, seating, launch.pace);
            });
        });
    }
}

pub struct Chain<'a, H> {
    host: &'a H,
    links: Vec<Linked>,
}

impl<'a, H: ProgramHost> Chain<'a, H> {
    pub fn on(host: &'a H) -> Self {
        Self {
            host,
            links: Vec::new(),
        }
    }

    fn link<S: System>(mut self, system: S, work: Work) -> Self {
        self.links
            .push(Linked::new(self.host.device(), system, work));
        self
    }

    pub fn items<S: System>(self, system: S) -> Self {
        self.link(system, Work::Items)
    }

    pub fn teams<S: System>(self, system: S) -> Self {
        self.link(system, Work::Teams)
    }

    pub fn crews<S: System>(self, system: S) -> Self {
        self.link(system, Work::Crews)
    }

    pub fn launch(&self, instances: impl IntoIterator<Item = Instance>) {
        instances
            .into_iter()
            .map(Probed::of)
            .fold(Vec::<Batch>::new(), |mut batches, probed| {
                match batches
                    .iter_mut()
                    .find(|batch| batch.instances[0].shares(&probed))
                {
                    Some(batch) => batch.instances.push(probed),
                    None => batches.push(Batch {
                        instances: vec![probed],
                    }),
                }
                batches
            })
            .iter()
            .for_each(|batch| batch.launch(self.host, &self.links));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Device,
        gpu::{profiling::Metering, tensor::word_slice},
        parallel::crew::{Chunk, Tally, one_crew},
        storage::tiles::Words,
        system,
        system::{Config, Group, Members, RowId, Tiling, dispatch},
        testing::device,
    };
    use anyhow::Result;
    use burn_wgpu::CubeTensor;

    const LOTS: [usize; 6] = [3, 700, 0, 64, 129, 1];
    const SMALL_LOTS: [usize; 5] = [3, 400, 0, 64, 1];

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Rule {
        Add,
        Multiply,
    }

    #[derive(CubeType, CubeLaunch)]
    struct LotInput {
        prices: Words,
        stock: Box<[u32]>,
        output: Words,
        shared: Words,
        rows: u32,
        rate: u32,
        bonus: u32,
        #[cube(comptime)]
        rule: Rule,
    }

    #[system(threads)]
    fn price_lot(input: Config<LotInput>, members: Members) {
        let mut input = input.value;
        let row = members.item;
        if row < input.rows {
            let price = input.prices.get(row) + input.shared.get(row % input.shared.len());
            let stock = input.stock[row as usize] + input.stock.len() as u32;
            let priced = match comptime!(input.rule) {
                Rule::Add => price + input.rate * stock,
                Rule::Multiply => price * input.rate + stock,
            };
            input
                .output
                .set(row, priced + input.bonus * input.prices.len());
        }
    }

    #[system(threads, lanes = Search)]
    fn search_lot(input: Config<LotInput>, id: RowId, group: Group) {
        let mut input = input.value;
        if id.row < input.rows {
            let mut least = u32::MAX - group.lane();
            let mut at = group.lane();
            while at < input.prices.len() {
                least = min(least, input.prices.get(at) ^ (id.row * input.rate));
                at += group.width();
            }
            let least = group.minimum(least);
            if group.leader() {
                input.output.set(id.row, least + input.bonus);
            }
        }
    }

    #[derive(CubeType, CubeLaunch)]
    struct TotalInput {
        output: Words,
        totals: Words,
        rows: u32,
        seed: u32,
    }

    #[system(threads)]
    fn total_lot(input: Config<TotalInput>, members: Members) {
        let mut input = input.value;
        let mut tally = Tally::<u32>::idle();
        let chunk = Chunk::of(input.rows, &members);
        let mut sum = 0u32;
        for row in chunk.start..chunk.end {
            sum += input.output.get(row);
        }
        let total = tally.prefix(sum, &members).total;
        if members.unit == 0 {
            input.totals.set(0, total + input.seed);
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Holding {
        Shared,
        Separate,
    }

    struct Market {
        lots: Vec<usize>,
        totals: CubeTensor,
        prices: Vec<CubeTensor>,
        stock: Vec<CubeTensor>,
        output: Vec<CubeTensor>,
        shared: CubeTensor,
    }

    impl Market {
        fn new(device: &Device, lots: &[usize], holding: Holding) -> Self {
            let words = |lot: usize, seed: u32| {
                (0..lots[lot].max(1) as u32)
                    .map(|row| (row + 1).wrapping_mul(2_654_435_761 + seed + lot as u32) >> 20)
                    .collect::<Vec<_>>()
            };
            let held = |seed: u32| match holding {
                Holding::Separate => (0..lots.len())
                    .map(|lot| device.tensor(&words(lot, seed)))
                    .collect::<Vec<_>>(),
                Holding::Shared => {
                    let lots = (0..lots.len())
                        .map(|lot| words(lot, seed))
                        .collect::<Vec<_>>();
                    let strip = device.tensor(&lots.concat());
                    lots.iter()
                        .scan(0, |first, lot| {
                            let start = *first;
                            *first += lot.len();
                            Some(word_slice(&strip, start, lot.len()))
                        })
                        .collect()
                }
            };
            Self {
                totals: device.tensor(&vec![0; lots.len()]),
                prices: held(1),
                stock: held(2),
                output: held(3),
                shared: device.tensor(&[5, 7, 11]),
                lots: lots.to_vec(),
            }
        }

        fn instance(&self, lot: usize) -> LotInputLaunch {
            LotInputLaunch {
                prices: self.prices[lot].buffer_arg(),
                stock: self.stock[lot].buffer_arg(),
                output: self.output[lot].buffer_arg(),
                shared: self.shared.buffer_arg(),
                rows: self.lots[lot] as u32,
                rate: 3 + lot as u32,
                bonus: 100 * lot as u32,
                rule: match lot % 2 {
                    0 => Rule::Add,
                    _ => Rule::Multiply,
                },
            }
        }

        fn total(&self, lot: usize) -> TotalInputLaunch {
            TotalInputLaunch {
                output: self.output[lot].buffer_arg(),
                totals: word_slice(&self.totals, lot, 1).buffer_arg(),
                rows: self.lots[lot] as u32,
                seed: lot as u32,
            }
        }

        fn written(&self, device: &Device) -> Result<Vec<Vec<u32>>> {
            self.output
                .iter()
                .chain([&self.totals])
                .map(|lot| device.read(lot))
                .collect()
        }
    }

    fn compare<S: System>(system: S, holding: Holding, launches: u64) -> Result<()> {
        let device = device(64)?;
        let looped = Market::new(&device, &LOTS, holding);
        (0..LOTS.len()).for_each(|lot| {
            dispatch::<_, LotInput>(&device, system.clone(), Tiling::items(LOTS[lot]), |_| {
                looped.instance(lot)
            });
        });
        let instanced = Market::new(&device, &LOTS, holding);
        device.meter.start(Metering::Launches);
        Chain::on(&device).items(system).launch(
            (0..LOTS.len()).map(|lot| Instance::of::<LotInput>(LOTS[lot], instanced.instance(lot))),
        );
        assert_eq!(metered(&device), launches, "{holding:?}");
        assert_eq!(
            instanced.written(&device)?,
            looped.written(&device)?,
            "{holding:?}"
        );
        Ok(())
    }

    fn compare_chains(lots: &[usize], launches: u64) -> Result<()> {
        let device = device(64)?;
        let looped = Market::new(&device, lots, Holding::Shared);
        (0..lots.len()).for_each(|lot| {
            dispatch::<_, LotInput>(&device, price_lot, Tiling::items(lots[lot]), |_| {
                looped.instance(lot)
            });
            dispatch::<_, TotalInput>(&device, total_lot, one_crew(), |_| looped.total(lot));
        });
        let chained = Market::new(&device, lots, Holding::Shared);
        device.meter.start(Metering::Launches);
        Chain::on(&device)
            .items(price_lot)
            .crews(total_lot)
            .launch((0..lots.len()).map(|lot| {
                Instance::counting([lots[lot], 1])
                    .with::<LotInput>(chained.instance(lot))
                    .with::<TotalInput>(chained.total(lot))
            }));
        assert_eq!(metered(&device), launches, "{lots:?}");
        assert_eq!(chained.written(&device)?, looped.written(&device)?);
        Ok(())
    }

    fn metered(device: &Device) -> u64 {
        device
            .meter
            .costs()
            .values()
            .map(|cost| cost.launches)
            .sum()
    }

    #[test]
    fn instanced_chains_write_what_their_steps_write_in_turn_on_gpu() -> Result<()> {
        compare_chains(&SMALL_LOTS, 2)?;
        compare_chains(&LOTS, 3)
    }

    #[test]
    fn instances_write_what_a_loop_of_launches_writes_on_gpu() -> Result<()> {
        compare(price_lot, Holding::Shared, 2)?;
        compare(price_lot, Holding::Separate, 5)?;
        compare(search_lot, Holding::Shared, 2)
    }
}
