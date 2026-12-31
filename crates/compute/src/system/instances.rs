use super::{
    AsBufferArg, Binding, BoundArgument, CONFIG_LABEL, Cast, ConfigId, FrameArg, FrameContents,
    ProgramBuilder, ProgramHost, Stage, Standings, System,
    argument::{CompiledArgument, FrameShape, SharedSlots},
    frame::Scalars,
    program::{Footing, Gathering, Linked, Planned, RosterLaunch, Rows, Taker, Work},
    stage::{Fit, Seating},
};
use crate::storage::layout::WORD_BYTES;
use cubecl::{prelude::*, server::BufferBinding};
use std::ops::Range;

pub struct InstanceArgument {
    pub argument: BoundArgument,
    taker: Taker,
    contents: FrameContents,
}

impl InstanceArgument {
    pub fn of<P: FrameArg>(label: &str, argument: P::RuntimeArg) -> Self
    where
        P::RuntimeArg: 'static,
    {
        Self::taken::<P>(label, Taker::Every, argument)
    }

    pub fn config<C: FrameArg>(argument: C::RuntimeArg) -> Self
    where
        C::RuntimeArg: 'static,
    {
        Self::taken::<C>(CONFIG_LABEL, Taker::Asking(ConfigId::of::<C>()), argument)
    }

    fn taken<P: FrameArg>(label: &str, taker: Taker, mut argument: P::RuntimeArg) -> Self
    where
        P::RuntimeArg: 'static,
    {
        let mut contents = FrameContents::default();
        P::record(&mut argument, &mut contents);
        Self {
            argument: BoundArgument::new::<P>(label, argument),
            taker,
            contents,
        }
    }
}

#[derive(Default)]
pub struct Instance {
    counts: Vec<Rows>,
    arguments: Vec<InstanceArgument>,
}

impl Instance {
    pub fn counting<E: Into<Rows>>(counts: impl IntoIterator<Item = E>) -> Self {
        Self {
            counts: counts.into_iter().map(Into::into).collect(),
            arguments: Vec::new(),
        }
    }

    pub fn of<C: FrameArg>(items: impl Into<Rows>, input: C::RuntimeArg) -> Self
    where
        C::RuntimeArg: 'static,
    {
        Self::counting([items]).with::<C>(input)
    }

    pub fn with<C: FrameArg>(self, input: C::RuntimeArg) -> Self
    where
        C::RuntimeArg: 'static,
    {
        self.holding([InstanceArgument::config::<C>(input)])
    }

    pub fn holding(mut self, arguments: impl IntoIterator<Item = InstanceArgument>) -> Self {
        self.arguments.extend(arguments);
        self
    }
}

struct ProbedArgument {
    taker: Taker,
    compiled: CompiledArgument,
    contents: FrameContents,
    shared: SharedSlots,
}

impl ProbedArgument {
    fn of(instance: InstanceArgument) -> Self {
        Self {
            taker: instance.taker,
            compiled: instance.argument.compiled(),
            contents: instance.contents,
            shared: SharedSlots::default(),
        }
    }

    fn shares(&self, other: &Self) -> bool {
        self.compiled == other.compiled
            && self
                .contents
                .buffers
                .iter()
                .zip(&other.contents.buffers)
                .all(|(own, other)| own.memory.id() == other.memory.id())
    }

    fn shape(&self, start: usize, shared: SharedSlots) -> FrameShape {
        FrameShape {
            start,
            scalars: self.contents.scalars.count(),
            buffers: self.contents.buffers.len(),
            shared,
        }
    }

    fn row(&self, spans: &[Range<u64>]) -> impl Iterator<Item = u32> {
        let buffers = self
            .contents
            .buffers
            .iter()
            .zip(spans)
            .flat_map(|(buffer, span)| {
                let range = buffer.range();
                [range.start - span.start, range.end - range.start]
                    .map(|bytes| (bytes / WORD_BYTES as u64) as u32)
            });
        self.contents.scalars.bits().chain(buffers)
    }

    fn registering(
        &self,
        spans: &[Range<u64>],
        scalars: Scalars,
    ) -> impl FnOnce(&mut KernelLauncher) + Send + Sync + use<> {
        let buffers = self
            .contents
            .buffers
            .iter()
            .zip(spans)
            .map(|(buffer, span)| spanning(buffer, span))
            .collect::<Vec<_>>();
        move |launcher| {
            buffers
                .into_iter()
                .for_each(|buffer| launcher.register_buffer(buffer, WORD_BYTES, 1));
            scalars.register(launcher);
        }
    }

    fn bound(&self) -> BoundArgument {
        let buffers = self.contents.buffers.iter();
        let spans = buffers.map(BufferBinding::range).collect::<Vec<_>>();
        let scalars = self.contents.scalars.clone();
        self.compiled.bound(self.registering(&spans, scalars))
    }

    fn framed(&self, framing: &Framing) -> BoundArgument {
        let scalars = Scalars::zeros(framing.shape.scalars);
        let register = self.registering(&framing.spans, scalars);
        self.compiled.framed(framing.shape, register)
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
    counts: Vec<Rows>,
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
            .map(|argument| Binding::taken(argument.taker, || argument.bound()))
            .collect()
    }

    fn row(&self, framings: &[Framing]) -> impl Iterator<Item = u32> {
        self.arguments
            .iter()
            .zip(framings)
            .flat_map(|(argument, framing)| argument.row(&framing.spans))
    }
}

struct Holding {
    instance: usize,
    argument: usize,
    buffer: usize,
    memory: usize,
    range: Range<u64>,
}

impl Holding {
    fn all(instances: &[Probed]) -> Vec<Self> {
        let buffers = |argument: usize| {
            instances
                .iter()
                .map(|probed| probed.arguments[argument].contents.buffers.len())
                .max()
                .unwrap_or(0)
        };
        let slots = (0..instances[0].arguments.len())
            .flat_map(|argument| (0..buffers(argument)).map(move |buffer| (argument, buffer)));
        let mut holdings = slots
            .flat_map(|(argument, buffer)| {
                instances
                    .iter()
                    .enumerate()
                    .filter_map(move |(instance, probed)| {
                        let binding = probed.arguments[argument].contents.buffers.get(buffer)?;
                        Some(Self {
                            instance,
                            argument,
                            buffer,
                            memory: binding.memory.id().value,
                            range: binding.range(),
                        })
                    })
            })
            .filter(|holding| !holding.range.is_empty())
            .collect::<Vec<_>>();
        holdings.sort_by_key(|holding| (holding.memory, holding.range.start));
        holdings
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Users {
    One(usize),
    Several,
}

struct Region {
    memory: usize,
    end: u64,
    users: Users,
    holdings: Range<usize>,
}

impl Region {
    fn of(at: usize, holding: &Holding) -> Self {
        Self {
            memory: holding.memory,
            end: holding.range.end,
            users: Users::One(holding.instance),
            holdings: at..at + 1,
        }
    }

    fn meets(&self, holding: &Holding) -> bool {
        self.memory == holding.memory && holding.range.start < self.end
    }

    fn join(&mut self, holding: &Holding) {
        self.end = self.end.max(holding.range.end);
        self.holdings.end += 1;
        self.users = match self.users == Users::One(holding.instance) {
            true => self.users,
            false => Users::Several,
        };
    }

    fn all(holdings: &[Holding]) -> Vec<Self> {
        holdings
            .iter()
            .enumerate()
            .fold(Vec::<Self>::new(), |mut regions, (at, holding)| {
                match regions.last_mut() {
                    Some(region) if region.meets(holding) => region.join(holding),
                    _ => regions.push(Self::of(at, holding)),
                }
                regions
            })
    }
}

struct Batch {
    instances: Vec<Probed>,
}

impl Batch {
    fn alone(instance: Probed) -> Self {
        Self {
            instances: vec![instance],
        }
    }

    fn gathered(instances: Vec<Probed>) -> Vec<Self> {
        match instances.len() {
            0 | 1 => instances.into_iter().map(Self::alone).collect(),
            _ => Self::merged(instances),
        }
    }

    fn merged(mut instances: Vec<Probed>) -> Vec<Self> {
        let holdings = Holding::all(&instances);
        Region::all(&holdings)
            .into_iter()
            .filter(|region| region.users == Users::Several)
            .flat_map(|region| &holdings[region.holdings])
            .for_each(|holding| {
                instances[holding.instance].arguments[holding.argument]
                    .shared
                    .insert(holding.buffer);
            });
        instances
            .into_iter()
            .fold(Vec::<Self>::new(), |mut batches, probed| {
                match batches
                    .iter_mut()
                    .find(|batch| batch.instances[0].shares(&probed))
                {
                    Some(batch) => batch.instances.push(probed),
                    None => batches.push(Self::alone(probed)),
                }
                batches
            })
    }

    fn framings(&self) -> Vec<Framing> {
        let shared = |argument: usize| {
            self.instances
                .iter()
                .map(|instance| instance.arguments[argument].shared)
                .fold(SharedSlots::default(), SharedSlots::joined)
        };
        let span = |argument: usize, buffer: usize| {
            self.instances
                .iter()
                .map(|instance| instance.arguments[argument].contents.buffers[buffer].range())
                .reduce(|span, range| span.start.min(range.start)..span.end.max(range.end))
                .unwrap_or_default()
        };
        self.instances[0]
            .arguments
            .iter()
            .enumerate()
            .scan(0, |start, (at, argument)| {
                let shape = argument.shape(*start, shared(at));
                *start = shape.end();
                Some(Framing {
                    shape,
                    spans: (0..argument.contents.buffers.len())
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
            _ => self.launch_framed(host, links, builder.planned()),
        }
    }

    fn launch_in_turn(&self, host: &impl ProgramHost, links: &[Linked], steps: &[usize]) {
        let links = steps
            .iter()
            .map(|&step| links[step].clone())
            .collect::<Vec<_>>();
        self.instances.iter().for_each(|instance| {
            let counts = steps
                .iter()
                .map(|&step| instance.counts[step])
                .collect::<Vec<_>>();
            ProgramBuilder::counted(host.device(), &links, &[&counts])
                .build()
                .run(host, &instance.bindings());
        });
    }

    fn launch_framed(&self, host: &impl ProgramHost, links: &[Linked], planned: Planned) {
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
                .filter(|(argument, _)| launch.takes(argument.taker))
                .map(|(argument, framing)| argument.framed(framing))
                .collect::<Vec<_>>();
            let mut fit = Fit::Launched;
            host.host(&launch.casts, launch.writers, |standing| {
                fit = Stage::holding(launch.systems, framed.into_iter().chain(standing))
                    .launch_instances(device, launch.workload, seating, launch.pace);
            });
            match fit {
                Fit::Launched => {}
                Fit::Crowded => self.launch_in_turn(host, links, &launch.links),
            }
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

    fn link<S: System>(mut self, system: S, cast: Cast, work: Work) -> Self {
        self.links
            .push(Linked::new(self.host.device(), system, cast, work));
        self
    }

    pub fn rows_under<S: System>(mut self, system: S, standings: &Standings) -> Self {
        let cast = Cast::under(&system, standings);
        let work = Work::over_rows(cast.spec.lanes);
        let mode = self.host.query_mode(cast.spec.lanes, S::QUERY_WORK);
        self.links.push(Linked::planned(
            self.host.device(),
            system,
            cast,
            work,
            mode,
        ));
        self
    }

    pub fn items<S: System>(self, system: S) -> Self {
        let cast = Cast::of(&system);
        self.link(system, cast, Work::Items)
    }

    pub fn crews<S: System>(self, system: S) -> Self {
        let cast = Cast::of(&system);
        self.link(system, cast, Work::Crews)
    }

    fn footing(&self) -> Footing {
        match self
            .links
            .iter()
            .any(|link| link.footing() == Footing::World)
        {
            true => Footing::World,
            false => Footing::OwnBuffers,
        }
    }

    pub fn launch(&self, instances: impl IntoIterator<Item = Instance>) {
        match self.footing() {
            Footing::World => instances
                .into_iter()
                .for_each(|instance| self.launch_at_once([instance])),
            Footing::OwnBuffers => self.launch_at_once(instances),
        }
    }

    pub fn launch_at_once(&self, instances: impl IntoIterator<Item = Instance>) {
        Batch::gathered(instances.into_iter().map(Probed::of).collect())
            .iter()
            .for_each(|batch| batch.launch(self.host, &self.links));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Device,
        capabilities::Backend,
        gpu::{profiling::Metering, tensor::word_slice},
        parallel::crew::{Chunk, Tally, one_crew},
        storage::tiles::Words,
        system,
        system::{Config, Group, Launched, Members, RowId, Tiling, dispatch},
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

    #[derive(CubeType, CubeLaunch, FrameArg)]
    struct Perks {
        bonus: u32,
        shared: Words,
    }

    #[derive(CubeType, CubeLaunch, FrameArg)]
    struct LotInput {
        prices: Words,
        stock: Box<[u32]>,
        rows: u32,
        perks: Perks,
        output: Words,
        rate: u32,
        #[cube(comptime)]
        rule: Rule,
    }

    #[system(threads)]
    fn price_lot(input: Config<LotInput>, members: Members) {
        let mut input = input.value;
        let row = members.item;
        if row < input.rows {
            let price =
                input.prices.get(row) + input.perks.shared.get(row % input.perks.shared.len());
            let stock = input.stock[row as usize] + input.stock.len() as u32;
            let priced = match comptime!(input.rule) {
                Rule::Add => price + input.rate * stock,
                Rule::Multiply => price * input.rate + stock,
            };
            input
                .output
                .set(row, priced + input.perks.bonus * input.prices.len());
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
                input.output.set(id.row, least + input.perks.bonus);
            }
        }
    }

    #[derive(CubeType, CubeLaunch, FrameArg)]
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
                perks: PerksLaunch {
                    bonus: 100 * lot as u32,
                    shared: self.shared.buffer_arg(),
                },
                rows: self.lots[lot] as u32,
                rate: 3 + lot as u32,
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

    fn compare<S: Launched<Input = LotInput>>(
        system: S,
        holding: Holding,
        launches: u64,
    ) -> Result<()> {
        let device = device(64)?;
        let looped = Market::new(&device, &LOTS, holding);
        (0..LOTS.len()).for_each(|lot| {
            dispatch(
                &device,
                system.clone(),
                Tiling::items(LOTS[lot]),
                looped.instance(lot),
            );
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
            dispatch(&device, price_lot, Tiling::items(lots[lot]), {
                looped.instance(lot)
            });
            dispatch(&device, total_lot, one_crew(), looped.total(lot));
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

    #[derive(CubeType, CubeLaunch, FrameArg)]
    struct Row {
        first: Words,
        second: Words,
        third: Words,
        fourth: Words,
        fifth: Words,
        sixth: Words,
    }

    #[cube]
    impl Row {
        fn total(&self, at: u32) -> u32 {
            self.first.get(at)
                + self.second.get(at)
                + self.third.get(at)
                + self.fourth.get(at)
                + self.fifth.get(at)
                + self.sixth.get(at)
        }
    }

    #[derive(CubeType, CubeLaunch, FrameArg)]
    struct CrowdInput {
        rows: u32,
        left: Row,
        middle: Row,
        right: Row,
        back: Row,
        out: Row,
    }

    #[system(threads)]
    fn total_crowd(input: Config<CrowdInput>, members: Members) {
        let mut input = input.value;
        let row = members.item;
        if row < input.rows {
            let total = input.left.total(row)
                + input.middle.total(row)
                + input.right.total(row)
                + input.back.total(row);
            input.out.first.set(row, total + input.out.sixth.get(row));
        }
    }

    const CROWD_ROWS: usize = 5;
    const CROWD_BUFFERS: usize = 30;

    struct Crowd {
        buffers: Vec<CubeTensor>,
    }

    impl Crowd {
        fn new(device: &Device, seed: u32) -> Self {
            Self {
                buffers: (0..CROWD_BUFFERS as u32)
                    .map(|buffer| device.tensor(&[seed + buffer; CROWD_ROWS]))
                    .collect(),
            }
        }

        fn row(&self, row: usize) -> RowLaunch {
            let word = |at: usize| self.buffers[6 * row + at].buffer_arg();
            RowLaunch {
                first: word(0),
                second: word(1),
                third: word(2),
                fourth: word(3),
                fifth: word(4),
                sixth: word(5),
            }
        }

        fn instance(&self) -> Instance {
            Instance::of::<CrowdInput>(
                CROWD_ROWS,
                CrowdInputLaunch {
                    rows: CROWD_ROWS as u32,
                    left: self.row(0),
                    middle: self.row(1),
                    right: self.row(2),
                    back: self.row(3),
                    out: self.row(4),
                },
            )
        }
    }

    #[test]
    fn instances_run_apart_when_their_buffers_do_not_fit_together_on_gpu() -> Result<()> {
        let device = device(64)?;
        let crowd = Crowd::new(&device, 7);
        let links = Chain::on(&device).items(total_crowd).links;
        let batch = Batch {
            instances: (0..3).map(|_| Probed::of(crowd.instance())).collect(),
        };
        device.meter.start(Metering::Launches);
        batch.launch(&device, &links);
        let launches = match device.capabilities.backend {
            Backend::Metal => 3,
            Backend::Wgpu => 1,
        };
        assert_eq!(metered(&device), launches);
        assert_eq!(
            device.read(&crowd.buffers[24])?,
            [24 * 7 + 276 + 7 + 29; CROWD_ROWS]
        );
        Ok(())
    }

    fn add_to(device: &Device, outputs: [&CubeTensor; 2]) {
        let words = device.tensor(&[1, 2, 3, 4]);
        Chain::on(device)
            .items(price_lot)
            .launch(outputs.map(|output| {
                Instance::of::<LotInput>(
                    4,
                    LotInputLaunch {
                        prices: words.buffer_arg(),
                        stock: words.buffer_arg(),
                        output: output.buffer_arg(),
                        perks: PerksLaunch {
                            bonus: 0,
                            shared: words.buffer_arg(),
                        },
                        rows: 4,
                        rate: 1,
                        rule: Rule::Add,
                    },
                )
            }));
    }

    #[derive(CubeType, CubeLaunch, FrameArg)]
    struct SpareInput {
        rows: u32,
        source: Words,
        spare: ComptimeOption<Words>,
        #[cube(comptime)]
        rule: Rule,
    }

    #[system(threads)]
    fn fill_spare(input: Config<SpareInput>, members: Members) {
        let mut input = input.value;
        let row = members.item;
        if row < input.rows {
            let value = input.source.get(row);
            match comptime!(input.rule) {
                Rule::Add => input.source.set(row, value + 1),
                Rule::Multiply => input.spare.as_mut().unwrap().set(row, value),
            }
        }
    }

    #[test]
    fn instances_may_not_write_an_optional_buffer_they_share_on_gpu() -> Result<()> {
        let device = device(64)?;
        let spare = device.tensor(&[0; 4]);
        let sources = [0, 1, 2].map(|seed| device.tensor(&[seed; 4]));
        let instance = |source: &CubeTensor, spare: Option<&CubeTensor>| {
            Instance::of::<SpareInput>(
                4,
                SpareInputLaunch {
                    rows: 4,
                    source: source.buffer_arg(),
                    rule: spare.map_or(Rule::Add, |_| Rule::Multiply),
                    spare: spare.map(AsBufferArg::buffer_arg).into(),
                },
            )
        };
        let spares = [(); 2].map(|()| device.tensor(&[5; 4]));
        Chain::on(&device).items(fill_spare).launch([
            instance(&sources[0], None),
            instance(&sources[1], Some(&spares[0])),
            instance(&sources[2], Some(&spares[1])),
        ]);
        assert_eq!(device.read(&sources[0])?, [1; 4]);
        assert_eq!(device.read(&spares[0])?, [1; 4]);
        assert_eq!(device.read(&spares[1])?, [2; 4]);
        let strip = device.tensor(&[3; 8]);
        Chain::on(&device).items(fill_spare).launch([
            instance(&sources[0], None),
            instance(&word_slice(&strip, 0, 4), Some(&spare)),
            instance(&word_slice(&strip, 4, 4), Some(&spare)),
        ]);
        assert!(device.read(&spare).is_err());
        Ok(())
    }

    #[test]
    fn instances_may_read_but_not_write_a_buffer_they_share_on_gpu() -> Result<()> {
        let device = device(64)?;
        let output = device.tensor(&[0; 8]);
        let halves = [0, 4].map(|start| word_slice(&output, start, 4));
        add_to(&device, halves.each_ref());
        assert_eq!(device.read(&output)?, [7, 10, 13, 16, 7, 10, 13, 16]);
        add_to(&device, [&halves[0], &halves[0]]);
        let refused = device.read(&output).expect_err("a shared output");
        assert!(
            format!("{refused:?}").contains("write a buffer that other instances use"),
            "{refused:?}"
        );
        Ok(())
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
