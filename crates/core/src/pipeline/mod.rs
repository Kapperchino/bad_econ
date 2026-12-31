mod plan;

pub use plan::{CompiledPipeline, StreamDeclaration};

use crate::{
    operator::{
        Allocation, FillMode, Matching, Operator, OperatorRun, Posting, Scatter, compact, sort,
    },
    schedule::StageAccess,
    stream::{Counts, Emitting, FieldMarker, FieldSpan, Granted, Record, StreamStore},
    system::{
        Extent, Reach, StreamBinding, StreamBindings, System, SystemInstance, SystemSpec, Touch,
    },
    table::{Amount, ColumnId, ColumnMarker, KeyCount, TableName},
    world::{TableStore, World},
};
use anyhow::Result;
use bad_econ_compute::Device;
use std::marker::PhantomData;

type Compact = fn(&Device, &Counts, &StreamStore, &StreamStore);
type Sort = fn(&Device, &Counts, &StreamStore, &StreamStore, FieldSpan, u32);
type Allocate = fn(&Allocation, &Device, &Counts, &TableStore, &StreamStore, &StreamStore);
type Operate = Box<dyn Fn(OperatorRun<'_>, &[&StreamStore]) -> Result<()> + Send + Sync>;
pub(crate) type Instantiate = Box<dyn Fn(&World, StreamBindings) -> SystemInstance + Send + Sync>;

pub(crate) fn instantiate(system: impl System) -> Instantiate {
    Box::new(move |world, streams| world.instance_over(system.clone(), streams))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamIndex(pub usize);

impl StreamIndex {
    fn shifted(self, offset: usize) -> Self {
        Self(self.0 + offset)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyWidth {
    Bits(u32),
    Rows(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamCapacity {
    Rows { table: &'static str, keys: KeyCount },
    Like(StreamIndex),
    Sum(StreamIndex, StreamIndex),
}

impl StreamCapacity {
    fn shifted(self, offset: usize) -> Self {
        match self {
            Self::Rows { .. } => self,
            Self::Like(index) => Self::Like(index.shifted(offset)),
            Self::Sum(left, right) => Self::Sum(left.shifted(offset), right.shifted(offset)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Until {
    Rounds,
    Empty,
}

pub(crate) struct Emission {
    pub raw: StreamIndex,
    pub dense: StreamIndex,
    pub compact: Compact,
}

impl Emission {
    fn shifted(self, offset: usize) -> Self {
        Self {
            raw: self.raw.shifted(offset),
            dense: self.dense.shifted(offset),
            compact: self.compact,
        }
    }
}

pub(crate) struct SystemStep {
    pub spec: SystemSpec,
    pub instantiate: Instantiate,
    pub input: Option<StreamIndex>,
    pub looks: Vec<StreamIndex>,
    pub emission: Option<Emission>,
}

pub(crate) enum PipelineStep {
    System(SystemStep),
    Sort {
        input: StreamIndex,
        output: StreamIndex,
        field: FieldSpan,
        width: KeyWidth,
        run: Sort,
    },
    Allocate {
        input: StreamIndex,
        output: StreamIndex,
        allocation: Allocation,
        run: Allocate,
    },
    Scatter {
        input: StreamIndex,
        scatter: Scatter,
    },
    Operate {
        inputs: Vec<StreamIndex>,
        emission: Emission,
        access: StageAccess,
        run: Operate,
    },
    Repeat {
        rounds: u32,
        until: Until,
        input: StreamIndex,
        output: StreamIndex,
        carry: Compact,
        body: Vec<PipelineStep>,
    },
}

impl PipelineStep {
    fn shifted(self, offset: usize) -> Self {
        match self {
            Self::System(step) => Self::System(SystemStep {
                input: step.input.map(|input| input.shifted(offset)),
                looks: step
                    .looks
                    .into_iter()
                    .map(|look| look.shifted(offset))
                    .collect(),
                emission: step.emission.map(|emission| emission.shifted(offset)),
                ..step
            }),
            Self::Sort {
                input,
                output,
                field,
                width,
                run,
            } => Self::Sort {
                input: input.shifted(offset),
                output: output.shifted(offset),
                field,
                width,
                run,
            },
            Self::Allocate {
                input,
                output,
                allocation,
                run,
            } => Self::Allocate {
                input: input.shifted(offset),
                output: output.shifted(offset),
                allocation,
                run,
            },
            Self::Scatter { input, scatter } => Self::Scatter {
                input: input.shifted(offset),
                scatter,
            },
            Self::Operate {
                inputs,
                emission,
                access,
                run,
            } => Self::Operate {
                inputs: inputs
                    .into_iter()
                    .map(|input| input.shifted(offset))
                    .collect(),
                emission: emission.shifted(offset),
                access,
                run,
            },
            Self::Repeat {
                rounds,
                until,
                input,
                output,
                carry,
                body,
            } => Self::Repeat {
                rounds,
                until,
                input: input.shifted(offset),
                output: output.shifted(offset),
                carry,
                body: body.into_iter().map(|step| step.shifted(offset)).collect(),
            },
        }
    }
}

struct Source {
    record: &'static str,
    stream: StreamIndex,
}

pub struct Pipeline<R> {
    streams: Vec<StreamDeclaration>,
    steps: Vec<PipelineStep>,
    touched: Vec<ColumnId>,
    sources: Vec<Source>,
    current: StreamIndex,
    record: PhantomData<R>,
}

pub trait IntoPipeline<R> {
    fn into_pipeline(self) -> Pipeline<R>;
}

impl<R: Record> IntoPipeline<R> for Pipeline<R> {
    fn into_pipeline(self) -> Pipeline<R> {
        self
    }
}

impl<S: Emitting> IntoPipeline<S::Record> for S {
    fn into_pipeline(self) -> Pipeline<S::Record> {
        Pipeline::from(self)
    }
}

pub struct Joined<A, B> {
    pipeline: Pipeline<A>,
    right: StreamIndex,
    record: PhantomData<B>,
}

impl<A: Record, B: Record> Joined<A, B> {
    pub fn through<M: Matching<A, B>>(self, matching: M) -> Pipeline<M::Output> {
        let inputs = [self.pipeline.current, self.right];
        let capacity = StreamCapacity::Sum(inputs[0], inputs[1]);
        let access = matching.access();
        self.pipeline.operating::<M::Output>(
            inputs.to_vec(),
            capacity,
            access,
            Box::new(move |launch, stores| matching.run(launch, stores[0], stores[1])),
        )
    }
}

pub struct Allocating<R: Record> {
    target: FieldSpan,
    quantity: FieldSpan,
    priority: FieldSpan,
    priority_bits: u32,
    capacity: ColumnId,
    mode: FillMode,
    record: PhantomData<R>,
}

impl<R: Record> Allocating<R> {
    pub fn against<T, C>() -> Self
    where
        T: FieldMarker<Record = R>,
        C: ColumnMarker<Value: Amount>,
    {
        Self {
            target: FieldSpan::of::<T>(),
            quantity: FieldSpan::of::<T>(),
            priority: FieldSpan::of::<T>(),
            priority_bits: 0,
            capacity: C::ID,
            mode: FillMode::Partial,
            record: PhantomData,
        }
    }

    pub fn asking<Q>(mut self) -> Self
    where
        Q: FieldMarker<Record = R, Value: Amount>,
    {
        self.quantity = FieldSpan::of::<Q>();
        self
    }

    pub fn order_by<P>(mut self, bits: u32) -> Self
    where
        P: FieldMarker<Record = R, Value = u32>,
    {
        self.priority = FieldSpan::of::<P>();
        self.priority_bits = bits;
        self
    }

    pub fn whole(mut self) -> Self {
        self.mode = FillMode::Whole;
        self
    }
}

fn copied<R: Record>(device: &Device, counts: &Counts, source: &StreamStore, target: &StreamStore) {
    sort::<R>(
        device,
        counts,
        source,
        target,
        FieldSpan { start: 0, words: 1 },
        0,
    );
}

impl<R: Record> Pipeline<R> {
    pub fn from<S: System>(system: S) -> Self {
        let Extent::Rows { table, keys } = system.spec().extent else {
            panic!("a pipeline starts from a system over a table");
        };
        Self {
            streams: Vec::new(),
            steps: Vec::new(),
            touched: Vec::new(),
            sources: Vec::new(),
            current: StreamIndex(0),
            record: PhantomData,
        }
        .emitting::<S, R>(system, None, StreamCapacity::Rows { table, keys })
    }

    fn cast<Q>(self, current: StreamIndex) -> Pipeline<Q> {
        Pipeline {
            streams: self.streams,
            steps: self.steps,
            touched: self.touched,
            sources: self.sources,
            current,
            record: PhantomData,
        }
    }

    fn declare<Q: Record>(&mut self, capacity: StreamCapacity) -> StreamIndex {
        self.streams.push(StreamDeclaration {
            record: Q::NAME,
            record_words: Q::WORDS,
            capacity,
        });
        StreamIndex(self.streams.len() - 1)
    }

    fn looks(&self, spec: &SystemSpec) -> Vec<StreamIndex> {
        spec.looks
            .iter()
            .map(|record| {
                self.sources
                    .iter()
                    .rev()
                    .find(|source| source.record == *record)
                    .map(|source| source.stream)
                    .unwrap_or_else(|| {
                        panic!("{} looks up {record}, which no join kept", spec.name)
                    })
            })
            .collect()
    }

    fn operating<Q: Record>(
        mut self,
        inputs: Vec<StreamIndex>,
        capacity: StreamCapacity,
        access: StageAccess,
        run: Operate,
    ) -> Pipeline<Q> {
        let raw = self.declare::<Q>(capacity);
        let dense = self.declare::<Q>(StreamCapacity::Like(raw));
        self.touched.extend(access.written());
        self.steps.push(PipelineStep::Operate {
            inputs,
            emission: Emission {
                raw,
                dense,
                compact: compact::<Q>,
            },
            access,
            run,
        });
        self.cast(dense)
    }

    pub fn apply<O: Operator<R>>(self, operator: O) -> Pipeline<O::Output> {
        let input = self.current;
        let access = operator.access();
        self.operating::<O::Output>(
            vec![input],
            StreamCapacity::Like(input),
            access,
            Box::new(move |launch, stores| operator.run(launch, stores[0])),
        )
    }

    pub fn join<Q: Record>(mut self, other: Pipeline<Q>) -> Joined<R, Q> {
        let offset = self.streams.len();
        let right = other.current.shifted(offset);
        self.streams
            .extend(other.streams.into_iter().map(|stream| StreamDeclaration {
                capacity: stream.capacity.shifted(offset),
                ..stream
            }));
        self.steps
            .extend(other.steps.into_iter().map(|step| step.shifted(offset)));
        self.touched.extend(other.touched);
        self.sources
            .extend(other.sources.into_iter().map(|source| Source {
                stream: source.stream.shifted(offset),
                ..source
            }));
        self.sources.extend([
            Source {
                record: R::NAME,
                stream: self.current,
            },
            Source {
                record: Q::NAME,
                stream: right,
            },
        ]);
        Joined {
            pipeline: self,
            right,
            record: PhantomData,
        }
    }

    fn emitting<S: System, Q: Record>(
        mut self,
        system: S,
        input: Option<StreamIndex>,
        capacity: StreamCapacity,
    ) -> Pipeline<Q> {
        let spec = system.spec();
        assert_eq!(
            spec.emits,
            [Q::NAME],
            "{} must emit exactly {}",
            spec.name,
            Q::NAME
        );
        let looks = self.looks(&spec);
        let raw = self.declare::<Q>(capacity);
        let dense = self.declare::<Q>(StreamCapacity::Like(raw));
        self.steps.push(PipelineStep::System(SystemStep {
            spec,
            looks,
            instantiate: instantiate(system),
            input,
            emission: Some(Emission {
                raw,
                dense,
                compact: compact::<Q>,
            }),
        }));
        self.cast(dense)
    }

    pub fn then<S: System, Q: Record>(self, system: S) -> Pipeline<Q> {
        self.expect_reader(&system.spec());
        let input = self.current;
        self.emitting::<S, Q>(system, Some(input), StreamCapacity::Like(input))
    }

    fn expect_reader(&self, spec: &SystemSpec) {
        assert_eq!(
            spec.extent,
            Extent::Records { record: R::NAME },
            "{} does not run over {}",
            spec.name,
            R::NAME
        );
    }

    pub fn fill<S: System>(mut self, system: S) -> Self {
        let spec = system.spec();
        self.expect_reader(&spec);
        assert!(spec.emits.is_empty(), "{} emits records", spec.name);
        let looks = self.looks(&spec);
        self.steps.push(PipelineStep::System(SystemStep {
            spec,
            looks,
            instantiate: instantiate(system),
            input: Some(self.current),
            emission: None,
        }));
        self
    }

    fn sorted(mut self, field: FieldSpan, width: KeyWidth) -> Self {
        let ordered = matches!(self.steps.last(), Some(PipelineStep::Sort { field: key, width: bits, output, .. })
            if *key == field && *bits == width && *output == self.current);
        match width {
            KeyWidth::Bits(0) => self,
            _ if ordered => self,
            _ => {
                let input = self.current;
                let output = self.declare::<R>(StreamCapacity::Like(input));
                self.steps.push(PipelineStep::Sort {
                    input,
                    output,
                    field,
                    width,
                    run: sort::<R>,
                });
                self.cast(output)
            }
        }
    }

    pub fn sort_by<F: FieldMarker>(self, width: KeyWidth) -> Self {
        self.sorted(FieldSpan::of::<F>(), width)
    }

    pub fn allocate(self, terms: Allocating<R>) -> Pipeline<Granted<R>> {
        let mut sorted = self
            .sorted(terms.priority, KeyWidth::Bits(terms.priority_bits))
            .sorted(terms.target, KeyWidth::Rows(terms.capacity.table));
        let input = sorted.current;
        let output = sorted.declare::<Granted<R>>(StreamCapacity::Like(input));
        sorted.steps.push(PipelineStep::Allocate {
            input,
            output,
            allocation: Allocation {
                target: terms.target,
                quantity: terms.quantity,
                capacity: terms.capacity,
                mode: terms.mode,
            },
            run: |allocation, device, counts, table, input, output| {
                allocation.run::<R>(device, counts, table, input, output)
            },
        });
        sorted.steps.push(PipelineStep::Scatter {
            input: output,
            scatter: Scatter {
                target: terms.target,
                value: Granted::<R>::GRANT,
                column: terms.capacity,
                posting: Posting::Debit,
            },
        });
        sorted.touched.push(terms.capacity);
        sorted.cast(output)
    }

    pub fn scatter<T, V, C>(self, posting: Posting) -> Self
    where
        T: FieldMarker,
        V: FieldMarker<Value: Amount>,
        C: ColumnMarker<Value: Amount>,
    {
        let mut posted = match posting {
            Posting::Credit | Posting::Debit => self.sorted(
                FieldSpan::of::<T>(),
                KeyWidth::Rows(<C::Table as TableName>::NAME),
            ),
            Posting::Lowest | Posting::Highest => self,
        };
        posted.steps.push(PipelineStep::Scatter {
            input: posted.current,
            scatter: Scatter {
                target: FieldSpan::of::<T>(),
                value: FieldSpan::of::<V>(),
                column: C::ID,
                posting,
            },
        });
        posted.touched.push(C::ID);
        posted
    }

    pub fn repeat(self, rounds: u32, body: impl FnOnce(Self) -> Self) -> Self {
        self.repeating(rounds, Until::Rounds, body)
    }

    pub fn repeat_until_empty(self, limit: u32, body: impl FnOnce(Self) -> Self) -> Self {
        self.repeating(limit, Until::Empty, body)
    }

    fn repeating(mut self, rounds: u32, until: Until, body: impl FnOnce(Self) -> Self) -> Self {
        let input = self.current;
        let before = std::mem::take(&mut self.steps);
        let mut repeated = body(self);
        let output = repeated.current;
        let body = std::mem::replace(&mut repeated.steps, before);
        repeated.steps.push(PipelineStep::Repeat {
            rounds,
            until,
            input,
            output,
            carry: copied::<R>,
            body,
        });
        repeated
    }

    pub(crate) fn access(&self) -> StageAccess {
        let mut access = StageAccess::default();
        access
            .writes
            .extend(self.touched.iter().copied().map(anywhere));
        gather(&self.steps, &mut access);
        access
    }

    pub fn finish(self) -> CompiledPipeline {
        CompiledPipeline::new(self.streams, self.steps, self.current)
    }
}

fn anywhere(column: ColumnId) -> Touch {
    Touch {
        column,
        reach: Reach::Any,
    }
}

fn gather(steps: &[PipelineStep], access: &mut StageAccess) {
    steps.iter().for_each(|step| match step {
        PipelineStep::System(system) => {
            let reads = system.spec.observed();
            let writes = &system.spec.writes;
            access
                .reads
                .extend(reads.iter().map(|touch| anywhere(touch.column)));
            access
                .writes
                .extend(writes.iter().map(|touch| anywhere(touch.column)));
            access.resources.extend(&system.spec.resources);
            access.faults.extend(&system.spec.faults);
            access.scope = access.scope.max(system.spec.scope);
        }
        PipelineStep::Operate {
            access: operated, ..
        } => {
            access.reads.extend(&operated.reads);
            access.resources.extend(&operated.resources);
            access.scope = access.scope.max(operated.scope);
        }
        PipelineStep::Repeat { body, .. } => gather(body, access),
        PipelineStep::Sort { .. }
        | PipelineStep::Allocate { .. }
        | PipelineStep::Scatter { .. } => {}
    });
}

fn bindings(
    step: &SystemStep,
    stores: &[StreamStore],
    declarations: &[StreamDeclaration],
) -> StreamBindings {
    let binding = |index: StreamIndex| StreamBinding {
        record: declarations[index.0].record,
        label: stores[index.0].label.clone(),
    };
    StreamBindings {
        input: step.input.map(binding),
        emitted: step
            .emission
            .iter()
            .map(|emission| binding(emission.raw))
            .collect(),
        looked: step.looks.iter().copied().map(binding).collect(),
    }
}
