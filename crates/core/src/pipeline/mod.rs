mod plan;

pub use plan::{CompiledPipeline, StreamDeclaration};

use crate::{
    operator::{Allocation, FillMode, Posting, Scatter, compact, sort},
    stream::{Counts, FieldMarker, FieldSpan, Granted, Record, StreamStore},
    system::{Extent, StreamBinding, StreamBindings, System, SystemInstance, SystemSpec, Touch},
    table::{ColumnId, ColumnMarker, KeyCount, TableName},
    world::{TableStore, World},
};
use bad_econ_compute::Device;
use std::marker::PhantomData;

type Compact = fn(&Device, &Counts, &StreamStore, &StreamStore);
type Sort = fn(&Device, &Counts, &StreamStore, &StreamStore, FieldSpan, u32);
type Allocate = fn(&Allocation, &Device, &Counts, &TableStore, &StreamStore, &StreamStore);
type Instantiate = Box<dyn Fn(&World, StreamBindings) -> SystemInstance + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamIndex(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyWidth {
    Bits(u32),
    Rows(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamCapacity {
    Rows { table: &'static str, keys: KeyCount },
    Like(StreamIndex),
}

pub(crate) struct Emission {
    pub raw: StreamIndex,
    pub dense: StreamIndex,
    pub compact: Compact,
}

pub(crate) struct SystemStep {
    pub spec: SystemSpec,
    pub instantiate: Instantiate,
    pub input: Option<StreamIndex>,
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
    Repeat {
        rounds: u32,
        input: StreamIndex,
        output: StreamIndex,
        carry: Compact,
        body: Vec<PipelineStep>,
    },
}

pub struct Pipeline<R> {
    streams: Vec<StreamDeclaration>,
    steps: Vec<PipelineStep>,
    touched: Vec<ColumnId>,
    current: StreamIndex,
    record: PhantomData<R>,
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
        C: ColumnMarker<Value = crate::Ticks>,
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
        Q: FieldMarker<Record = R, Value = crate::Ticks>,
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
        let raw = self.declare::<Q>(capacity);
        let dense = self.declare::<Q>(StreamCapacity::Like(raw));
        self.steps.push(PipelineStep::System(SystemStep {
            spec,
            instantiate: Box::new(move |world, streams| {
                world.instance_over(system.clone(), streams)
            }),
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
        self.steps.push(PipelineStep::System(SystemStep {
            spec,
            instantiate: Box::new(move |world, streams| {
                world.instance_over(system.clone(), streams)
            }),
            input: Some(self.current),
            emission: None,
        }));
        self
    }

    fn sorted(mut self, field: FieldSpan, width: KeyWidth) -> Self {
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
                value: FieldSpan {
                    start: R::WORDS as u32,
                    words: <crate::Ticks as crate::table::Column>::WORDS as u32,
                },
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
        V: FieldMarker<Value = crate::Ticks>,
        C: ColumnMarker<Value = crate::Ticks>,
    {
        let mut sorted = self.sorted(
            FieldSpan::of::<T>(),
            KeyWidth::Rows(<C::Table as TableName>::NAME),
        );
        sorted.steps.push(PipelineStep::Scatter {
            input: sorted.current,
            scatter: Scatter {
                target: FieldSpan::of::<T>(),
                value: FieldSpan::of::<V>(),
                column: C::ID,
                posting,
            },
        });
        sorted.touched.push(C::ID);
        sorted
    }

    pub fn repeat(mut self, rounds: u32, body: impl FnOnce(Self) -> Self) -> Self {
        let input = self.current;
        let before = std::mem::take(&mut self.steps);
        let mut repeated = body(self);
        let output = repeated.current;
        let body = std::mem::replace(&mut repeated.steps, before);
        repeated.steps.push(PipelineStep::Repeat {
            rounds,
            input,
            output,
            carry: copied::<R>,
            body,
        });
        repeated
    }

    pub fn touches(&self) -> PipelineAccess {
        let mut access = PipelineAccess {
            reads: Vec::new(),
            writes: self.touched.clone(),
        };
        gather(&self.steps, &mut access);
        access
    }

    pub(crate) fn finish(self) -> CompiledPipeline {
        CompiledPipeline::new(self.streams, self.steps, self.current)
    }
}

#[derive(Clone, Debug, Default)]
pub struct PipelineAccess {
    pub reads: Vec<ColumnId>,
    pub writes: Vec<ColumnId>,
}

fn gather(steps: &[PipelineStep], access: &mut PipelineAccess) {
    let columns = |touches: &[Touch]| touches.iter().map(|touch| touch.column).collect::<Vec<_>>();
    steps.iter().for_each(|step| match step {
        PipelineStep::System(system) => {
            access.reads.extend(columns(&system.spec.observed()));
            access.writes.extend(columns(&system.spec.writes));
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
    }
}
