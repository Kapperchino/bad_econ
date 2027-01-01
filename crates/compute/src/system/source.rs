use cubecl::{
    ir::{
        AddressSpace,
        debug::leaf_line,
        dialect::memory::{DeclareVariableOp, LoadOp, StoreOp},
        interfaces::TypedExt,
        pliron::builtin::ops::ConstantOp,
        pliron::location::Location,
        prelude::{Context, Op, Operation, OperationPtrExt, Ptr, Typed, Value},
        types::{ArrayType, PointerType},
    },
    prelude::*,
};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SourceWork {
    pub operations: usize,
    pub global_loads: usize,
    pub global_stores: usize,
    pub blocks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct FunctionInfo {
    pub name: &'static str,
    pub result: &'static str,
    pub blocks: usize,
    pub definitions: usize,
    pub merges: usize,
    pub uses: usize,
    pub peak_live: usize,
    pub peak_words: usize,
    pub optimizations: &'static [&'static str],
    pub escapes: usize,
    pub aliases: usize,
    pub calls: &'static [&'static str],
    pub resolved: &'static [&'static str],
    pub conflicts: &'static [&'static str],
    pub ranges: &'static [&'static str],
    pub effects: &'static [&'static str],
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    pub collections: &'static [&'static str],
    pub boundaries: &'static [&'static str],
}

impl FunctionInfo {
    pub(super) fn expanded(mut self) -> Self {
        if let Some((module, function)) = self.name.rsplit_once("::")
            && module.rsplit("::").next() == Some(function)
        {
            self.name = module;
        }
        self
    }

    pub fn requires_turn(&self) -> bool {
        self.effects.iter().any(|effect| {
            matches!(
                *effect,
                "random" | "clock" | "transaction" | "event" | "lifecycle"
            )
        })
    }
}

impl std::fmt::Display for FunctionInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} -> {}, {} blocks, {} SSA values, {} merges, {} uses, {} peak live, {} estimated live words, {} escaping, {} possible aliases",
            self.name,
            self.result,
            self.blocks,
            self.definitions,
            self.merges,
            self.uses,
            self.peak_live,
            self.peak_words,
            self.escapes,
            self.aliases
        )?;
        for (label, items) in [
            ("optimizations", self.optimizations),
            ("effects", self.effects),
            ("calls", self.calls),
            ("resolved", self.resolved),
            ("possible aliases", self.conflicts),
            ("bounds", self.ranges),
            ("reads", self.inputs),
            ("writes", self.outputs),
            ("collections", self.collections),
            ("conservative", self.boundaries),
        ] {
            if !items.is_empty() {
                write!(f, ", {label} [{}]", items.join(", "))?;
            }
        }
        Ok(())
    }
}

pub(super) fn local_array_words(ctx: &Context, op: Ptr<Operation>) -> usize {
    match op.is_op::<DeclareVariableOp>(ctx) {
        true => op
            .result(ctx)
            .get_type(ctx)
            .deref(ctx)
            .downcast_ref::<PointerType>()
            .filter(|pointer| {
                pointer.address_space == AddressSpace::Local
                    && pointer.inner.deref(ctx).is::<ArrayType>()
            })
            .and_then(|pointer| pointer.inner.try_size(ctx))
            .unwrap_or_default()
            .div_ceil(4),
        false => 0,
    }
}

struct LiveValue {
    remaining: usize,
    words: usize,
}

#[derive(Default)]
struct LiveWords {
    values: HashMap<Value, LiveValue>,
    current: usize,
}

impl LiveWords {
    fn consume(&mut self, operand: Value) {
        match self.values.get_mut(&operand) {
            Some(value) if value.remaining == 1 => {
                self.current -= value.words;
                self.values.remove(&operand);
            }
            Some(value) => value.remaining -= 1,
            None => (),
        }
    }

    fn define(&mut self, ctx: &Context, result: Value) {
        let remaining = result.num_uses(ctx);
        if remaining > 0
            && !result.get_type(ctx).deref(ctx).is::<PointerType>()
            && let Some(bytes) = result.try_size(ctx)
        {
            let words = bytes.div_ceil(4);
            self.current += words;
            self.values.insert(result, LiveValue { remaining, words });
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RuleSource {
    pub name: &'static str,
    pub definition: &'static str,
    pub lines: BTreeMap<String, SourceWork>,
    pub local_array_words: usize,
    pub peak_value_words: usize,
    pub peak_location: Option<String>,
    pub live_origins: BTreeMap<String, usize>,
    pub functions: Vec<FunctionInfo>,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
}

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl RuleSource {
    pub fn enable() {
        ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub(super) fn enabled() -> bool {
        ENABLED.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn compiler_counts() -> BTreeMap<&'static str, usize> {
        match Self::enabled() {
            true => cubecl_opt::passes::unsigned::Unsigned::counts()
                .into_iter()
                .chain(cubecl_opt::passes::ranges::RangePass::counts())
                .chain(cubecl_opt::passes::private::PrivateStorage::counts())
                .chain(cubecl_opt::passes::simple_cse::SimpleCSEPass::counts())
                .chain(cubecl_opt::passes::simple_cse::StructuredMotion::counts())
                .collect(),
            false => BTreeMap::new(),
        }
    }

    fn position(ctx: &Context, loc: &Location) -> Option<String> {
        let (path, line) = leaf_line(ctx, loc)?;
        Some(format!("{}:{line}", path.display()))
    }

    pub(super) fn trace(
        scope: &Scope,
        spec: &super::SystemSpec,
        functions: &[FunctionInfo],
    ) -> Self {
        let mut summary = Self {
            name: spec.name,
            definition: spec.location,
            lines: BTreeMap::new(),
            local_array_words: 0,
            peak_value_words: 0,
            peak_location: None,
            live_origins: BTreeMap::new(),
            functions: functions.to_vec(),
            reads: Vec::new(),
            writes: Vec::new(),
        };
        summary.record(
            scope.ctx(),
            scope.state().entry_func.get_operation(),
            &mut LiveWords::default(),
        );
        summary
    }

    fn record(&mut self, ctx: &Context, op: Ptr<Operation>, live: &mut LiveWords) {
        let operation = op.deref(ctx);
        let key =
            Self::position(ctx, operation.loc()).unwrap_or_else(|| self.definition.to_owned());
        let counts = self.lines.entry(key).or_default();
        counts.operations += 1;
        counts.blocks += operation.num_regions();
        let load = op.is_op::<LoadOp>(ctx);
        let store = op.is_op::<StoreOp>(ctx);
        if (load || store)
            && operation
                .get_operand(0)
                .get_type(ctx)
                .deref(ctx)
                .downcast_ref::<PointerType>()
                .is_some_and(|p| matches!(p.address_space, AddressSpace::Global(_)))
        {
            counts.global_loads += usize::from(load);
            counts.global_stores += usize::from(store);
        }
        self.local_array_words += local_array_words(ctx, op);
        operation
            .operands()
            .for_each(|operand| live.consume(operand));
        for child in operation
            .regions()
            .flat_map(|region| region.iter(ctx))
            .flat_map(|block| block.iter(ctx))
        {
            self.record(ctx, child, live);
        }
        if !op.is_op::<ConstantOp>(ctx) {
            operation
                .results()
                .for_each(|result| live.define(ctx, result));
        }
        if live.current > self.peak_value_words {
            self.peak_value_words = live.current;
            self.peak_location = Self::position(ctx, operation.loc());
            self.live_origins.clear();
            for (result, value) in &live.values {
                let origin = Self::position(ctx, &result.loc(ctx))
                    .unwrap_or_else(|| self.definition.to_owned());
                *self.live_origins.entry(origin).or_default() += value.words;
            }
        }
    }
}
