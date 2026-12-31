use cubecl::{
    ir::{
        AddressSpace,
        debug::leaf_line,
        dialect::memory::{LoadOp, StoreOp},
        pliron::location::Location,
        prelude::{Context, Op, Operation, OperationPtrExt, Ptr, Typed},
        types::PointerType,
    },
    prelude::*,
};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SourceWork {
    pub operations: usize,
    pub global_loads: usize,
    pub global_stores: usize,
    pub blocks: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RuleSource {
    pub name: &'static str,
    pub definition: &'static str,
    pub lines: BTreeMap<String, SourceWork>,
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
                .chain(cubecl_opt::passes::simple_cse::SimpleCSEPass::counts())
                .collect(),
            false => BTreeMap::new(),
        }
    }

    fn position(ctx: &Context, loc: &Location) -> Option<String> {
        let (path, line) = leaf_line(ctx, loc)?;
        Some(format!("{}:{line}", path.display()))
    }

    pub(super) fn trace(scope: &Scope, spec: &super::SystemSpec) -> Self {
        let mut summary = Self {
            name: spec.name,
            definition: spec.location,
            lines: BTreeMap::new(),
        };
        summary.record(scope.ctx(), scope.state().entry_func.get_operation());
        summary
    }

    fn record(&mut self, ctx: &Context, op: Ptr<Operation>) {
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
        for child in operation
            .regions()
            .flat_map(|region| region.iter(ctx))
            .flat_map(|block| block.iter(ctx))
        {
            self.record(ctx, child);
        }
    }
}
