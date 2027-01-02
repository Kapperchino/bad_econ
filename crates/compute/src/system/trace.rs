use super::{
    Access, AccessScope, Arguments, ColumnId, ConfigId, FaultId, Glimpse, Grasp, LaneMode, Place,
    Reach, SpecKey, StandIn, Standpoint, StreamBindings, System, SystemParam, SystemSpec, Touch,
    Unit, View,
    argument::{digest, scratch_settings},
    declared::{Edit, watching},
    program::thread_members,
};
use crate::memo::Memo;
use cubecl::{
    ir::{
        dialect::{branch::RangeLoopOp, general::ReadBuiltinOp},
        interfaces::Synchronizes,
        pliron::builtin::attributes::IntegerAttr,
        prelude::{Context, Op, Operation, OperationPtrExt, Ptr, const_operand},
    },
    prelude::*,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{Hash, Hasher},
};

const TRACE_WIDTH: u32 = 64;

#[derive(Clone, Debug)]
pub enum StandIns {
    Known(Vec<StandIn>),
    Awaited {
        known: Vec<StandIn>,
        supplied: Vec<ConfigId>,
    },
    Unknown,
}

fn merged(mut known: Vec<StandIn>, more: Vec<StandIn>) -> Vec<StandIn> {
    more.into_iter().for_each(|stand_in| {
        if known.iter().all(|held| held.key() != stand_in.key()) {
            known.push(stand_in);
        }
    });
    known
}

fn united(mut supplied: Vec<ConfigId>, more: Vec<ConfigId>) -> Vec<ConfigId> {
    supplied.extend(more);
    supplied.sort_unstable();
    supplied.dedup();
    supplied
}

enum Resolution {
    Traceable(Vec<StandIn>),
    Untraceable(Tracing),
}

impl StandIns {
    pub fn supplied(config: ConfigId) -> Self {
        Self::Awaited {
            known: Vec::new(),
            supplied: vec![config],
        }
    }

    pub fn awaited(known: Vec<StandIn>) -> Self {
        Self::Awaited {
            known,
            supplied: Vec::new(),
        }
    }

    pub fn joined(self, other: Self) -> Self {
        match (self, other) {
            (Self::Known(known), Self::Known(more)) => Self::Known(merged(known, more)),
            (Self::Known(more), Self::Awaited { known, supplied })
            | (Self::Awaited { known, supplied }, Self::Known(more)) => Self::Awaited {
                known: merged(known, more),
                supplied,
            },
            (
                Self::Awaited { known, supplied },
                Self::Awaited {
                    known: more,
                    supplied: also,
                },
            ) => Self::Awaited {
                known: merged(known, more),
                supplied: united(supplied, also),
            },
            _ => Self::Unknown,
        }
    }

    fn resolved(self, standings: &Standings) -> Resolution {
        match (self, standings) {
            (Self::Known(known), _) => Resolution::Traceable(known),
            (Self::Unknown, _) => Resolution::Untraceable(Tracing::Untraced),
            (Self::Awaited { supplied, .. }, Standings::Withheld) => {
                Resolution::Untraceable(Tracing::Awaiting(supplied))
            }
            (Self::Awaited { known, supplied }, Standings::Given(given)) => {
                let found = supplied
                    .iter()
                    .map(|config| given.stand_ins.get(config).cloned())
                    .collect::<Option<Vec<_>>>();
                match found {
                    Some(found) => Resolution::Traceable([known, found].concat()),
                    None => Resolution::Untraceable(Tracing::Awaiting(supplied)),
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Standings {
    #[default]
    Withheld,
    Given(Given),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Given {
    stand_ins: BTreeMap<ConfigId, StandIn>,
    digest: u64,
}

impl Hash for Given {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.digest.hash(state);
    }
}

impl Standings {
    pub fn given(stand_ins: BTreeMap<ConfigId, StandIn>) -> Self {
        Self::Given(Given {
            digest: digest(&stand_ins),
            stand_ins,
        })
    }

    pub fn digest(&self) -> u64 {
        digest(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleTrace {
    pub derived: Option<&'static str>,
    pub paths: BTreeMap<ColumnId, Vec<ColumnId>>,
    pub conditional: Vec<ColumnId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tracing {
    Listed,
    Traced {
        model: Option<std::sync::Arc<super::row::Program>>,
        addresses: Vec<ColumnId>,
        rule: Option<RuleTrace>,
        source: Option<std::sync::Arc<super::RuleSource>>,
        row_ops: Option<usize>,
        private_words: usize,
    },
    Untraced,
    Awaiting(Vec<ConfigId>),
}

impl Tracing {
    pub fn model(&self) -> Option<&super::row::Program> {
        match self {
            Self::Traced { model, .. } => model.as_deref(),
            _ => None,
        }
    }

    pub fn source(&self) -> Option<&std::sync::Arc<super::RuleSource>> {
        match self {
            Self::Traced { source, .. } => source.as_ref(),
            _ => None,
        }
    }

    pub fn rule(&self) -> Option<&RuleTrace> {
        match self {
            Self::Traced { rule, .. } => rule.as_ref(),
            _ => None,
        }
    }

    pub fn private_words(&self) -> usize {
        match self {
            Self::Traced { private_words, .. } => *private_words,
            _ => 0,
        }
    }

    pub fn row_ops(&self) -> Option<usize> {
        match self {
            Self::Traced { row_ops, .. } => *row_ops,
            _ => None,
        }
    }
}

pub struct Exposure {
    stand_ins: StandIns,
    opened: Vec<&'static str>,
    loose: Vec<&'static str>,
    untraced: AccessScope,
}

impl Exposure {
    pub fn of<P: SystemParam>(grasp: Grasp) -> Self {
        let untraced = |view: View| view.untraced(grasp);
        let opened = P::opened();
        Self {
            stand_ins: P::stand_ins(),
            loose: P::loose(&untraced),
            untraced: match opened.is_empty() {
                true => AccessScope::Listed,
                false => P::scope(&untraced),
            },
            opened,
        }
    }
}

#[derive(Default)]
struct Instructions {
    count: usize,
    positioned: usize,
    private_words: usize,
}

impl Instructions {
    fn of(scope: &Scope) -> Self {
        let mut instructions = Self::default();
        instructions.visit(scope.ctx(), scope.state().entry_func.get_operation(), 1);
        instructions
    }

    fn iterations(ctx: &Context, op: Ptr<Operation>) -> Option<usize> {
        op.as_op::<RangeLoopOp>(ctx)?;
        let bound = |index| {
            let value = const_operand::<IntegerAttr>(ctx, op, index)?.value();
            usize::try_from(value.to_i128()).ok()
        };
        let start = bound(0)?;
        let end = bound(1)?;
        let step = std::num::NonZeroUsize::new(bound(2)?)?;
        Some(end.saturating_sub(start).div_ceil(step.get()))
    }

    fn visit(&mut self, ctx: &Context, op: Ptr<Operation>, executions: usize) {
        self.count = self.count.saturating_add(executions);
        self.private_words += super::source::local_array_words(ctx, op);
        self.positioned +=
            usize::from(op.is_op::<ReadBuiltinOp>(ctx) || op.impls::<dyn Synchronizes>(ctx));
        if op.deref(ctx).num_regions() > 0 {
            let repeats = Self::iterations(ctx, op).unwrap_or(1);
            let nested = executions.saturating_mul(repeats);
            op.deref(ctx)
                .regions()
                .flat_map(|region| region.iter(ctx))
                .flat_map(|block| block.iter(ctx))
                .for_each(|child| self.visit(ctx, child, nested));
        }
    }

    fn since(&self, setup: Self) -> Option<usize> {
        (self.positioned == setup.positioned).then_some(self.count.saturating_sub(setup.count))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Delegation {
    #[default]
    Explicit,
    Candidate,
    Cooperative,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    model: Option<std::sync::Arc<super::row::Program>>,
    functions: Vec<super::FunctionInfo>,
    source: Option<std::sync::Arc<super::RuleSource>>,
    pub(super) edits: Vec<Edit>,
    pub(super) delegation: Delegation,
    pub(super) dense: BTreeSet<ColumnId>,
    paths: BTreeMap<ColumnId, Option<Vec<ColumnId>>>,
    row_ops: Option<usize>,
    private_words: usize,
    glimpses: Vec<Glimpse>,
    addresses: Vec<ColumnId>,
    faults: Vec<FaultId>,
}

impl Trace {
    pub(super) fn record(&mut self, info: super::FunctionInfo) {
        if !self.functions.contains(&info) {
            self.functions.push(info);
        }
    }

    pub(super) fn new() -> Self {
        Self {
            row_ops: Some(0),
            ..Self::default()
        }
    }

    pub(super) fn uses_members(&mut self) {
        self.row_ops = None;
    }

    pub(super) fn address(&mut self, column: ColumnId) {
        if !self.addresses.contains(&column) {
            self.addresses.push(column);
        }
    }

    pub(super) fn route(&mut self, column: ColumnId, path: Option<Vec<ColumnId>>) {
        self.paths
            .entry(column)
            .and_modify(|known| {
                if *known != path {
                    *known = None;
                }
            })
            .or_insert(path);
    }

    pub(super) fn saw(&mut self, glimpse: Glimpse) {
        self.route(glimpse.column, None);
        self.saw_row(glimpse);
    }

    pub(super) fn saw_row(&mut self, glimpse: Glimpse) {
        if !self.glimpses.contains(&glimpse) {
            self.glimpses.push(glimpse);
        }
    }

    pub(super) fn raises(&mut self, fault: FaultId) {
        if !self.faults.contains(&fault) {
            self.faults.push(fault);
        }
    }

    fn model<S: System>(declared: &SystemSpec) -> Option<Self> {
        let table = declared.rule_table()?;
        (!super::RuleSource::enabled()
            && declared.scope == AccessScope::Listed
            && declared.writes.is_empty()
            && declared.spare.tables.is_empty()
            && declared.spare.configs.is_empty())
        .then_some(())?;
        let program = S::row_program()?;
        let mut trace = Self::new();
        for (access, cells) in [
            (Access::Read, &program.reads),
            (Access::Write, &program.writes),
        ] {
            for cell in cells {
                let column = ColumnId {
                    table: cell.table(table),
                    name: cell.name,
                };
                let link = cell.reference();
                let standpoint = match link {
                    Some(_) => Standpoint::Viewed,
                    None => Standpoint::Own,
                };
                trace.route(
                    column,
                    Some(
                        link.into_iter()
                            .map(|field| ColumnId {
                                table,
                                name: field.name,
                            })
                            .collect(),
                    ),
                );
                trace.saw_row(Glimpse {
                    access,
                    column,
                    standpoint,
                });
            }
        }
        trace
            .dense
            .extend(program.dense.iter().map(|cell| ColumnId {
                table,
                name: cell.name,
            }));
        trace.functions.clone_from(&declared.functions);
        trace.row_ops = Some(program.nodes.len() + program.results.len());
        trace.model = Some(std::sync::Arc::new(program));
        Some(trace)
    }

    fn of<S: System>(system: &S, declared: &SystemSpec, stand_ins: &[StandIn]) -> Self {
        let lasting = stand_ins
            .iter()
            .filter(|stand_in| !declared.spare.tables.contains(&stand_in.label()))
            .cloned()
            .collect::<Vec<_>>();
        let whole = Self::under(system, declared, stand_ins);
        let mut trace = match lasting.len() < stand_ins.len() {
            true => whole.joined(Self::under(system, declared, &lasting)),
            false => whole,
        };
        if let Some(mut source) = trace.source.take() {
            let report = std::sync::Arc::make_mut(&mut source);
            report.functions.clone_from(&trace.functions);
            let columns = |touches: Vec<Touch>| {
                touches
                    .into_iter()
                    .map(|t| t.column.to_string())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect()
            };
            report.reads = columns([trace.consulted(), declared.observed()].concat());
            report.writes = columns(
                [
                    trace.touches(trace.seen(Access::Write)),
                    declared.writes.clone(),
                ]
                .concat(),
            );
            trace.source = Some(source);
        }
        trace
    }

    fn joined(mut self, other: Self) -> Self {
        for info in other.functions {
            self.record(info);
        }
        self.delegation = self.delegation.max(other.delegation);
        self.edits.extend(other.edits);
        self.dense.extend(other.dense);
        for (column, path) in other.paths {
            self.route(column, path);
        }
        self.private_words = self.private_words.max(other.private_words);
        self.row_ops = self.row_ops.zip(other.row_ops).map(|(a, b)| a.max(b));
        other
            .glimpses
            .into_iter()
            .for_each(|glimpse| self.saw_row(glimpse));
        other
            .addresses
            .into_iter()
            .for_each(|column| self.address(column));
        other
            .faults
            .into_iter()
            .for_each(|fault| self.raises(fault));
        self
    }

    fn under<S: System>(system: &S, declared: &SystemSpec, stand_ins: &[StandIn]) -> Self {
        let settings = match super::RuleSource::enabled() {
            true => scratch_settings().debug_info(cubecl::ir::settings::DebugInfo::LineTables),
            false => scratch_settings(),
        };
        let mut builder = KernelBuilder::new(settings);
        let arguments = Arguments::standing(stand_ins, &mut builder);
        let scope = &builder.scope;
        let members = thread_members::expand(scope, TRACE_WIDTH);
        let mut place = Place::__expand_of(scope, &members, declared.lanes.under(LaneMode::Single));
        if declared.lanes == super::Lanes::Single {
            place.row = thread_members::expand(scope, TRACE_WIDTH).item;
        }
        let unit = Unit {
            scope,
            arguments: &arguments,
            streams: &StreamBindings::named(declared),
            place,
            lane_mode: LaneMode::Shared,
            spec: declared,
        };
        let table = S::RULE_INPUT.and_then(|_| declared.rule_table());
        let measurable =
            table.is_some() && S::RULE_INPUT.is_some_and(|known| stand_ins.iter().all(known));
        let setup = (S::MEASURE_ROW_WORK || measurable).then(|| Instructions::of(scope));
        let mut trace = watching(scope, table, unit.place.row, || system.expand(&unit));
        for function in &declared.functions {
            trace.record(*function);
        }
        trace.source = super::RuleSource::enabled().then(|| {
            std::sync::Arc::new(super::RuleSource::trace(scope, declared, &trace.functions))
        });
        trace.row_ops = trace.row_ops.and(setup).and_then(|setup| {
            let body = Instructions::of(scope);
            trace.private_words = body.private_words.saturating_sub(setup.private_words);
            body.since(setup)
        });
        trace
    }

    fn seen(&self, access: Access) -> impl Iterator<Item = &Glimpse> + Clone {
        self.glimpses
            .iter()
            .filter(move |glimpse| glimpse.access == access)
    }

    fn touches<'a>(&self, glimpses: impl Iterator<Item = &'a Glimpse>) -> Vec<Touch> {
        glimpses.fold(Vec::<Touch>::new(), |mut touches, glimpse| {
            let reach = match glimpse.standpoint {
                Standpoint::Own => Reach::Own,
                Standpoint::WholeRow
                | Standpoint::Claimed
                | Standpoint::Live
                | Standpoint::Viewed => Reach::Any,
            };
            match touches
                .iter_mut()
                .find(|touch| touch.column == glimpse.column)
            {
                Some(touch) => touch.reach = touch.reach.widened(reach),
                None => touches.push(Touch {
                    column: glimpse.column,
                    reach,
                }),
            }
            touches
        })
    }

    fn writes(&self, column: ColumnId) -> bool {
        self.seen(Access::Write)
            .any(|glimpse| glimpse.column == column)
    }

    fn consulted(&self) -> Vec<Touch> {
        self.touches(
            self.seen(Access::Read)
                .filter(|glimpse| !glimpse.standpoint.holds() || !self.writes(glimpse.column)),
        )
    }

    fn contested(&self) -> Vec<ColumnId> {
        self.seen(Access::Read)
            .filter(|glimpse| {
                glimpse.standpoint == Standpoint::Viewed && self.writes(glimpse.column)
            })
            .map(|glimpse| glimpse.column)
            .collect()
    }

    fn rule<S: System>(&self, declared: &SystemSpec, inputs: &[StandIn]) -> Option<RuleTrace> {
        let known = S::RULE_INPUT?;
        let table = declared.rule_table()?;
        (declared.scope == AccessScope::Listed
            && declared.writes.is_empty()
            && declared.spare.tables.is_empty()
            && declared.spare.configs.is_empty()
            && declared.gifts.is_empty()
            && declared.journals.is_empty())
        .then_some(())?;
        let local = |column: ColumnId| {
            column.table == table
                && matches!(self.paths.get(&column), Some(Some(path)) if path.is_empty())
        };
        let writes = self.seen(Access::Write);
        let independent = writes.clone().next().is_some()
            && writes
                .clone()
                .all(|write| write.standpoint == Standpoint::Own && local(write.column))
            && self
                .seen(Access::Read)
                .all(|read| !self.writes(read.column))
            && declared
                .observed()
                .iter()
                .all(|read| !self.writes(read.column));
        let aligned = declared.visits_all_rows().is_some();
        let partitioned = declared.key_writes == super::KeyWrites::Partitioned
            && declared.tables.iter().filter(|&&t| t == table).count() == 1;
        let stable = (aligned || partitioned)
            && self.row_ops.is_some()
            && !self
                .functions
                .iter()
                .any(super::FunctionInfo::requires_turn)
            && inputs.iter().all(known)
            && self.faults.is_empty()
            && declared.faults.is_empty()
            && declared.resources.is_empty()
            && declared.tallies.is_empty()
            && declared.looks.is_empty()
            && declared.emits.is_empty()
            && declared.temporaries.is_empty()
            && declared.surveys.is_empty();
        Some(RuleTrace {
            derived: (independent && stable).then(std::any::type_name::<S>),
            paths: self
                .consulted()
                .into_iter()
                .filter_map(|read| {
                    let column = read.column;
                    let links = self.paths.get(&column)?.as_ref()?;
                    let indexed = declared
                        .indexes
                        .iter()
                        .flat_map(super::IndexId::columns)
                        .any(|index| index == column);
                    (links.last().copied().unwrap_or(column).table == table && !indexed)
                        .then(|| (column, links.clone()))
                })
                .collect(),
            conditional: writes
                .filter(|write| {
                    write.standpoint == Standpoint::Own
                        && local(write.column)
                        && !self.dense.contains(&write.column)
                })
                .map(|write| write.column)
                .collect(),
        })
    }

    fn completed<S: System>(&self, declared: SystemSpec, inputs: &[StandIn]) -> SystemSpec {
        let rule = self.rule::<S>(&declared, inputs);
        let lanes = match self.delegation {
            Delegation::Candidate => super::Lanes::Single,
            _ => declared.lanes,
        };
        let one_per_row = matches!(
            (lanes, declared.extent),
            (
                super::Lanes::Single,
                super::Extent::Rows {
                    keys: super::KeyCount::Fixed(1),
                    ..
                }
            )
        );
        let (aligned_rows, remaining): (Vec<_>, Vec<_>) = self
            .seen(Access::Write)
            .filter(|write| write.standpoint == Standpoint::WholeRow)
            .map(|write| write.column.table)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .filter(|&table| {
                self.seen(Access::Write)
                    .filter(|write| write.column.table == table)
                    .all(|write| write.standpoint == Standpoint::WholeRow)
                    && declared
                        .writes
                        .iter()
                        .all(|write| write.column.table != table)
            })
            .partition(|&table| one_per_row && Edit::aligned(&self.edits, table));
        let (whole_rows, conditional): (Vec<_>, Vec<_>) = remaining
            .into_iter()
            .partition(|&table| Edit::share_row(&self.edits, table));
        let deferred_rows = conditional
            .into_iter()
            .filter(|&table| {
                !self.addresses.iter().any(|col| col.table == table)
                    && Edit::on_write(&self.edits, table)
            })
            .collect();
        SystemSpec {
            functions: self.functions.clone(),
            aligned_rows,
            deferred_rows,
            lanes,
            whole_rows,
            reads: self.consulted(),
            writes: [self.touches(self.seen(Access::Write)), declared.writes].concat(),
            past: self.contested(),
            faults: self.faults.clone(),
            tracing: Tracing::Traced {
                model: self.model.clone(),
                addresses: self.addresses.clone(),
                source: self.source.clone(),
                rule,
                row_ops: self.row_ops,
                private_words: self.private_words,
            },
            ..declared
        }
    }
}

pub fn traced<S: System>(
    system: &S,
    declared: SystemSpec,
    exposures: impl IntoIterator<Item = Exposure>,
    standings: &Standings,
) -> SystemSpec {
    static TRACES: Memo<SpecKey, Trace> = Memo::new();
    let exposures = exposures.into_iter().collect::<Vec<_>>();
    let declared = SystemSpec {
        opened: exposures
            .iter()
            .flat_map(|exposure| exposure.opened.iter().copied())
            .collect(),
        ..declared
    };
    let untraced = |tracing: Tracing| SystemSpec {
        scope: exposures.iter().fold(declared.scope, |scope, exposure| {
            scope.max(exposure.untraced)
        }),
        loose: exposures
            .iter()
            .flat_map(|exposure| exposure.loose.iter().copied())
            .collect(),
        tracing,
        ..declared.clone()
    };
    let known = exposures
        .iter()
        .map(|exposure| exposure.stand_ins.clone())
        .fold(StandIns::Known(Vec::new()), StandIns::joined);
    match known.resolved(standings) {
        Resolution::Untraceable(tracing) => untraced(tracing),
        Resolution::Traceable(stand_ins) => {
            let trace = TRACES.get(SpecKey::traced::<S>(digest(&stand_ins)), || {
                Trace::model::<S>(&declared)
                    .unwrap_or_else(|| Trace::of(system, &declared, &stand_ins))
            });
            trace.completed::<S>(declared, &stand_ins)
        }
    }
}
