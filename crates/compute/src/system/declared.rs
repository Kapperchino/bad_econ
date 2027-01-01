use super::{AccessScope, ColumnId, FaultId, SystemSpec, Touch, trace::Trace};
use cubecl::{
    ir::{
        dialect::memory::{DeclareVariableOp, LoadOp, StoreOp},
        pliron::basic_block::BasicBlock,
        prelude::{Context, Operation, Ptr, Value},
    },
    prelude::{NativeExpand, Scope},
};
use std::cell::RefCell;

thread_local! {
    static EXPANDING: RefCell<Expanding> = const { RefCell::new(Expanding::Idle) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    Read,
    Write,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Standpoint {
    Own,
    Claimed,
    WholeRow,
    Live,
    Viewed,
}

impl Standpoint {
    pub(super) fn holds(self) -> bool {
        matches!(self, Self::Own | Self::Claimed | Self::WholeRow)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Glimpse {
    pub access: Access,
    pub column: ColumnId,
    pub standpoint: Standpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowEdit {
    index: usize,
    block: Ptr<BasicBlock>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CellWrite {
    column: ColumnId,
    key: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Edit {
    alignment: Alignment,
    tables: Vec<&'static str>,
    required: Vec<CellWrite>,
    anchors: Vec<Anchor>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Anchor {
    table: &'static str,
    cells: Vec<CellWrite>,
}

struct WriteBlock {
    table: &'static str,
    block: Ptr<BasicBlock>,
    cells: Vec<CellWrite>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Alignment {
    Current,
    Indirect,
}

struct Tracked {
    index: RowIndex,
    writes: Vec<WriteBlock>,
}

impl Tracked {
    fn write(&mut self, table: &'static str, block: Ptr<BasicBlock>) -> &mut WriteBlock {
        let index = self
            .writes
            .iter()
            .position(|site| site.table == table && site.block == block)
            .unwrap_or_else(|| {
                self.writes.push(WriteBlock {
                    table,
                    block,
                    cells: Vec::new(),
                });
                self.writes.len() - 1
            });
        &mut self.writes[index]
    }

    fn anchor(&self, ctx: &Context, table: &'static str) -> Option<Anchor> {
        let writes = self.writes.iter().filter(|write| write.table == table);
        let mut roots = writes.clone().filter(|site| {
            let mut ancestors =
                std::iter::successors(Some(site.block), |&at| match Some(at) == self.index.block {
                    true => None,
                    false => at.deref(ctx).get_parent_block(ctx),
                })
                .skip(1);
            !ancestors.any(|at| writes.clone().any(|other| other.block == at))
        });
        let mut cells = roots.next()?.cells.clone();
        cells.retain(|cell| roots.clone().all(|site| site.cells.contains(cell)));
        Some(Anchor { table, cells })
    }
}

struct RowTouch {
    index: RowIndex,
    column: ColumnId,
}

struct Reference {
    link: ColumnId,
    from: RowIndex,
    to: RowIndex,
}

struct Tracking {
    references: Vec<Reference>,
    touches: Vec<RowTouch>,
    current: Value,
    root: Option<Ptr<BasicBlock>>,
    rows: Vec<Tracked>,
}

impl Tracking {
    fn path(&self, ctx: &Context, index: &RowIndex) -> Option<Vec<ColumnId>> {
        let mut row = index.original(ctx);
        let mut path = Vec::new();
        for reference in self.references.iter().rev() {
            if row != self.current && reference.to.original(ctx) == row {
                path.push(reference.link);
                row = reference.from.original(ctx);
            }
        }
        (row == self.current).then_some(path)
    }

    fn finish(self, scope: &Scope, mut trace: Trace) -> Trace {
        for touch in &self.touches {
            trace.route(touch.column, self.path(scope.ctx(), &touch.index));
        }
        for (edit, row) in trace.edits.iter_mut().zip(self.rows) {
            edit.alignment = match row.index.original(scope.ctx()) == self.current {
                true => Alignment::Current,
                false => Alignment::Indirect,
            };
            edit.anchors = edit
                .tables
                .iter()
                .filter_map(|table| row.anchor(scope.ctx(), table))
                .collect();
        }
        trace
    }
}

impl Edit {
    pub fn aligned(edits: &[Self], table: &str) -> bool {
        let mut rows = edits.iter().filter(|edit| edit.tables.contains(&table));
        rows.next().is_some_and(|first| {
            first.alignment == Alignment::Current
                && rows.all(|row| row.alignment == Alignment::Current)
        })
    }

    pub fn on_write(edits: &[Self], table: &str) -> bool {
        let mut anchors = edits
            .iter()
            .flat_map(|edit| &edit.anchors)
            .filter(|site| site.table == table);
        anchors.next().is_some_and(|first| {
            first
                .cells
                .iter()
                .any(|cell| anchors.clone().all(|site| site.cells.contains(cell)))
        })
    }

    pub fn share_row(edits: &[Self], table: &str) -> bool {
        let mut rows = edits.iter().filter(|edit| edit.tables.contains(&table));
        rows.next().is_some_and(|first| {
            first
                .required
                .iter()
                .any(|cell| rows.clone().all(|row| row.required.contains(cell)))
        })
    }
}

#[derive(PartialEq, Eq)]
struct RowIndex {
    block: Option<Ptr<BasicBlock>>,
    row: Value,
}

impl RowIndex {
    fn stored(ctx: &Context, value: Value) -> Option<Value> {
        let read = value.defining_op()?;
        Operation::is_op::<LoadOp>(read, ctx).then_some(())?;
        let local = read.deref(ctx).get_operand(0);
        Operation::is_op::<DeclareVariableOp>(local.defining_op()?, ctx).then_some(())?;
        let mut writes = local
            .uses(ctx)
            .into_iter()
            .map(|usage| usage.user_op())
            .filter(|&op| !Operation::is_op::<LoadOp>(op, ctx));
        let write = writes.next()?;
        (writes.next().is_none() && Operation::is_op::<StoreOp>(write, ctx)).then_some(())?;
        let store = write.deref(ctx);
        let block = store.get_parent_block()?;
        let use_site = std::iter::successors(Some(read), |&op| op.deref(ctx).get_parent_op(ctx))
            .find(|op| op.deref(ctx).get_parent_block() == Some(block))?;
        let earlier = block
            .iter(ctx)
            .take_while(|&op| op != use_site)
            .any(|op| op == write);
        (store.get_operand(0) == local && earlier).then(|| store.get_operand(1))
    }

    fn of(scope: &Scope, row: NativeExpand<u32>) -> Self {
        let block = scope.inserter().get_insertion_block(scope.ctx());
        Self {
            block,
            row: row.expand.read_value(scope),
        }
    }

    fn original(&self, ctx: &Context) -> Value {
        std::iter::successors(Some(self.row), |&at| Self::stored(ctx, at))
            .last()
            .expect("initial row")
    }
}

impl RowEdit {
    pub fn open(scope: &Scope, table: &'static str, row: NativeExpand<u32>) -> Option<Self> {
        EXPANDING.with_borrow_mut(|expanding| match expanding {
            Expanding::Watching(trace, tracking) => {
                let rows = &mut tracking.rows;
                let mut key = RowIndex::of(scope, row);
                key.row = key.original(scope.ctx());
                let block = key.block;
                let index = rows
                    .iter()
                    .position(|existing| existing.index == key)
                    .unwrap_or_else(|| {
                        rows.push(Tracked {
                            index: key,
                            writes: Vec::new(),
                        });
                        trace.edits.push(Edit {
                            alignment: Alignment::Indirect,
                            tables: Vec::new(),
                            required: Vec::new(),
                            anchors: Vec::new(),
                        });
                        rows.len() - 1
                    });
                let tables = &mut trace.edits[index].tables;
                if !tables.contains(&table) {
                    tables.push(table);
                }
                Some(Self {
                    index,
                    block: block?,
                })
            }
            _ => None,
        })
    }

    pub fn write(&self, scope: &Scope, column: ColumnId, key: NativeExpand<u32>) {
        EXPANDING.with_borrow_mut(|expanding| {
            if let Expanding::Watching(trace, tracking) = expanding
                && let Some(block) = scope.inserter().get_insertion_block(scope.ctx())
            {
                let edit = &mut trace.edits[self.index];
                let site = tracking.rows[self.index].write(column.table, block);
                if key.constant().is_some() {
                    let cell = CellWrite {
                        column,
                        key: key.__expand_into_lit_unchecked_method(scope),
                    };
                    if !site.cells.contains(&cell) {
                        site.cells.push(cell);
                    }
                    if block == self.block && !edit.required.contains(&cell) {
                        edit.required.push(cell);
                    }
                }
            }
        });
    }
}

enum Expanding {
    Idle,
    Checking(SystemSpec),
    Watching(Trace, Tracking),
}

struct Expansion {
    outer: Expanding,
}

impl Expansion {
    fn begin(expanding: Expanding) -> Self {
        Self {
            outer: EXPANDING.replace(expanding),
        }
    }
}

impl Drop for Expansion {
    fn drop(&mut self) {
        EXPANDING.set(std::mem::replace(&mut self.outer, Expanding::Idle));
    }
}

pub(super) fn expanding<T>(spec: &SystemSpec, expand: impl FnOnce() -> T) -> T {
    let _expansion = Expansion::begin(Expanding::Checking(spec.clone()));
    expand()
}

pub(super) fn watching(
    scope: &Scope,
    table: Option<&'static str>,
    current: NativeExpand<u32>,
    expand: impl FnOnce(),
) -> Trace {
    let tracking = Tracking {
        references: Vec::new(),
        touches: Vec::new(),
        root: table.and_then(|_| scope.inserter().get_insertion_block(scope.ctx())),
        current: RowIndex::of(scope, current).original(scope.ctx()),
        rows: Vec::new(),
    };
    let _expansion = Expansion::begin(Expanding::Watching(Trace::new(), tracking));
    expand();
    match EXPANDING.replace(Expanding::Idle) {
        Expanding::Watching(trace, tracking) => tracking.finish(scope, trace),
        Expanding::Idle | Expanding::Checking(_) => Trace::default(),
    }
}

fn admit(spec: &SystemSpec, access: Access, column: ColumnId) {
    let among = |touches: &[Touch]| touches.iter().any(|touch| touch.column == column);
    let admitted = match (access, spec.scope) {
        (_, AccessScope::Everything) | (Access::Read, AccessScope::Reads) => true,
        (Access::Read, AccessScope::Listed) => among(&spec.reads) || among(&spec.writes),
        (Access::Write, AccessScope::Listed | AccessScope::Reads) => among(&spec.writes),
    };
    assert!(
        admitted,
        "{} needs {access:?} access to {column}; list the column, or take its raw view as `mut` to \
         write it",
        spec.name
    );
}

pub(super) fn uses_members() {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(trace, _) = expanding {
            trace.uses_members();
        }
    });
}

pub fn address(column: ColumnId) {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(trace, _) = expanding {
            trace.address(column);
        }
    });
}

pub fn reference(scope: &Scope, link: ColumnId, from: NativeExpand<u32>, to: NativeExpand<u32>) {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(_, tracking) = expanding
            && tracking.root.is_some()
        {
            tracking.references.push(Reference {
                link,
                from: RowIndex::of(scope, from),
                to: RowIndex::of(scope, to),
            });
        }
    });
}

pub fn row_access(scope: &Scope, row: NativeExpand<u32>, access: Glimpse) {
    EXPANDING.with_borrow_mut(|expanding| match expanding {
        Expanding::Idle => {}
        Expanding::Checking(spec) => admit(spec, access.access, access.column),
        Expanding::Watching(trace, tracking) => {
            trace.saw_row(access);
            if let Some(root) = tracking.root {
                let index = RowIndex::of(scope, row);
                if index.block == Some(root) && access.access == Access::Write {
                    trace.dense.insert(access.column);
                }
                tracking.touches.push(RowTouch {
                    index,
                    column: access.column,
                });
            }
        }
    });
}

pub fn glimpse(glimpse: Glimpse) {
    EXPANDING.with_borrow_mut(|expanding| match expanding {
        Expanding::Idle => {}
        Expanding::Checking(spec) => admit(spec, glimpse.access, glimpse.column),
        Expanding::Watching(trace, _) => trace.saw(glimpse),
    });
}

pub fn touch(access: Access, column: ColumnId) {
    glimpse(Glimpse {
        access,
        column,
        standpoint: Standpoint::Claimed,
    });
}

pub fn touch_read(column: ColumnId) {
    touch(Access::Read, column);
}

pub fn touch_write(column: ColumnId) {
    touch(Access::Write, column);
}

pub fn touch_fault(fault: FaultId) {
    EXPANDING.with_borrow_mut(|expanding| match expanding {
        Expanding::Watching(trace, _) => trace.raises(fault),
        Expanding::Idle | Expanding::Checking(_) => {}
    });
}

pub fn function_info(info: super::FunctionInfo) {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(trace, _) = expanding {
            trace.record(info.expanded());
        }
    });
}

pub fn delegation(mode: super::Delegation) {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(trace, _) = expanding {
            trace.delegation = trace.delegation.max(mode);
        }
    });
}
