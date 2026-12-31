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
    tables: Vec<&'static str>,
    required: Vec<CellWrite>,
}

impl Edit {
    pub fn share_row(edits: &[Self], table: &str) -> bool {
        let mut rows = edits.iter().filter(|edit| edit.tables.contains(&table));
        rows.next().is_none_or(|first| {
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
        (store.get_operand(0) == local
            && store.get_parent_block() == read.deref(ctx).get_parent_block())
        .then(|| store.get_operand(1))
    }

    fn of(scope: &Scope, row: NativeExpand<u32>) -> Self {
        let block = scope.inserter().get_insertion_block(scope.ctx());
        let value = row.expand.read_value(scope);
        let row = Self::stored(scope.ctx(), value).unwrap_or(value);
        Self { block, row }
    }
}

impl RowEdit {
    pub fn open(scope: &Scope, table: &'static str, row: NativeExpand<u32>) -> Option<Self> {
        EXPANDING.with_borrow_mut(|expanding| match expanding {
            Expanding::Watching(trace, rows) => {
                let key = RowIndex::of(scope, row);
                let block = key.block;
                let index = rows
                    .iter()
                    .position(|existing| existing == &key)
                    .unwrap_or_else(|| {
                        rows.push(key);
                        trace.edits.push(Edit {
                            tables: Vec::new(),
                            required: Vec::new(),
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
        if key.constant().is_some()
            && scope.inserter().get_insertion_block(scope.ctx()) == Some(self.block)
        {
            let key = key.__expand_into_lit_unchecked_method(scope);
            EXPANDING.with_borrow_mut(|expanding| {
                if let Expanding::Watching(trace, _) = expanding {
                    let edit = &mut trace.edits[self.index];
                    let cell = CellWrite { column, key };
                    if edit.tables.contains(&column.table) && !edit.required.contains(&cell) {
                        edit.required.push(cell);
                    }
                }
            });
        }
    }
}

enum Expanding {
    Idle,
    Checking(SystemSpec),
    Watching(Trace, Vec<RowIndex>),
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

pub(super) fn watching(expand: impl FnOnce()) -> Trace {
    let _expansion = Expansion::begin(Expanding::Watching(Trace::new(), Vec::new()));
    expand();
    match EXPANDING.replace(Expanding::Idle) {
        Expanding::Watching(trace, _) => trace,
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

pub fn delegation(mode: super::Delegation) {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(trace, _) = expanding {
            trace.delegation = trace.delegation.max(mode);
        }
    });
}
