use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec::Vec,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Index {
    Single,
    Current,
    Fixed(u32),
    Reference(&'static str),
    Related {
        table: &'static str,
        via: &'static str,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Cell {
    pub name: &'static str,
    pub index: Index,
}

impl Cell {
    pub fn table(self, owner: &'static str) -> &'static str {
        match self.index {
            Index::Related { table, .. } => table,
            _ => owner,
        }
    }

    pub fn reference(self) -> Option<Self> {
        match self.index {
            Index::Related { table, via } => Some(Self {
                name: via,
                index: Index::Reference(table),
            }),
            _ => None,
        }
    }
}

pub struct Source {
    pub table: &'static str,
    pub kind: fn(Cell) -> Option<Kind>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Word,
    Wide,
    Flag,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Operator {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    And,
    Or,
    Xor,
    Both,
    Either,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Id(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Op {
    Word(u32),
    Wide(u64),
    Flag(bool),
    Row,
    Key,
    Load(Cell),
    Binary(Operator, Id, Id),
    Cast(Kind, Id),
    Select { test: Id, yes: Id, no: Id },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    Assign,
    Update,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Value(Op),
    Write {
        cell: Cell,
        value: Id,
        test: Option<Id>,
        store: Store,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    pub op: Op,
    pub kind: Kind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub name: &'static str,
    pub columns: BTreeMap<Cell, Kind>,
    pub reads: BTreeSet<Cell>,
    pub writes: BTreeSet<Cell>,
    pub dense: BTreeSet<Cell>,
    pub nodes: Vec<Node>,
    pub results: BTreeMap<Cell, Id>,
}

impl Program {
    pub fn new(
        name: &'static str,
        steps: &[Step],
        field: impl Fn(Cell) -> Option<Kind>,
    ) -> Option<Self> {
        let mut builder = Builder::new(name);
        for &step in steps {
            match step {
                Step::Value(op) => {
                    if let Op::Load(cell) = op {
                        for field_cell in cell.reference().into_iter().chain([cell]) {
                            builder.program.reads.insert(field_cell);
                            builder.column(field_cell, &field)?;
                        }
                    }
                    let value = builder.emit(op)?;
                    builder.slots.push(value);
                }
                Step::Write {
                    cell,
                    value,
                    test,
                    store,
                } => {
                    (!matches!(cell.index, Index::Reference(_) | Index::Related { .. }))
                        .then_some(())?;
                    let kind = builder.column(cell, &field)?;
                    (store == Store::Assign || kind == Kind::Word).then_some(())?;
                    let mut value = *builder.slots.get(value.0)?;
                    (builder.kind(value) == kind).then_some(())?;
                    if let Some(test) = test {
                        let test = *builder.slots.get(test.0)?;
                        let no = builder.load(cell)?;
                        value = builder.select(test, value, no)?;
                    } else {
                        builder.program.dense.insert(cell);
                    }
                    builder.program.writes.insert(cell);
                    builder.program.results.insert(cell, value);
                }
            }
        }
        (!builder.program.writes.is_empty()).then_some(builder.program)
    }

    pub fn fuse<'a>(rules: impl IntoIterator<Item = &'a Self>) -> Option<Self> {
        let mut rules = rules.into_iter().peekable();
        let mut builder = Builder::new(rules.peek()?.name);
        for rule in rules {
            for (&cell, &kind) in &rule.columns {
                (*builder.program.columns.entry(cell).or_insert(kind) == kind).then_some(())?;
            }
            builder.program.reads.extend(&rule.reads);
            builder.program.writes.extend(&rule.writes);
            builder.program.dense.extend(&rule.dense);
            builder.slots.clear();
            for node in &rule.nodes {
                let value = builder.emit(node.op)?;
                builder.slots.push(value);
            }
            for (&cell, &value) in &rule.results {
                builder
                    .program
                    .results
                    .insert(cell, *builder.slots.get(value.0)?);
            }
        }
        Some(builder.program)
    }

    pub fn live(&self) -> BTreeSet<Id> {
        let mut live = self.results.values().copied().collect::<BTreeSet<_>>();
        for (i, node) in self.nodes.iter().enumerate().rev() {
            if live.contains(&Id(i)) {
                match node.op {
                    Op::Cast(_, arg) => live.extend([arg]),
                    Op::Binary(_, a, b) => live.extend([a, b]),
                    Op::Select { test, yes, no } => live.extend([test, yes, no]),
                    _ => {}
                }
            }
        }
        live
    }
}

struct Builder {
    program: Program,
    slots: Vec<Id>,
    known: BTreeMap<Op, Id>,
}

impl Builder {
    fn new(name: &'static str) -> Self {
        Self {
            program: Program {
                name,
                nodes: Vec::new(),
                columns: BTreeMap::new(),
                reads: BTreeSet::new(),
                writes: BTreeSet::new(),
                dense: BTreeSet::new(),
                results: BTreeMap::new(),
            },
            slots: Vec::new(),
            known: BTreeMap::new(),
        }
    }

    fn column(&mut self, cell: Cell, field: impl Fn(Cell) -> Option<Kind>) -> Option<Kind> {
        match self.program.columns.get(&cell) {
            Some(&kind) => Some(kind),
            None => {
                let kind = field(cell)?;
                self.program.columns.insert(cell, kind);
                Some(kind)
            }
        }
    }

    fn node(&mut self, op: Op, kind: Kind) -> Id {
        *self.known.entry(op).or_insert_with(|| {
            let id = Id(self.program.nodes.len());
            self.program.nodes.push(Node { op, kind });
            id
        })
    }

    fn kind(&self, id: Id) -> Kind {
        self.program.nodes[id.0].kind
    }

    fn load(&mut self, cell: Cell) -> Option<Id> {
        let kind = *self.program.columns.get(&cell)?;
        Some(match self.program.results.get(&cell) {
            Some(&previous) => previous,
            None => self.node(Op::Load(cell), kind),
        })
    }

    fn select(&mut self, test: Id, yes: Id, no: Id) -> Option<Id> {
        let kind = self.kind(yes);
        (self.kind(test) == Kind::Flag && kind == self.kind(no)).then_some(())?;
        Some(match self.program.nodes[test.0].op {
            Op::Flag(true) => yes,
            Op::Flag(false) => no,
            _ if yes == no => yes,
            _ => self.node(Op::Select { test, yes, no }, kind),
        })
    }

    fn binary(&mut self, op: Operator, a: Id, b: Id) -> Option<Id> {
        use Operator::*;
        let kind = self.kind(a);
        (kind == self.kind(b)).then_some(())?;
        let numeric = kind != Kind::Flag;
        let output = match op {
            Both | Either if !numeric => Kind::Flag,
            Equal | NotEqual => Kind::Flag,
            Less | LessEqual | Greater | GreaterEqual if numeric => Kind::Flag,
            Divide | Remainder if matches!(self.program.nodes[b.0].op, Op::Word(1..)) => Kind::Word,
            Add | Subtract | Multiply | And | Or | Xor if numeric => kind,
            _ => None?,
        };
        let rhs = self.program.nodes[b.0].op;
        let value = match (op, rhs) {
            (Add | Subtract | Or | Xor, Op::Word(0) | Op::Wide(0))
            | (Multiply | Divide, Op::Word(1) | Op::Wide(1)) => a,
            (Multiply | And, Op::Word(0) | Op::Wide(0)) => b,
            _ => self.node(Op::Binary(op, a, b), output),
        };
        Some(value)
    }

    fn emit(&mut self, op: Op) -> Option<Id> {
        let at = |id: Id| self.slots.get(id.0).copied();
        match op {
            Op::Word(_) | Op::Row | Op::Key => Some(self.node(op, Kind::Word)),
            Op::Wide(_) => Some(self.node(op, Kind::Wide)),
            Op::Flag(_) => Some(self.node(op, Kind::Flag)),
            Op::Load(cell) => self.load(cell),
            Op::Select { test, yes, no } => self.select(at(test)?, at(yes)?, at(no)?),
            Op::Binary(op, a, b) => self.binary(op, at(a)?, at(b)?),
            Op::Cast(kind, arg) => {
                let value = at(arg)?;
                match (self.kind(value), kind) {
                    (_, Kind::Flag) => None,
                    (actual, expected) if actual == expected => Some(value),
                    _ => Some(self.node(Op::Cast(kind, value), kind)),
                }
            }
        }
    }
}
