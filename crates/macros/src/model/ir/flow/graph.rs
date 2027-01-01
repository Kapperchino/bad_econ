use super::memory::{Memory, Place};
use super::types::Data;
use proc_macro2::Span;
use std::collections::{BTreeMap, BTreeSet};
use syn::{Error, Result};

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Label(pub usize);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Id(pub usize);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Argument,
    Binding,
    Update,
    Operation(Operation),
    Merge,
    Capture,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Operation {
    Literal,
    Fixed,
    Load,
    Store,
    Project,
    Index,
    Borrow,
    Cast,
    Unary,
    Binary,
    Call,
    Aggregate,
    Range,
    Test,
    Iterate,
    Closure,
    Refine,
    Opaque,
}

pub(super) struct Definition {
    pub site: Label,
    pub kind: Kind,
    pub ty: Data,
    pub inputs: Vec<Id>,
    pub place: Option<Place>,
}

#[derive(Default)]
pub(super) enum End {
    #[default]
    Open,
    Jump(Label),
    Branch {
        test: Id,
        yes: Label,
        no: Label,
    },
    Closure {
        entry: Label,
        next: Label,
    },
    Return(Id),
    Unreachable,
}

impl End {
    pub fn successors(&self) -> impl Iterator<Item = Label> {
        match self {
            Self::Closure { entry, next } => [Some(*entry), Some(*next)],
            Self::Jump(next) => [Some(*next), None],
            Self::Branch { yes, no, .. } => [Some(*yes), Some(*no)],
            _ => [None, None],
        }
        .into_iter()
        .flatten()
    }

    pub fn input(&self) -> Option<Id> {
        match self {
            Self::Return(value) | Self::Branch { test: value, .. } => Some(*value),
            _ => None,
        }
    }
}

#[derive(Default)]
pub(super) struct Basic {
    pub parents: Vec<Label>,
    pub values: Vec<Id>,
    pub end: End,
}

pub(super) struct Graph {
    pub blocks: Vec<Basic>,
    pub defs: Vec<Definition>,
    pub memory: Memory,
    pub bindings: BTreeMap<usize, Id>,
    pub pinned: BTreeSet<Id>,
    pub names: BTreeMap<Id, String>,
}

impl Graph {
    pub fn new() -> Self {
        Self {
            blocks: vec![Basic::default()],
            defs: Vec::new(),
            memory: Memory::default(),
            bindings: BTreeMap::new(),
            pinned: BTreeSet::new(),
            names: BTreeMap::new(),
        }
    }

    pub fn label(&mut self) -> Label {
        let label = Label(self.blocks.len());
        self.blocks.push(Basic::default());
        label
    }

    pub fn open(&self, site: Label) -> bool {
        matches!(self.blocks[site.0].end, End::Open)
    }

    pub fn close(&mut self, site: Label, end: End) {
        assert!(self.open(site), "model block already terminated");
        for next in end.successors() {
            self.blocks[next.0].parents.push(site);
        }
        self.blocks[site.0].end = end;
    }

    pub fn emit(&mut self, site: Label, kind: Kind, ty: Data, inputs: Vec<Id>) -> Id {
        let id = Id(self.defs.len());
        let place = match kind {
            Kind::Binding | Kind::Update | Kind::Capture => {
                inputs.last().and_then(|v| self.defs[v.0].place.clone())
            }
            Kind::Merge => Place::joined(inputs.iter().map(|v| self.defs[v.0].place.as_ref())),
            _ => None,
        };
        self.defs.push(Definition {
            site,
            kind,
            ty,
            inputs,
            place,
        });
        self.blocks[site.0].values.push(id);
        id
    }

    pub fn ty(&self, value: Id) -> &Data {
        &self.defs[value.0].ty
    }

    pub fn place(&self, value: Id) -> Option<Place> {
        self.defs[value.0].place.clone()
    }

    pub fn merge(&mut self, block: Label, values: Vec<Id>) -> Id {
        let ty = values
            .iter()
            .map(|id| self.ty(*id).clone())
            .reduce(|a, b| a.join(&b))
            .unwrap_or(Data::Unit);
        match values.first() {
            Some(first) if values.iter().all(|v| v == first) => *first,
            _ => self.emit(block, Kind::Merge, ty, values),
        }
    }

    pub fn unused(&self, candidates: &BTreeSet<usize>) -> BTreeSet<usize> {
        let mut live = self.pinned.clone();
        let mut queue = live.iter().copied().collect::<Vec<_>>();
        while let Some(id) = queue.pop() {
            for input in &self.defs[id.0].inputs {
                if live.insert(*input) {
                    queue.push(*input);
                }
            }
        }
        self.bindings
            .iter()
            .filter(|(slot, id)| candidates.contains(slot) && !live.contains(id))
            .map(|(slot, _)| *slot)
            .collect()
    }
}

pub(super) struct Lifetimes {
    pub peak: usize,
    pub peak_words: usize,
    active: Vec<BTreeSet<Id>>,
}

impl Lifetimes {
    pub fn crosses_block(&self, id: Id) -> bool {
        self.active.iter().any(|live| live.contains(&id))
    }
}

pub(super) struct Verified<'a> {
    pub graph: &'a Graph,
    pub uses: Vec<Vec<Id>>,
    pub lifetimes: Lifetimes,
    pub escaping: BTreeSet<Id>,
}

impl<'a> Verified<'a> {
    pub fn new(graph: &'a Graph, span: Span) -> Result<Self> {
        let blocks = &graph.blocks;
        let error = |message| Error::new(span, message);
        let mut placed = BTreeSet::new();
        for (site, block) in blocks.iter().enumerate() {
            if matches!(block.end, End::Open) {
                Err(error("unterminated model control-flow block"))?;
            }
            for next in block.end.successors() {
                if !blocks
                    .get(next.0)
                    .is_some_and(|b| b.parents.contains(&Label(site)))
                {
                    Err(error("a model branch is missing its predecessor"))?;
                }
            }
            for parent in &block.parents {
                if !blocks
                    .get(parent.0)
                    .is_some_and(|b| b.end.successors().any(|target| target.0 == site))
                {
                    Err(error("a model predecessor has no corresponding edge"))?;
                }
            }
            for id in &block.values {
                let def = graph
                    .defs
                    .get(id.0)
                    .ok_or_else(|| error("unknown model definition"))?;
                if def.site.0 != site || !placed.insert(*id) {
                    Err(error("model value does not have a unique definition"))?;
                }
                if !def.ty.consistent() {
                    Err(error(
                        "model collection length exceeds its inferred capacity",
                    ))?;
                }
            }
        }
        if placed.len() != graph.defs.len() {
            Err(error("model value is missing its defining block"))?;
        }
        let mut dom = vec![(0..blocks.len()).map(Label).collect::<BTreeSet<_>>(); blocks.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for (at, block) in blocks.iter().enumerate() {
                let mut set = block
                    .parents
                    .iter()
                    .map(|p| dom[p.0].clone())
                    .reduce(|mut a, b| {
                        a.retain(|p| b.contains(p));
                        a
                    })
                    .unwrap_or_default();
                set.insert(Label(at));
                if set != dom[at] {
                    dom[at] = set;
                    changed = true;
                }
            }
        }
        let mut uses = vec![Vec::new(); graph.defs.len()];
        for (site, block) in blocks.iter().enumerate() {
            if let Some(id) = block.end.input() {
                let input = graph
                    .defs
                    .get(id.0)
                    .ok_or_else(|| error("unknown model branch operand"))?;
                if !dom[site].contains(&input.site) {
                    Err(error("a branch uses a value outside its scope"))?;
                }
            }
            for id in &block.values {
                let def = &graph.defs[id.0];
                if def.kind == Kind::Merge && def.inputs.len() != block.parents.len() {
                    Err(error(
                        "model merge operands do not match their predecessors",
                    ))?;
                }
                for (i, arg) in def.inputs.iter().enumerate() {
                    let origin = graph
                        .defs
                        .get(arg.0)
                        .ok_or_else(|| error("unknown model definition"))?;
                    let target = match def.kind {
                        Kind::Merge => {
                            if !def.ty.covers(&origin.ty) {
                                Err(error("model merge type does not cover its incoming value"))?;
                            }
                            block.parents[i]
                        }
                        _ => def.site,
                    };
                    if !dom[target.0].contains(&origin.site)
                        || (def.kind != Kind::Merge && def.site == origin.site && arg >= id)
                    {
                        Err(error("a model definition does not dominate its use"))?;
                    }
                    uses[arg.0].push(*id);
                }
            }
        }
        let mut escaping = graph.memory.escaping.clone();
        let mut queue = escaping.iter().copied().collect::<Vec<_>>();
        while let Some(id) = queue.pop() {
            for input in &graph.defs[id.0].inputs {
                if graph.ty(*input).contains_storage() && escaping.insert(*input) {
                    queue.push(*input);
                }
            }
        }
        let lifetimes = Self::liveness(graph);
        Ok(Self {
            graph,
            uses,
            lifetimes,
            escaping,
        })
    }

    fn liveness(graph: &Graph) -> Lifetimes {
        let mut active = vec![BTreeSet::<Id>::new(); graph.blocks.len()];
        let mut changed = true;
        let mut peak = 0;
        let mut peak_words = 0;
        let mut measure = |live: &BTreeSet<Id>| {
            peak = peak.max(live.len());
            peak_words = peak_words.max(live.iter().map(|id| graph.ty(*id).words()).sum::<usize>());
        };
        while changed {
            changed = false;
            for (site, block) in graph.blocks.iter().enumerate().rev() {
                let mut live = BTreeSet::new();
                for edge in block.end.successors() {
                    let target = &graph.blocks[edge.0];
                    live.extend(&active[edge.0]);
                    let at = target
                        .parents
                        .iter()
                        .position(|p| p.0 == site)
                        .expect("verified predecessor");
                    for id in &target.values {
                        let def = &graph.defs[id.0];
                        if def.kind == Kind::Merge {
                            live.insert(def.inputs[at]);
                        }
                    }
                }
                live.extend(block.end.input());
                measure(&live);
                for id in block.values.iter().rev() {
                    live.remove(id);
                    let def = &graph.defs[id.0];
                    if def.kind != Kind::Merge {
                        live.extend(&def.inputs);
                    }
                    measure(&live);
                }
                if live != active[site] {
                    active[site] = live;
                    changed = true;
                }
            }
        }
        Lifetimes {
            peak,
            peak_words,
            active,
        }
    }
}
