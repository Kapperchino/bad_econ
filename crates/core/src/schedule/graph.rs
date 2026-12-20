use super::StageDeclaration;
use crate::{
    policy::PolicyPlan,
    system::{SystemSpec, Touch},
    table::{ColumnId, TableSchema},
};
use anyhow::{Result, anyhow};
use bad_econ_compute::system::{
    AccessScope, FaultId, IndexId, Overlap, Reach, ResourceId, ResourceTouch, Sharing,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Shared {
    Column(ColumnId),
    Resource(ResourceId),
}

impl fmt::Display for Shared {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Column(column) => write!(formatter, "{}::{}", column.table, column.name),
            Self::Resource(resource) => resource.fmt(formatter),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StageAccess {
    pub reads: Vec<Touch>,
    pub writes: Vec<Touch>,
    pub resources: Vec<ResourceTouch>,
    pub faults: Vec<FaultId>,
    pub scope: AccessScope,
    pub(super) tables: BTreeSet<&'static str>,
    pub(super) indexes: BTreeSet<IndexId>,
}

fn widen(reaches: &mut BTreeMap<ColumnId, Reach>, touch: &Touch) {
    reaches
        .entry(touch.column)
        .and_modify(|reach| {
            if touch.reach == Reach::Any {
                *reach = Reach::Any;
            }
        })
        .or_insert(touch.reach);
}

impl StageAccess {
    pub fn everything() -> Self {
        Self {
            scope: AccessScope::Everything,
            ..Self::default()
        }
    }

    pub fn reading(columns: impl IntoIterator<Item = ColumnId>) -> Self {
        Self {
            reads: columns
                .into_iter()
                .map(|column| Touch {
                    column,
                    reach: Reach::Any,
                })
                .collect(),
            ..Self::default()
        }
    }

    pub fn resetting<'a>(schemas: impl IntoIterator<Item = &'a TableSchema>) -> Self {
        Self {
            writes: PolicyPlan::of(schemas)
                .resets
                .into_iter()
                .map(|reset| Touch {
                    column: reset.column,
                    reach: Reach::Any,
                })
                .collect(),
            ..Self::default()
        }
    }

    pub fn of<'a>(systems: impl IntoIterator<Item = &'a SystemSpec>) -> Self {
        let mut reads = BTreeMap::new();
        let mut writes = BTreeMap::new();
        let mut resources = Vec::new();
        let mut faults = Vec::new();
        let mut scope = AccessScope::default();
        let mut tables = BTreeSet::new();
        let mut indexes = BTreeSet::new();
        systems.into_iter().for_each(|spec| {
            scope = scope.max(spec.scope);
            tables.extend(&spec.tables);
            indexes.extend(&spec.indexes);
            spec.observed()
                .iter()
                .for_each(|touch| widen(&mut reads, touch));
            spec.writes
                .iter()
                .for_each(|touch| widen(&mut writes, touch));
            resources.extend(&spec.resources);
            faults.extend(&spec.faults);
        });
        let listed = |reaches: BTreeMap<ColumnId, Reach>| {
            reaches
                .into_iter()
                .map(|(column, reach)| Touch { column, reach })
                .collect()
        };
        Self {
            reads: listed(reads),
            writes: listed(writes),
            faults,
            scope,
            tables,
            indexes,
            ..Self::default()
        }
        .touching(resources)
    }

    pub fn touching(mut self, resources: impl IntoIterator<Item = ResourceTouch>) -> Self {
        resources.into_iter().for_each(|touch| {
            match self.resources.iter_mut().find(|known| known.id == touch.id) {
                Some(known) => known.sharing = known.sharing.joined(touch.sharing),
                None => self.resources.push(touch),
            }
        });
        self
    }

    pub fn reads(&self, column: ColumnId) -> impl Iterator<Item = Touch> {
        self.reads
            .iter()
            .chain(&self.writes)
            .copied()
            .filter(move |touch| touch.column == column)
    }

    pub fn written(&self) -> BTreeSet<ColumnId> {
        self.writes.iter().map(|touch| touch.column).collect()
    }

    pub fn read(&self) -> BTreeSet<ColumnId> {
        self.reads.iter().map(|touch| touch.column).collect()
    }

    fn sharing(&self, wanted: impl Fn(Sharing) -> bool) -> impl Iterator<Item = Shared> {
        self.resources
            .iter()
            .filter(move |touch| wanted(touch.sharing))
            .map(|touch| Shared::Resource(touch.id))
    }

    fn changed(&self) -> BTreeSet<Shared> {
        self.written()
            .into_iter()
            .map(Shared::Column)
            .chain(self.sharing(|sharing| sharing != Sharing::Read))
            .collect()
    }

    fn consulted(&self) -> BTreeSet<Shared> {
        self.read()
            .into_iter()
            .map(Shared::Column)
            .chain(self.sharing(|sharing| sharing == Sharing::Read))
            .collect()
    }

    fn commuted(&self) -> BTreeSet<Shared> {
        self.sharing(|sharing| sharing == Sharing::Commute)
            .collect()
    }

    fn alters_unlisted(&self, other: &Self) -> bool {
        match (self.scope, other.scope) {
            (AccessScope::Everything, _) => true,
            (_, AccessScope::Reads) => !self.writes.is_empty(),
            (_, AccessScope::Listed | AccessScope::Everything) => false,
        }
    }

    pub fn overlaps_unlisted(&self, other: &Self) -> Overlap {
        match self.alters_unlisted(other) || other.alters_unlisted(self) {
            true => Overlap::Exclusive,
            false => Overlap::Compatible,
        }
    }

    pub fn contends(&self, other: &Self) -> Overlap {
        let exclusive = self.resources.iter().any(|touch| {
            other.resources.iter().any(|shared| {
                shared.id == touch.id && touch.sharing.with(shared.sharing) == Overlap::Exclusive
            })
        });
        match exclusive {
            true => Overlap::Exclusive,
            false => Overlap::Compatible,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConflictRule {
    #[default]
    Declared,
    Registration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeReason {
    Declared,
    WriteBeforeRead(Shared),
    Registered(Shared),
    Phase(&'static str),
    Barrier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub from: usize,
    pub to: usize,
    pub reason: EdgeReason,
}

pub(super) struct Graph<'a, C> {
    stages: &'a [StageDeclaration<C>],
    access: Vec<StageAccess>,
    pub edges: Vec<Edge>,
}

struct Reachable {
    from: Vec<BTreeSet<usize>>,
}

impl Reachable {
    fn new(edges: &[Edge], count: usize) -> Self {
        let mut next = vec![BTreeSet::new(); count];
        edges.iter().for_each(|edge| {
            next[edge.from].insert(edge.to);
        });
        let from = (0..count)
            .map(|start| {
                let mut seen = BTreeSet::new();
                let mut pending = next[start].iter().copied().collect::<Vec<_>>();
                while let Some(stage) = pending.pop() {
                    if seen.insert(stage) {
                        pending.extend(&next[stage]);
                    }
                }
                seen
            })
            .collect();
        Self { from }
    }

    fn connects(&self, left: usize, right: usize) -> bool {
        self.from[left].contains(&right) || self.from[right].contains(&left)
    }
}

impl<'a, C> Graph<'a, C> {
    pub fn new(
        stages: &'a [StageDeclaration<C>],
        phases: &[&'static str],
        rule: ConflictRule,
    ) -> Result<Self> {
        let mut graph = Self {
            stages,
            access: stages.iter().map(|stage| stage.node.access()).collect(),
            edges: Vec::new(),
        };
        graph.edges = graph.declared()?;
        let staged = graph.staged(phases)?;
        graph.edges.extend(staged);
        let derived = graph.derived(rule)?;
        graph.edges.extend(derived);
        Ok(graph)
    }

    pub fn access(&self, stage: usize) -> &StageAccess {
        &self.access[stage]
    }

    fn position(&self, name: &str, phase: Option<&'static str>) -> Result<usize> {
        let named = |near: Option<&'static str>| {
            self.stages
                .iter()
                .position(|stage| stage.name == name && (near.is_none() || stage.phase == near))
        };
        named(phase)
            .or_else(|| named(None))
            .ok_or_else(|| anyhow!("no stage is named {name}"))
    }

    fn declared(&self) -> Result<Vec<Edge>> {
        self.stages
            .iter()
            .enumerate()
            .flat_map(|(at, stage)| {
                let edge = |from, to| Edge {
                    from,
                    to,
                    reason: EdgeReason::Declared,
                };
                let after = stage
                    .after
                    .iter()
                    .map(move |name| Ok(edge(self.position(name, stage.phase)?, at)));
                let before = stage
                    .before
                    .iter()
                    .map(move |name| Ok(edge(at, self.position(name, stage.phase)?)));
                after.chain(before)
            })
            .collect()
    }

    fn staged(&self, phases: &[&'static str]) -> Result<Vec<Edge>> {
        let positions = self
            .stages
            .iter()
            .map(|stage| {
                stage
                    .phase
                    .map(|phase| {
                        phases
                            .iter()
                            .position(|known| *known == phase)
                            .map(|position| (position, phase))
                            .ok_or_else(|| anyhow!("{} runs in no known phase", stage.name))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let pairs = (0..self.stages.len())
            .flat_map(|from| (0..self.stages.len()).map(move |to| (from, to)));
        Ok(pairs
            .filter_map(|(from, to)| match (positions[from], positions[to]) {
                (Some((earlier, _)), Some((later, phase))) if earlier < later => Some(Edge {
                    from,
                    to,
                    reason: EdgeReason::Phase(phase),
                }),
                _ => None,
            })
            .collect())
    }

    fn derived(&self, rule: ConflictRule) -> Result<Vec<Edge>> {
        let reachable = Reachable::new(&self.edges, self.stages.len());
        let pairs = (0..self.stages.len())
            .flat_map(|left| (left + 1..self.stages.len()).map(move |right| (left, right)));
        pairs
            .filter(|&(left, right)| !reachable.connects(left, right))
            .map(|(left, right)| self.conflict(left, right, rule))
            .collect::<Result<Vec<_>>>()
            .map(|edges| edges.into_iter().flatten().collect())
    }

    fn conflict(&self, left: usize, right: usize, rule: ConflictRule) -> Result<Vec<Edge>> {
        let (first, second) = (&self.access[left], &self.access[right]);
        let commuted = first
            .commuted()
            .intersection(&second.commuted())
            .copied()
            .collect::<BTreeSet<_>>();
        let both = first
            .changed()
            .intersection(&second.changed())
            .find(|shared| !commuted.contains(shared))
            .copied();
        let forward = first
            .changed()
            .intersection(&second.consulted())
            .next()
            .copied();
        let backward = second
            .changed()
            .intersection(&first.consulted())
            .next()
            .copied();
        let edge = |from, to, reason| Edge { from, to, reason };
        match (rule, both, forward, backward) {
            _ if first.overlaps_unlisted(second) == Overlap::Exclusive => {
                Ok(vec![edge(left, right, EdgeReason::Barrier)])
            }
            (ConflictRule::Registration, both, forward, backward) => Ok(both
                .or(forward)
                .or(backward)
                .map(|shared| edge(left, right, EdgeReason::Registered(shared)))
                .into_iter()
                .collect()),
            (ConflictRule::Declared, Some(shared), ..) => Err(anyhow!(
                "{} and {} both write {shared}; order them with .after() or .before()",
                self.stages[left].name,
                self.stages[right].name,
            )),
            (ConflictRule::Declared, None, forward, backward) => Ok(forward
                .map(|shared| edge(left, right, EdgeReason::WriteBeforeRead(shared)))
                .into_iter()
                .chain(
                    backward.map(|shared| edge(right, left, EdgeReason::WriteBeforeRead(shared))),
                )
                .collect()),
        }
    }

    pub fn order(&self) -> Result<Vec<usize>> {
        let count = self.stages.len();
        let mut waiting = vec![0usize; count];
        self.edges.iter().for_each(|edge| waiting[edge.to] += 1);
        let mut ready = (0..count)
            .filter(|&stage| waiting[stage] == 0)
            .collect::<BTreeSet<_>>();
        let mut order = Vec::with_capacity(count);
        while let Some(stage) = ready.pop_first() {
            order.push(stage);
            self.edges
                .iter()
                .filter(|edge| edge.from == stage)
                .for_each(|edge| {
                    waiting[edge.to] -= 1;
                    if waiting[edge.to] == 0 {
                        ready.insert(edge.to);
                    }
                });
        }
        (order.len() == count).then_some(order).ok_or_else(|| {
            let stuck = (0..count)
                .filter(|&stage| waiting[stage] > 0)
                .map(|stage| self.stages[stage].name)
                .collect::<Vec<_>>()
                .join(", ");
            anyhow!("these stages wait for each other: {stuck}")
        })
    }
}
