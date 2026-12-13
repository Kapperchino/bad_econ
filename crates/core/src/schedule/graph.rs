use super::StageDeclaration;
use crate::{
    system::{SystemSpec, Touch},
    table::ColumnId,
};
use anyhow::{Result, anyhow};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AccessScope {
    #[default]
    Listed,
    Everything,
}

#[derive(Clone, Debug, Default)]
pub struct StageAccess {
    pub reads: Vec<Touch>,
    pub writes: Vec<Touch>,
    pub scope: AccessScope,
}

impl StageAccess {
    pub fn everything() -> Self {
        Self {
            scope: AccessScope::Everything,
            ..Self::default()
        }
    }

    pub fn of<'a>(systems: impl IntoIterator<Item = &'a SystemSpec>) -> Self {
        systems
            .into_iter()
            .fold(Self::default(), |mut access, spec| {
                access.reads.extend(spec.observed());
                access.writes.extend(&spec.writes);
                access
            })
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
    WriteBeforeRead(ColumnId),
    Registered(ColumnId),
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

    fn between(&self, left: usize, right: usize) -> Reachability {
        match self.from[left].contains(&right) || self.from[right].contains(&left) {
            true => Reachability::Connected,
            false => Reachability::Separate,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reachability {
    Connected,
    Separate,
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
                let after = stage.after.iter().map(move |name| (*name, at, Side::After));
                let before = stage
                    .before
                    .iter()
                    .map(move |name| (*name, at, Side::Before));
                after.chain(before)
            })
            .map(|(name, at, side)| {
                let other = self.position(name, self.stages[at].phase)?;
                let (from, to) = match side {
                    Side::After => (other, at),
                    Side::Before => (at, other),
                };
                Ok(Edge {
                    from,
                    to,
                    reason: EdgeReason::Declared,
                })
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
            .filter(|&(left, right)| reachable.between(left, right) == Reachability::Separate)
            .map(|(left, right)| self.conflict(left, right, rule))
            .collect::<Result<Vec<_>>>()
            .map(|edges| edges.into_iter().flatten().collect())
    }

    fn conflict(&self, left: usize, right: usize, rule: ConflictRule) -> Result<Vec<Edge>> {
        let (first, second) = (&self.access[left], &self.access[right]);
        let both = first
            .written()
            .intersection(&second.written())
            .next()
            .copied();
        let forward = first.written().intersection(&second.read()).next().copied();
        let backward = second.written().intersection(&first.read()).next().copied();
        let edge = |from, to, reason| Edge { from, to, reason };
        let barrier = [first.scope, second.scope].contains(&AccessScope::Everything);
        match (rule, both, forward, backward) {
            _ if barrier => Ok(vec![edge(left, right, EdgeReason::Barrier)]),
            (ConflictRule::Registration, both, forward, backward) => Ok(both
                .or(forward)
                .or(backward)
                .map(|column| edge(left, right, EdgeReason::Registered(column)))
                .into_iter()
                .collect()),
            (ConflictRule::Declared, Some(column), ..) => Err(anyhow!(
                "{} and {} both write {}::{}; order them with .after() or .before()",
                self.stages[left].name,
                self.stages[right].name,
                column.table,
                column.name
            )),
            (ConflictRule::Declared, None, forward, backward) => Ok(forward
                .map(|column| edge(left, right, EdgeReason::WriteBeforeRead(column)))
                .into_iter()
                .chain(
                    backward.map(|column| edge(right, left, EdgeReason::WriteBeforeRead(column))),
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

#[derive(Clone, Copy)]
enum Side {
    After,
    Before,
}
