use super::{AccessScope, Cadence, CompiledStep, Graph, PlannedStep, RuleSnapshot, World};
use crate::table::ColumnId;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct Dependencies {
    producers: BTreeMap<ColumnId, usize>,
    inputs: Vec<Vec<usize>>,
    phases: BTreeMap<&'static str, Vec<usize>>,
}

impl Dependencies {
    pub fn compile<C>(steps: &[PlannedStep<C>], graph: &Graph<'_, C>) -> Self {
        let mut result = Self::default();
        for (index, step) in steps.iter().enumerate() {
            if let Some(phase) = step.phase {
                result.phases.entry(phase).or_default().push(index);
            }
            let accesses = step.stages.iter().map(|&id| graph.access(id));
            let writes = accesses
                .clone()
                .flat_map(|a| a.written())
                .collect::<BTreeSet<_>>();
            let listed = accesses
                .clone()
                .all(|access| access.scope == AccessScope::Listed);
            let independent = listed
                && step.gate.is_none()
                && step.cadence == Cadence::Daily
                && matches!(&step.step,CompiledStep::Passes(passes) if matches!(passes.as_slice(),[pass] if pass.configs.is_empty()));
            let mut inputs = BTreeSet::new();
            if independent {
                for column in accesses.clone().flat_map(|a| a.read()) {
                    if !writes.contains(&column)
                        && let Some(&from) = result.producers.get(&column)
                    {
                        inputs.insert(from);
                    }
                }
            }
            result.inputs.push(inputs.into_iter().collect());
            if accesses
                .clone()
                .any(|access| access.scope == AccessScope::Everything)
            {
                result.producers.clear();
            }
            for output in writes {
                match independent {
                    true => result.producers.insert(output, index),
                    false => result.producers.remove(&output),
                };
            }
        }
        result
    }

    pub fn phase(&self, name: &str) -> impl Iterator<Item = usize> + '_ {
        self.phases.get(name).into_iter().flatten().copied()
    }

    pub fn select<C>(
        &self,
        steps: &[PlannedStep<C>],
        world: &World,
        columns: &[ColumnId],
    ) -> BTreeSet<usize> {
        let mut pending = columns
            .iter()
            .filter_map(|column| self.producers.get(column).copied())
            .collect::<BTreeSet<_>>();
        let mut selected = BTreeSet::new();
        while let Some(index) = pending.pop_last() {
            let step = &steps[index];
            if let CompiledStep::Passes(passes) = &step.step
                && let [pass] = passes.as_slice()
                && (step
                    .reuse
                    .as_ref()
                    .is_some_and(|reuse| RuleSnapshot::available(world, &reuse.settings))
                    || world.reusable(&pass.systems))
            {
                pending.extend(self.inputs[index].iter().copied());
                selected.insert(index);
            }
        }
        selected
    }
}
