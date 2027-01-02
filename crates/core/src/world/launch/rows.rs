use super::{
    AccessScope, AsBufferArg, ColumnId, LaunchPlan, Marking, Recorder, SystemInstance, Tiling,
    World,
};
use crate::table::Width;
use bad_econ_compute::system::{
    Reach,
    shader::{RowProgram, RowShader},
};
use std::any::TypeId;

pub(super) struct Rows {
    table: &'static str,
    program: RowProgram,
}

impl Rows {
    pub fn of(plan: &LaunchPlan, instances: &[SystemInstance]) -> Option<Self> {
        let [table] = plan.tables.as_slice() else {
            None?
        };
        (plan.past.is_empty()
            && plan.indexes.is_empty()
            && table.parts.is_empty()
            && table.marks.spans().is_empty()
            && matches!(table.marking, Marking::Cells | Marking::Aligned))
        .then_some(())?;
        let rules = instances
            .iter()
            .map(|instance| Self::rule(instance, table.name))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            table: table.name,
            program: RowProgram::new(rules),
        })
    }

    fn rule(instance: &SystemInstance, table: &'static str) -> Option<RowShader> {
        let rule = instance.shader?;
        let spec = &instance.spec;
        (spec.visits_all_rows()? == table
            && spec.scope == AccessScope::Listed
            && spec.journals.is_empty()
            && spec.gifts.is_empty()
            && spec.faults.is_empty()
            && spec.resources.is_empty()
            && spec.configs.is_empty()
            && spec.temporaries.is_empty()
            && spec.tallies.is_empty()
            && spec.surveys.is_empty())
        .then_some(())?;
        let touches = spec.reads.iter().chain(&spec.writes);
        let local = touches
            .clone()
            .all(|touch| touch.reach == Reach::Own && touch.column.table == table);
        let known = rule
            .columns
            .iter()
            .all(|&name| touches.clone().any(|touch| touch.column.name == name));
        let writes = rule
            .writes
            .iter()
            .all(|&name| spec.writes.iter().any(|touch| touch.column.name == name));
        (local && known && writes).then_some(rule)
    }

    pub fn launch(
        &self,
        world: &World,
        instances: &[SystemInstance],
        tiling: &Tiling,
    ) -> Option<()> {
        let table = world.table(self.table);
        (table.origin == 0 && Recorder::on(&world.device).is_none()).then_some(())?;
        let start = |name| {
            let id = ColumnId {
                table: self.table,
                name,
            };
            let column = table.schema.column(id)?;
            (column.value_type == TypeId::of::<u32>()
                && column.share.is_none()
                && column.link.is_none()
                && table.layout.lists(id))
            .then_some(())?;
            let span = table.layout.span(id);
            (span.width == Width::Whole && span.words == 1 && span.outer == 1 && span.inner == 1)
                .then_some(())?;
            u32::try_from(table.strip(id, 0).start).ok()
        };
        self.program.launch(
            &world.device,
            tiling,
            table.buffer.buffer_arg(),
            table.rows,
            start,
            || {
                instances
                    .iter()
                    .map(|instance| instance.handle.label())
                    .collect::<Vec<_>>()
                    .join(" + ")
            },
        )
    }

    #[cfg(test)]
    pub fn compiled(&self) -> bool {
        self.program.compiled()
    }
}
