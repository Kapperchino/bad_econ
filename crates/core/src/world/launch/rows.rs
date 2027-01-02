use super::{
    AccessScope, AsBufferArg, ColumnId, LaunchPlan, Marking, Recorder, SystemInstance, Tiling,
    World,
};
use crate::table::Width;
use bad_econ_compute::system::{
    KeyWrites, Reach,
    row::{Cell, Index, Kind, Program},
    shader::{RelatedTable, RowProgram, RowTable},
};

pub(super) struct Rows {
    table: &'static str,
    related: Option<&'static str>,
    program: RowProgram,
}

impl Rows {
    pub fn of(plan: &LaunchPlan, instances: &[SystemInstance]) -> Option<Self> {
        let first = instances.first()?;
        let table = first.spec.rule_table()?;
        let simple = plan.tables.iter().all(|entry| {
            entry.parts.is_empty()
                && entry.marks.spans().is_empty()
                && matches!(entry.marking, Marking::Cells | Marking::Aligned)
        });
        (simple && plan.past.is_empty() && plan.indexes.is_empty() && plan.tables.len() <= 2)
            .then_some(())?;
        let related = plan
            .tables
            .iter()
            .find(|entry| entry.name != table)
            .map(|entry| entry.name);
        let rules = instances
            .iter()
            .map(|instance| Self::rule(instance, first))
            .collect::<Option<Vec<_>>>()?;
        let program = Program::fuse(rules)?;
        let targets = program
            .columns
            .keys()
            .filter_map(|cell| cell.reference().map(|_| cell.table(table)))
            .collect::<std::collections::BTreeSet<_>>();
        targets.into_iter().eq(related).then_some(())?;
        Some(Self {
            table,
            related,
            program: RowProgram::new(program),
        })
    }

    fn rule<'a>(instance: &'a SystemInstance, first: &SystemInstance) -> Option<&'a Program> {
        let spec = &instance.spec;
        let rule = spec.tracing.model()?;
        let table = spec.rule_table()?;
        (spec.extent == first.spec.extent
            && spec.key_writes == first.spec.key_writes
            && instance.keys == first.keys
            && instance.keys > 0
            && (spec.visits_all_rows().is_some() || spec.key_writes == KeyWrites::Partitioned)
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
        let known = rule.columns.keys().all(|cell| {
            spec.reads.iter().chain(&spec.writes).any(|touch| {
                touch.column.name == cell.name && touch.column.table == cell.table(table)
            })
        });
        let local = spec
            .writes
            .iter()
            .all(|touch| touch.reach == Reach::Own && touch.column.table == table);
        let keyed =
            instance.keys == 1 || rule.writes.iter().all(|cell| cell.index == Index::Current);
        (known && local && keyed).then_some(rule)
    }

    pub fn launch(
        &self,
        world: &World,
        instances: &[SystemInstance],
        tiling: &Tiling,
    ) -> Option<()> {
        let table = world.table(self.table);
        (table.origin == 0 && Recorder::on(&world.device).is_none()).then_some(())?;
        let keys = instances.first()?.keys;
        let related = match self.related {
            Some(name) => {
                let source = world.table(name);
                (source.origin == 0 && source.storage != table.storage).then_some(())?;
                Some(RelatedTable {
                    buffer: source.buffer.buffer_arg(),
                    rows: source.rows,
                })
            }
            None => None,
        };
        let start = |cell: Cell, kind: Kind| {
            let id = ColumnId {
                table: cell.table(self.table),
                name: cell.name,
            };
            let store = world.table(id.table);
            (store.schema.row_kind(cell)? == kind && store.layout.lists(id)).then_some(())?;
            let span = store.layout.span(id);
            let words = match kind {
                Kind::Wide => 2,
                _ => 1,
            };
            (span.width == Width::Whole && span.words == words && span.inner == 1).then_some(())?;
            let at = match cell.index {
                Index::Single | Index::Reference(_) | Index::Related { .. } if span.outer == 1 => 0,
                Index::Fixed(at) if at < span.outer => at,
                Index::Current if span.outer == keys => 0,
                _ => None?,
            };
            u32::try_from(store.strip(id, at).start).ok()
        };
        self.program.launch(
            &world.device,
            tiling,
            RowTable {
                buffer: table.buffer.buffer_arg(),
                rows: table.rows,
                stride: table.stride,
                keys,
                related,
            },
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
