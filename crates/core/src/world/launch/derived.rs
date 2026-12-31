use super::{BoundArgument, ColumnId, FilterPlan, FilterTouch, SystemSpec, Tiling, World};
use crate::{
    filter::{Changes, Dependency, Log},
    table::{Domain, Width},
    world::Revisions,
};
use bad_econ_compute::system::Journal;
use std::{
    collections::BTreeSet,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

pub(super) struct Derivation {
    columns: Vec<ColumnId>,
    rows: Option<FilterTouch>,
    previous: Mutex<Revisions>,
    full: AtomicU64,
    sparse: AtomicU64,
    skipped: AtomicU64,
}

#[derive(Clone, Copy)]
pub(super) enum Refresh {
    Full,
    Sparse,
}

impl Derivation {
    pub fn of(world: &World, specs: &[SystemSpec]) -> Option<Self> {
        let spec = specs.first().filter(|_| specs.len() == 1)?;
        let table = spec.visits_all_rows()?;
        let rule = spec.tracing.rule()?;
        let name = rule.derived?;
        let outputs = &world.table(table).layout;
        spec.writes
            .iter()
            .all(|write| {
                let column = write.column;
                world.tables.partition(column).is_none()
                    && outputs.lists(column)
                    && outputs.span(column).width == Width::Whole
            })
            .then_some(())?;
        let domains = spec.indexes.iter().filter_map(|index| match index.domain {
            Domain::Rows(domain) | Domain::Links(domain) => Some(domain),
            _ => None,
        });
        let shape = spec
            .tables
            .iter()
            .copied()
            .chain(domains)
            .map(|table| ColumnId { table, name: "" });
        let observed = spec.observed();
        let columns = observed
            .iter()
            .chain(&spec.writes)
            .map(|touch| touch.column)
            .chain(shape)
            .collect::<BTreeSet<_>>();
        let mut stable = columns.clone();
        let inputs = rule
            .paths
            .iter()
            .filter_map(|(&source, links)| {
                let targets = std::iter::once(source).chain(links.iter().copied());
                let valid = links.iter().zip(targets).all(|(&link, target)| {
                    world.tables.partition(link).is_none()
                        && world
                            .table(link.table)
                            .schema
                            .column(link)
                            .and_then(|field| field.link)
                            .is_some_and(|field| field.target == target.table && field.bias == 0)
                });
                valid.then(|| {
                    stable.remove(&source);
                    Dependency::through(source, links.clone())
                })
            })
            .collect::<Vec<_>>();
        let rows = (!inputs.is_empty())
            .then(|| Changes::derived(name, table, inputs, stable.into_iter().collect()));
        Some(Self {
            columns: columns.into_iter().collect(),
            rows,
            previous: Mutex::default(),
            full: AtomicU64::default(),
            sparse: AtomicU64::default(),
            skipped: AtomicU64::default(),
        })
    }

    pub fn idle(&self, world: &World) -> bool {
        let current = self
            .previous
            .lock()
            .expect("rule inputs")
            .matches(world, &self.columns);
        if current {
            self.skipped.fetch_add(1, Ordering::Relaxed);
        }
        current
    }

    pub fn prepare(
        &self,
        world: &World,
        tiling: Tiling,
        configs: &mut Vec<BoundArgument>,
    ) -> Tiling {
        match &self.rows {
            Some(filter) if let FilterPlan::Changed(changes) = FilterPlan::of(filter) => {
                changes.prepare(filter, world, world.device.workgroup(), tiling, configs)
            }
            _ => tiling,
        }
    }

    pub fn observed(&self, world: &World, refresh: Refresh) {
        if let Some(filter) = &self.rows
            && let FilterPlan::Changed(changes) = FilterPlan::of(filter)
        {
            changes.observed(filter, world);
        }
        *self.previous.lock().expect("rule inputs") = Revisions::of(world, &self.columns);
        match refresh {
            Refresh::Full => &self.full,
            Refresh::Sparse => &self.sparse,
        }
        .fetch_add(1, Ordering::Relaxed);
    }

    pub fn description(&self, world: &World) -> String {
        let watches = self
            .columns
            .iter()
            .filter(|column| !column.name.is_empty())
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let changes = match &self.rows {
            Some(filter) if let FilterPlan::Changed(changes) = FilterPlan::of(filter) => {
                format!(", {}", changes.description(world))
            }
            _ => String::new(),
        };
        format!(
            "derived rule watching {watches}{changes}, {} full, {} sparse, {} skipped",
            self.full.load(Ordering::Relaxed),
            self.sparse.load(Ordering::Relaxed),
            self.skipped.load(Ordering::Relaxed)
        )
    }
}

impl Refresh {
    pub fn journals(self, world: &World, spec: &SystemSpec) -> Option<Vec<(Journal, Arc<Log>)>> {
        let rule = spec.tracing.rule()?;
        let table = spec.visits_all_rows()?;
        let store = world.table(table);
        let columns = match self {
            Self::Full => rule.conditional.clone(),
            Self::Sparse => spec.writes.iter().map(|write| write.column).collect(),
        };
        (!columns.is_empty() && store.rows <= (u32::MAX as usize - 4) / 2)
            .then(|| store.derived.listeners(&columns, store.rows))
    }
}

#[cfg(test)]
mod tests {
    use crate::{model, prelude::*};
    use anyhow::Result;

    #[table]
    pub struct Gauge {
        reading: u32,
        offset: u32,
        display: u32,
        alarm: u32,
        sample: u32,
    }

    #[model]
    fn calibrate(gauge: &mut Gauge) {
        if gauge.id().row() % 127 == 5 {
            gauge.reading += 1;
        }
        if gauge.id().row() % 13 == 5 {
            gauge.offset += 4;
        }
    }

    #[model]
    fn display_reading(gauge: &mut Gauge) {
        gauge.display = gauge.reading * 2 + gauge.offset;
    }

    #[model]
    fn alarm_level(gauge: &mut Gauge) {
        gauge.alarm = gauge.display / 2;
    }

    #[model]
    fn sample_neighbor(gauge: &mut Gauge, gauges: Gauges) {
        gauge.sample = gauges.at(Ref::new((gauge.id().row() + 1) % 1025)).reading();
    }

    #[table]
    pub struct Dial {
        gauge: Ref<Gauge>,
        value: u32,
    }

    #[model]
    fn synchronize(dial: &mut Dial, gauges: Gauges) {
        dial.value = gauges.at(dial.gauge).reading();
    }

    #[model]
    fn stamp(gauge: &mut Gauge, clock: Clock) {
        gauge.display = clock.day();
    }

    #[test]
    fn sparse_named_rules_follow_references_and_replaced_tables_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Gauge>(128, |gauges, row| gauges.set_reading(row, row as u32))
            .populate::<Dial>(2049, |dials, row| dials.set_gauge(row, (row % 128) as u32));
        let world = builder.open(1)?;
        world
            .play()
            .run(synchronize)
            .run(calibrate)
            .run(synchronize);
        let report = world.explain_rule(&world.instance(synchronize)).unwrap();
        assert!(report.contains("1 full, 1 sparse"), "{report}");
        let dials = world.read::<Dial>()?;
        for row in 0..2049 {
            assert_eq!(
                dials.value(row),
                (row % 128) as u32 + u32::from(row % 128 == 5)
            );
        }
        let replacement =
            crate::world::TableStore::written::<Gauge, GaugeMirror>(&world.device, 128, |gauges| {
                gauges.set_reading(5, 700)
            });
        let beside = world.beside([replacement]);
        beside.play().run(synchronize);
        assert_eq!(world.read::<Dial>()?.value(5), 700);
        world.play().run(synchronize);
        assert_eq!(world.read::<Dial>()?.value(5), 6);
        world.check()
    }

    #[test]
    fn named_rules_share_sparse_updates_between_play_and_schedule_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Gauge>(1025, |gauges, row| gauges.set_reading(row, row as u32))
            .step(display_reading);
        let mut world = builder.open(42)?;
        let saved = world.checkpoint()?;
        world.advance()?;
        world
            .play()
            .run(display_reading)
            .run(alarm_level)
            .run(sample_neighbor)
            .run(calibrate)
            .run(calibrate);
        world.advance()?;
        world.play().run(alarm_level).run(sample_neighbor);
        world.check()?;
        let gauges = world.read::<Gauge>()?;
        let reading = |row: usize| row as u32 + 2 * u32::from(row % 127 == 5);
        for row in 0..1025 {
            let expected = reading(row) + 4 * u32::from(row % 13 == 5);
            assert_eq!(gauges.alarm(row), expected);
            assert_eq!(gauges.sample(row), reading((row + 1) % 1025));
        }
        let report = world.execution_plan()?;
        assert!(report.contains("1 full, 1 sparse, 1 skipped"), "{report}");
        let alarm = world.explain_rule(&world.instance(alarm_level)).unwrap();
        assert!(alarm.contains("1 full, 1 sparse"), "{alarm}");
        world.play().run(stamp);
        assert_eq!(world.read::<Gauge>()?.display(5), 2);
        world.advance()?;
        assert_eq!(world.read::<Gauge>()?.display(5), 22);
        world.play().run(stamp);
        assert_eq!(world.read::<Gauge>()?.display(5), 3);
        world.moment.day += 1;
        world.play().run(stamp);
        assert_eq!(world.read::<Gauge>()?.display(5), 4);
        world.restore(&saved)?;
        world.play().run(display_reading).run(alarm_level);
        world.check()?;
        assert_eq!(world.read::<Gauge>()?.alarm(5), 5);
        Ok(())
    }
}
