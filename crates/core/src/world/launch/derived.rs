use super::{BoundArgument, ColumnId, FilterPlan, FilterTouch, SystemSpec, Tiling, World};
use crate::{
    filter::{Changes, Dependency, Log},
    table::{Domain, Width},
    world::RuleSnapshot,
};
use bad_econ_compute::system::{ConfigId, Journal};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

pub(super) struct Derivation {
    settings: Vec<ConfigId>,
    columns: Vec<ColumnId>,
    rows: Option<FilterTouch>,
    previous: Mutex<RuleSnapshot>,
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
        let first = specs.first()?;
        let table = first.rule_table()?;
        let rule = first.tracing.rule()?;
        let name = rule.derived?;
        let outputs = &world.table(table).layout;
        let mut columns = BTreeSet::new();
        let mut settings = BTreeSet::new();
        let mut written = BTreeSet::new();
        let mut paths = BTreeMap::new();
        for spec in specs {
            let rule = spec.tracing.rule()?;
            rule.derived?;
            (spec.extent == first.extent && spec.rule_table()? == table).then_some(())?;
            for write in &spec.writes {
                let column = write.column;
                (!columns.contains(&column)
                    && world.tables.partition(column).is_none()
                    && outputs.lists(column)
                    && outputs.span(column).width == Width::Whole)
                    .then_some(())?;
                columns.insert(column);
                written.insert(column);
            }
            for read in spec.observed() {
                let path = rule.paths.get(&read.column);
                paths
                    .entry(read.column)
                    .and_modify(|prior| {
                        if *prior != path {
                            *prior = None;
                        }
                    })
                    .or_insert(path);
            }
            settings.extend(spec.configs.iter().copied());
            columns.extend(spec.observed().iter().map(|touch| touch.column));
            let domains = spec.indexes.iter().filter_map(|index| match index.domain {
                Domain::Rows(domain) | Domain::Links(domain) => Some(domain),
                _ => None,
            });
            columns.extend(
                spec.tables
                    .iter()
                    .copied()
                    .chain(domains)
                    .map(|table| ColumnId { table, name: "" }),
            );
        }
        let mut stable = columns.clone();
        let inputs = paths
            .into_iter()
            .filter_map(|(source, path)| {
                let links = path?;
                (!written.contains(&source) && world.tables.partition(source).is_none())
                    .then_some(())?;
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
            settings: settings.into_iter().collect(),
            columns: columns.into_iter().collect(),
            rows,
            previous: Mutex::default(),
            full: AtomicU64::default(),
            sparse: AtomicU64::default(),
            skipped: AtomicU64::default(),
        })
    }

    pub fn available(&self, world: &World) -> bool {
        RuleSnapshot::available(world, &self.settings)
    }

    pub fn idle(&self, world: &World) -> bool {
        let current = self.previous.lock().expect("rule inputs").matches(
            world,
            &self.columns,
            &self.settings,
        );
        if current {
            self.skipped.fetch_add(1, Ordering::Relaxed);
        }
        current
    }

    pub fn prepare(
        &self,
        world: &World,
        keys: u32,
        tiling: Tiling,
        configs: &mut Vec<BoundArgument>,
    ) -> Tiling {
        match &self.rows {
            Some(filter)
                if let FilterPlan::Changed(changes) = FilterPlan::of(filter)
                    && self
                        .previous
                        .lock()
                        .expect("rule settings")
                        .settings_match(world, &self.settings)
                    && keys != 0
                    && world.device.workgroup().is_multiple_of(keys) =>
            {
                changes.prepare(
                    filter,
                    crate::filter::DERIVED_ROWS,
                    world,
                    world.device.workgroup() / keys,
                    tiling,
                    configs,
                )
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
        *self.previous.lock().expect("rule inputs") =
            RuleSnapshot::of(world, &self.columns, &self.settings);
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
            .chain(self.settings.iter().map(ToString::to_string))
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
    pub fn journals(
        self,
        world: &World,
        systems: &[crate::system::SystemInstance],
    ) -> Option<Vec<(Journal, Arc<Log>)>> {
        let table = systems.first()?.spec.visits_all_rows()?;
        let store = world.table(table);
        (store.rows <= (u32::MAX as usize - 4) / 2).then_some(())?;
        let mut columns = BTreeSet::new();
        let mut blocked = BTreeSet::new();
        for system in systems {
            let spec = &system.spec;
            (spec.visits_all_rows() == Some(table)).then_some(())?;
            let rule = spec.tracing.rule()?;
            for write in &spec.writes {
                match self {
                    Self::Full if !rule.conditional.contains(&write.column) => {
                        blocked.insert(write.column);
                    }
                    _ => {
                        columns.insert(write.column);
                    }
                }
            }
        }
        let columns = columns
            .difference(&blocked)
            .copied()
            .filter(|&column| column.table == table && world.tables.partition(column).is_none())
            .collect::<Vec<_>>();
        (!columns.is_empty()).then(|| store.derived.listeners(&columns, store.rows))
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
    fn change_dials(dial: &mut Dial) {
        if dial.id().row() % 2048 == 0 {
            dial.gauge = Ref::<Gauge>::new((dial.gauge.row() + 17) % 513);
        }
    }

    #[model]
    fn move_dials(dial: &mut Dial) {
        dial.gauge = Ref::<Gauge>::new((dial.gauge.row() + 3) % 513);
    }

    #[test]
    fn reverse_indexes_repair_sparse_moves_and_resort_dense_moves_on_gpu() -> Result<()> {
        use crate::index::Partition;
        type DialsByGauge = Partition<dial::gauge>;
        let mut builder = WorldBuilder::default();
        let rows = 16383;
        builder
            .populate::<Gauge>(513, |r, i| r.set_reading(i, i as u32))
            .populate::<Dial>(rows, |r, i| r.set_gauge(i, (i % 513) as u32));
        let mut world = builder.open(8)?;
        let expected = |delta: u32, step: u32| {
            let mut groups = vec![Vec::new(); 513];
            for i in 0..rows as u32 {
                let target = (i + delta + step * u32::from(i % 2048 == 0)) % 513;
                groups[target as usize].push(i);
            }
            groups
        };
        assert_eq!(world.grouped::<DialsByGauge>()?, expected(0, 0));
        let profile = crate::world::DayProfile::of(&mut world, |world| {
            world.play().run(change_dials);
            assert_eq!(world.grouped::<DialsByGauge>()?, expected(0, 17));
            world.play().run(move_dials);
            assert_eq!(world.grouped::<DialsByGauge>()?, expected(3, 17));
            world.play().run(change_dials);
            assert_eq!(world.grouped::<DialsByGauge>()?, expected(3, 34));
            world.check()
        })?;
        let data = serde_json::to_value(profile.submissions(&world.device))?;
        let decisions = data["incremental"].as_array().unwrap();
        assert_eq!(
            decisions
                .iter()
                .filter(|d| d["action"] == "reorder" && d["selected"] == 8)
                .count(),
            2,
            "{decisions:?}"
        );
        assert!(
            decisions
                .iter()
                .any(|d| d["reason"] == "too many changed keys"),
            "{decisions:?}"
        );
        Ok(())
    }

    pub struct Side;

    impl crate::table::Key for Side {
        const COUNT: crate::table::KeyCount = crate::table::KeyCount::Fixed(2);
    }

    #[table]
    pub struct Panel {
        level: u32,
        lamps: Indexed<Side, u32>,
    }

    #[model]
    #[partitioned(panel, side)]
    fn light(panel: &mut Panel, side: At<Side>) {
        let value = panel.view().level();
        panel.lamps[side] = value * 10 + side.index();
    }

    #[model]
    fn adjust_panel(panel: &mut Panel) {
        if panel.id().row() % 7 == 0 {
            panel.level += 1;
        }
    }

    #[test]
    fn demand_follows_pure_producers_across_phases_on_gpu() -> Result<()> {
        use crate::table::ColumnMarker;
        let mut builder = WorldBuilder::default();
        builder.populate::<Gauge>(128, |rows, i| rows.set_reading(i, i as u32));
        let mut world = builder.open(3)?;
        let mut schedule = Schedule::<World>::default();
        schedule.phases(["observe", "close"]);
        schedule.stage("calibrate", calibrate).during("observe");
        schedule.stage("display", display_reading).during("observe");
        schedule.stage("alarm", alarm_level).during("close");
        let compiled = schedule.compile(&world)?;
        let requested = [gauge::alarm::ID];
        compiled.evaluate(&mut world, &requested)?;
        assert_eq!(
            world.read::<Gauge>()?.alarm(5),
            5,
            "{:?}",
            compiled.groups()
        );
        world.play().run(calibrate);
        compiled.evaluate(&mut world, &requested)?;
        assert_eq!(world.read::<Gauge>()?.alarm(5), 8);
        compiled.run_phase("observe", &mut world)?;
        let rows = world.read::<Gauge>()?;
        assert_eq!(rows.alarm(5), 8);
        assert_eq!(rows.display(5), 22);
        world.check()
    }

    #[model]
    fn reset_readings(gauge: &mut Gauge) {
        if gauge.id().row() < 77 {
            gauge.reading += 10;
        }
    }

    #[test]
    fn adaptive_refresh_profiles_contiguous_and_dense_work_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Gauge>(128, |rows, i| rows.set_reading(i, i as u32))
            .populate::<Dial>(2048, |rows, i| rows.set_gauge(i, (i / 16) as u32));
        let mut world = builder.open(9)?;
        world.play().run(synchronize);
        let profile = crate::world::DayProfile::of(&mut world, |world| {
            world
                .play()
                .run(calibrate)
                .run(synchronize)
                .run(synchronize)
                .run(display_reading)
                .run(reset_readings)
                .run(display_reading);
            world.check()
        })?;
        let dials = world.read::<Dial>()?;
        for i in 0..2048 {
            assert_eq!(dials.value(i), (i / 16) as u32 + u32::from(i / 16 == 5));
        }
        let gauges = world.read::<Gauge>()?;
        for i in 0..128 {
            let value = i as u32 + u32::from(i == 5) + 10 * u32::from(i < 77);
            assert_eq!(gauges.display(i), 2 * value + 4 * u32::from(i % 13 == 5));
        }
        let data = serde_json::to_value(profile.submissions(&world.device))?;
        let decisions = data["incremental"].as_array().unwrap();
        assert!(
            decisions
                .iter()
                .any(|d| d["selected"] == 16 && d["visited"] == 16 && d["range_start"] == 80),
            "{decisions:?}"
        );
        assert!(
            decisions
                .iter()
                .any(|d| d["selected"] == 77 && d["visited"] == 128),
            "{decisions:?}"
        );
        assert!(
            decisions
                .iter()
                .any(|d| d["action"] == "hit" && d["visited"] == 0),
            "{decisions:?}"
        );
        Ok(())
    }

    #[test]
    fn partitioned_outputs_refresh_all_keys_of_changed_rows_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Panel>(1031, |r, i| r.set_level(i, i as u32))
            .step(light);
        let mut world = builder.open(21)?;
        world.run(2)?;
        world.play().run(adjust_panel);
        world.advance()?;
        let report = world.execution_plan()?;
        assert!(report.contains("1 full, 1 sparse, 1 skipped"), "{report}");
        let rows = world.read::<Panel>()?;
        for i in 0..1031 {
            let value = (i as u32 + u32::from(i % 7 == 0)) * 10;
            assert_eq!(rows.lamps(i, 0), value);
            assert_eq!(rows.lamps(i, 1), value + 1);
        }
        world.check()
    }

    #[test]
    fn fused_rules_share_the_union_of_changed_rows_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Gauge>(1025, |r, i| r.set_reading(i, i as u32))
            .step(display_reading)
            .step(alarm_level);
        let mut world = builder.open(15)?;
        world.run(2)?;
        world.play().run(calibrate);
        world.advance()?;
        let plan = world.execution_plan()?;
        assert!(
            plan.contains("fused 2 rules") && plan.contains("1 full, 1 sparse, 1 skipped"),
            "{plan}"
        );
        let rows = world.read::<Gauge>()?;
        for i in 0..1025 {
            let alarm = i as u32 + u32::from(i % 127 == 5) + 2 * u32::from(i % 13 == 5);
            assert_eq!(rows.display(i), 2 * alarm);
            assert_eq!(rows.alarm(i), alarm);
        }
        world.check()
    }

    #[crate::calculation]
    fn digit_sum(row: &GaugeView) -> u32 {
        let high = row.reading / 256u32;
        let low = row.reading % 256u32;
        high + low
    }

    #[model]
    fn decode(gauge: &mut Gauge) {
        let start = digit_sum(&gauge.view());
        gauge.display = (gauge.reading & 255u32) + gauge.offset;
        gauge.alarm = (gauge.reading & 255u32) + gauge.offset;
        gauge.offset += 1;
        gauge.sample = start + gauge.offset;
    }

    #[test]
    fn named_calculations_keep_reads_on_the_correct_side_of_a_write_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Gauge>(1025, |rows, i| {
                rows.set_reading(i, u32::MAX - i as u32);
                rows.set_offset(i, i as u32);
            })
            .step(decode);
        let mut world = builder.open(12)?;
        world.advance()?;
        let rows = world.read::<Gauge>()?;
        for i in 0..1025 {
            let initial = u32::MAX - i as u32;
            let before = initial % 256 + i as u32;
            assert_eq!(rows.display(i), before);
            assert_eq!(rows.alarm(i), before);
            assert_eq!(rows.sample(i), initial / 256 + before + 1);
        }
        world.check()
    }

    #[parameters]
    struct Scale {
        factor: u32,
    }

    #[model]
    fn scale_reading(gauge: &mut Gauge, scale: Scale) {
        gauge.display = gauge.reading * scale.factor;
    }

    #[test]
    fn named_reuse_tracks_tuning_overrides_and_dynamic_providers_on_gpu() -> Result<()> {
        use crate::parameters::Parameters;
        use std::sync::{
            Arc,
            atomic::{AtomicU32, Ordering},
        };
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Gauge>(4, |r, i| r.set_reading(i, 2))
            .parameters(Scale { factor: 3 })
            .step(scale_reading);
        let mut world = builder.open(8)?;
        world.run(2)?;
        let report = world.execution_plan()?;
        assert!(report.contains("1 full, 0 sparse, 1 skipped"), "{report}");
        assert_eq!(world.read::<Gauge>()?.display(0), 6);
        world.tune(Scale { factor: 7 });
        world.advance()?;
        assert_eq!(world.read::<Gauge>()?.display(0), 14);
        world.play().tune(Scale { factor: 11 }).run(scale_reading);
        assert_eq!(world.read::<Gauge>()?.display(0), 22);
        world.advance()?;
        assert_eq!(world.read::<Gauge>()?.display(0), 14);
        let factor = Arc::new(AtomicU32::new(13));
        let current = factor.clone();
        world.supply::<Scale>(move || {
            Scale {
                factor: current.load(Ordering::Relaxed),
            }
            .launch()
        });
        world.advance()?;
        assert_eq!(world.read::<Gauge>()?.display(0), 26);
        factor.store(17, Ordering::Relaxed);
        world.advance()?;
        assert_eq!(world.read::<Gauge>()?.display(0), 34);
        world.check()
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

#[cfg(test)]
mod aggregation {
    use crate::{model, prelude::*};
    use anyhow::Result;

    #[table]
    pub struct Branch {
        sales: u64,
    }

    #[table]
    pub struct LineItem {
        branch: Ref<Branch>,
        amount: u32,
        posted: bool,
    }

    #[model]
    fn post(line_item: &mut LineItem) {
        if line_item.id().row() % 4 == 0 {
            line_item.posted = true;
        }
        if line_item.id().row() == 17 {
            line_item.amount += 3;
        }
    }

    #[model]
    fn report(branch: &mut Branch, line_items: &[LineItem]) {
        branch.sales = line_items
            .related(|line_item| line_item.branch)
            .filter(|r| r.posted)
            .map(|r| r.amount as u64)
            .sum::<u64>();
    }

    #[test]
    fn named_filtered_totals_track_edits_without_duplicate_contributions_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Branch>(2, |_, _| {})
            .populate::<LineItem>(1024, |r, i| {
                r.set_branch(i, (i % 2) as u32);
                r.set_amount(i, 4);
                r.set_posted(i, i % 2 == 1);
            })
            .step(report);
        let mut world = builder.open(18)?;
        world.advance()?;
        world.play().run(post).run(report).run(post).run(report);
        world.check()?;
        let totals = world.read::<Branch>()?;
        assert_eq!(totals.sales(0), 1024);
        assert_eq!(totals.sales(1), 2054);
        assert!(
            world
                .execution_plan()?
                .contains("update totals by difference")
        );
        Ok(())
    }
}
