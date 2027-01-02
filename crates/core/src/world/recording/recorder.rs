use super::{
    Author, Entry, Event, Lens, Witnesses,
    entry::walked,
    lens::{Cell, Keys, Looking, Tally},
};
use crate::{
    fault::{FaultAudit, FaultAuditLaunch, FaultKinds, FaultMark},
    schedule::Driver,
    table::ColumnId,
    world::{Version, World, day::Balance},
};
use anyhow::{Context, Result};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::{
    Device,
    gpu::{
        device::WordRange,
        ledger::{self, Transfer},
        profiling::{Observed, Observer, Occurrence},
        tensor::same_buffer,
    },
    system::{AccessScope, AsBufferArg, BoundArgument, Cast},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

const CONTENT_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const CONTENT_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    Phase,
    Stage,
}

impl Scope {
    fn label(self) -> ledger::Scope {
        match self {
            Self::Phase => ledger::Scope::Phase,
            Self::Stage => ledger::Scope::Stage,
        }
    }
}

pub(crate) struct Span {
    scope: Scope,
    name: String,
    began: Instant,
    outer: Option<String>,
}

struct Raise {
    fault: &'static str,
    mark: Option<FaultMark>,
}

struct FaultWatch {
    device: Device,
    faults: GpuBuffer,
    kinds: FaultKinds,
    held: Vec<u32>,
    marks: GpuBuffer,
}

impl FaultWatch {
    fn over(world: &World) -> Self {
        let kinds = world.fault_kinds.clone();
        Self {
            device: world.device.clone(),
            faults: world.faults.clone(),
            held: vec![0; kinds.words()],
            marks: world.device.tensor(&FaultMark::blank(&kinds)),
            kinds,
        }
    }

    fn argument(&self) -> BoundArgument {
        let marks = FaultAuditLaunch::marking(self.marks.buffer_arg());
        BoundArgument::new::<FaultAudit>("", marks).spare(&self.device)
    }

    fn look(&mut self) -> Result<Vec<Raise>> {
        let blank = FaultMark::blank(&self.kinds);
        let span = self.kinds.span();
        let [seen, marks] = self.device.read_ranges([
            WordRange {
                tensor: &self.faults,
                start: span.start,
                words: span.len(),
            },
            WordRange::prefix(&self.marks, blank.len()),
        ])?;
        FaultMark::answered(&marks)
            .then_some(())
            .context("the GPU dropped the launch and returned zeros")?;
        let fresh = seen.iter().zip(&self.held);
        let raised = self
            .kinds
            .listed()
            .iter()
            .zip(fresh)
            .zip(FaultMark::all(&marks))
            .filter(|((_, (seen, held)), mark)| **seen != 0 && (**held == 0 || mark.is_some()))
            .map(|((fault, _), mark)| Raise {
                fault: fault.name(),
                mark,
            })
            .collect();
        if marks != blank {
            self.device.write(&self.marks, &blank);
        }
        self.held = seen;
        Ok(raised)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Contact {
    #[default]
    Answering,
    Lost,
}

struct Sighting {
    entry: usize,
    mark: FaultMark,
}

#[derive(Default)]
struct Session {
    entries: Vec<Entry>,
    day: u32,
    phase: Option<String>,
    stage: Option<String>,
    system: String,
    serving: Vec<Cast>,
    sightings: Vec<Sighting>,
    watched: Vec<FaultWatch>,
    cells: BTreeMap<Cell, Option<Vec<u32>>>,
    balances: BTreeMap<Balance, i128>,
    contact: Contact,
    kept: BTreeSet<&'static str>,
}

impl Session {
    fn author(&self) -> Author {
        Author::of(&self.system, &self.serving)
    }

    fn writers(&self, column: ColumnId) -> Vec<String> {
        self.serving
            .iter()
            .map(|cast| &cast.spec)
            .filter(|spec| {
                let gifts = spec.gifts.iter().map(|gift| gift.column);
                let mut written = spec.writes.iter().map(|touch| touch.column).chain(gifts);
                spec.scope == AccessScope::Everything || written.any(|held| held == column)
            })
            .map(|spec| spec.name.to_string())
            .collect()
    }

    fn watch(&mut self, world: &World) {
        let known = |watch: &FaultWatch| same_buffer(&watch.faults, &world.faults);
        if !self.watched.iter().any(known) {
            let watch = world.device.meter.aside(|| FaultWatch::over(world));
            self.watched.push(watch);
        }
    }

    fn raise(&mut self, raise: Raise, now: Duration) {
        if let Some(mark) = raise.mark {
            self.sightings.push(Sighting {
                entry: self.entries.len(),
                mark,
            });
        }
        let event = Event::Raised {
            by: self.author(),
            fault: raise.fault.to_string(),
            witnesses: None,
        };
        self.note(event, now, Duration::ZERO);
    }

    fn note(&mut self, event: Event, began: Duration, took: Duration) {
        self.entries.push(Entry {
            day: self.day,
            phase: self.phase.clone(),
            stage: self.stage.clone(),
            began,
            took,
            event,
        });
    }

    fn slot(&mut self, scope: Scope) -> &mut Option<String> {
        match scope {
            Scope::Phase => &mut self.phase,
            Scope::Stage => &mut self.stage,
        }
    }
}

pub(crate) struct Recorder {
    lens: Lens,
    opened: Instant,
    session: Mutex<Session>,
}

pub(crate) fn recorded<C: Driver>(
    context: &mut C,
    scope: Scope,
    name: impl Fn() -> String,
    work: impl FnOnce(&mut C) -> Result<()>,
) -> Result<()> {
    let meter = context.world().device.meter.clone();
    let work = || match Recorder::on(&context.world().device) {
        None => work(context),
        Some(recorder) => {
            let span = recorder.enter(scope, name(), context.world());
            let outcome = work(context);
            recorder.leave(span, &outcome);
            outcome
        }
    };
    meter.within(scope.label(), &name, work)
}

fn contents(world: &World, columns: &BTreeSet<ColumnId>) -> Result<BTreeMap<String, u64>> {
    let seating = world.tables.seating();
    let held = columns
        .iter()
        .copied()
        .filter(|column| !seating.contains(column.table))
        .filter(|&column| world.tables.homes(column).next().is_some())
        .collect::<Vec<_>>();
    let mut readings = world.read_columns(Version::Live, &held)?;
    Ok(held
        .iter()
        .map(|column| column.table)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|name| readings.mirror(name))
        .flat_map(|mirror| {
            let strips = mirror.layout.strips();
            strips.fold(BTreeMap::new(), |mut contents, (span, key)| {
                let hash = contents
                    .entry(span.column.to_string())
                    .or_insert(CONTENT_BASIS);
                *hash = mirror
                    .strip(span.column, key)
                    .iter()
                    .fold(*hash, |hash, &word| {
                        (hash ^ u64::from(word)).wrapping_mul(CONTENT_PRIME)
                    });
                contents
            })
        })
        .collect())
}

fn row_cells(world: &World, cast: &Cast, row: usize) -> Result<BTreeMap<String, String>> {
    let spec = &cast.spec;
    let name = walked(spec.extent);
    let table = world.tables.get(name).filter(|table| row < table.rows);
    let listed = match spec.scope {
        AccessScope::Everything => world.tables.columns(name),
        AccessScope::Listed | AccessScope::Reads => {
            let touches = spec.reads.iter().chain(&spec.writes);
            touches
                .map(|touch| touch.column)
                .filter(|column| column.table == name)
                .collect()
        }
    };
    let columns = listed.into_iter().collect::<Vec<_>>();
    match (table, columns.is_empty()) {
        (None, _) | (_, true) => Ok(BTreeMap::new()),
        (Some(table), false) => {
            let mirror = world.read_columns(Version::Live, &columns)?.mirror(name);
            let strips = mirror.layout.strips();
            Ok(strips
                .filter_map(|(span, key)| {
                    let width = span.words as usize;
                    let words = &mirror.strip(span.column, key)[row * width..(row + 1) * width];
                    let keys = Keys::of(span);
                    let told = keys == Keys::One || words.iter().any(|&word| word != 0);
                    let column = table.schema.column(span.column).filter(|_| told)?;
                    let cell = Cell {
                        column: span.column,
                        key,
                        keys,
                        row,
                    };
                    Some((cell.name(), (column.show)(words)))
                })
                .collect())
        }
    }
}

impl Recorder {
    pub fn on(device: &Device) -> Option<Arc<Self>> {
        device.meter.observer()
    }

    pub fn open(lens: Lens, world: &World) -> Result<Self> {
        let cells = lens
            .cells(world)?
            .into_iter()
            .map(|cell| Ok((cell, cell.words(world)?)))
            .collect::<Result<_>>()?;
        let mut session = Session {
            day: world.moment.day,
            system: "the program".to_string(),
            cells,
            ..Session::default()
        };
        match lens.faults {
            Looking::Away => {}
            Looking::Closely => session.watch(world),
        }
        let recorder = Self {
            lens,
            opened: Instant::now(),
            session: Mutex::new(session),
        };
        let columns = recorder.lens.tallies.iter().map(|tally| tally.column);
        recorder.follow_tallies(&mut recorder.session(), world, &columns.collect())?;
        Ok(recorder)
    }

    pub fn close(&self) -> Vec<Entry> {
        let mut session = self.session();
        session.watched.clear();
        std::mem::take(&mut session.entries)
    }

    fn session(&self) -> MutexGuard<'_, Session> {
        self.session.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn since_opening(&self, moment: Instant) -> Duration {
        moment.saturating_duration_since(self.opened)
    }

    fn now(&self) -> Duration {
        self.since_opening(Instant::now())
    }

    pub fn enter(&self, scope: Scope, name: String, world: &World) -> Span {
        let mut session = self.session();
        session.day = world.moment.day;
        session
            .kept
            .extend(world.kept().map(|table| table.schema.name));
        Span {
            scope,
            outer: session.slot(scope).replace(name.clone()),
            name,
            began: Instant::now(),
        }
    }

    pub fn leave(&self, span: Span, outcome: &Result<()>) {
        let Span {
            scope,
            name,
            began,
            outer,
        } = span;
        let mut session = self.session();
        let event = match (scope, outcome) {
            (Scope::Stage, Err(error)) => {
                let message = format!("{error:#}");
                let failed = Event::Failed { message };
                session.note(failed, self.now(), Duration::ZERO);
                Event::Stage { name }
            }
            (Scope::Stage, Ok(())) => Event::Stage { name },
            (Scope::Phase, _) => Event::Phase { name },
        };
        session.note(event, self.since_opening(began), began.elapsed());
        *session.slot(scope) = outer;
    }

    pub fn hosting(&self, world: &World, casts: &[Cast]) {
        let mut session = self.session();
        session.day = world.moment.day;
        session.serving = casts.to_vec();
        match (self.lens.faults, session.contact) {
            (Looking::Closely, Contact::Answering) => session.watch(world),
            _ => {}
        }
    }

    pub fn witness(&self, world: &World) -> Option<BoundArgument> {
        let session = self.session();
        let mut watched = session.watched.iter();
        watched
            .find(|watch| same_buffer(&watch.faults, &world.faults))
            .map(FaultWatch::argument)
    }

    pub fn hosted(&self, world: &World) {
        let mut session = self.session();
        let sightings = std::mem::take(&mut session.sightings);
        sightings.into_iter().for_each(|Sighting { entry, mark }| {
            let named = session
                .serving
                .iter()
                .filter(|cast| mark.names(cast.spec.name));
            let named = named.cloned().collect::<Vec<_>>();
            let found = named.first().map(|cast| Witnesses {
                locations: named
                    .iter()
                    .map(|cast| cast.spec.location.to_string())
                    .collect(),
                systems: named
                    .iter()
                    .map(|cast| cast.spec.name.to_string())
                    .collect(),
                rows_of: walked(cast.spec.extent).to_string(),
                first: mark.first,
                count: mark.count,
                cells: world
                    .device
                    .meter
                    .aside(|| row_cells(world, cast, mark.first as usize))
                    .unwrap_or_default(),
            });
            if let Event::Raised { witnesses, .. } = &mut session.entries[entry].event {
                *witnesses = found;
            }
        });
        session.serving.clear();
    }

    pub fn wrote(&self, world: &World, columns: &BTreeSet<ColumnId>) {
        let mut session = self.session();
        session.day = world.moment.day;
        match session.contact {
            Contact::Lost => {}
            Contact::Answering => {
                let meter = &world.device.meter;
                let outcome = meter.aside(|| {
                    self.follow_cells(&mut session, world, columns)?;
                    self.follow_tallies(&mut session, world, columns)?;
                    self.follow_contents(&mut session, world, columns)?;
                    self.follow_balances(&mut session, world, columns)
                });
                if let Err(error) = outcome {
                    self.lose(&mut session, &error);
                }
            }
        }
    }

    pub fn rewound(&self, world: &World) {
        let mut session = self.session();
        session.day = world.moment.day;
        session.note(Event::Rewound, self.now(), Duration::ZERO);
        session.system = "the rewind".to_string();
        session.balances.clear();
    }

    fn lose(&self, session: &mut Session, error: &anyhow::Error) {
        let event = Event::Lost {
            by: session.author(),
            message: format!("{error:#}"),
        };
        session.note(event, self.now(), Duration::ZERO);
        session.contact = Contact::Lost;
        session.watched.clear();
    }

    fn follow_cells(
        &self,
        session: &mut Session,
        world: &World,
        columns: &BTreeSet<ColumnId>,
    ) -> Result<()> {
        let followed = session.cells.keys().copied();
        let followed = followed.filter(|cell| columns.contains(&cell.column));
        followed
            .collect::<Vec<_>>()
            .into_iter()
            .try_for_each(|cell| {
                let after = cell.words(world)?;
                let before = session.cells.insert(cell, after.clone()).flatten();
                if before != after {
                    let shown = |words: Option<Vec<u32>>| cell.shown(world, &words?);
                    let event = Event::Changed {
                        by: session.author(),
                        cell: cell.to_string(),
                        before: shown(before),
                        after: shown(after),
                    };
                    session.note(event, self.now(), Duration::ZERO);
                }
                Ok(())
            })
    }

    fn follow_tallies(
        &self,
        session: &mut Session,
        world: &World,
        columns: &BTreeSet<ColumnId>,
    ) -> Result<()> {
        let tallies = self.lens.tallies.iter();
        let touched = tallies
            .filter(|tally| columns.contains(&tally.column))
            .collect::<Vec<_>>();
        let totals = Tally::totals(&touched, world)?;
        touched.into_iter().zip(totals).for_each(|(tally, total)| {
            let event = Event::Tallied {
                writers: session.writers(tally.column),
                cell: tally.to_string(),
                total,
            };
            session.note(event, self.now(), Duration::ZERO);
        });
        Ok(())
    }

    fn follow_contents(
        &self,
        session: &mut Session,
        world: &World,
        columns: &BTreeSet<ColumnId>,
    ) -> Result<()> {
        let contents = match self.lens.contents {
            Looking::Away => BTreeMap::new(),
            Looking::Closely => {
                let kept = columns.iter().copied();
                let kept = kept.filter(|column| session.kept.contains(column.table));
                contents(world, &kept.collect())?
            }
        };
        if !contents.is_empty() {
            let by = session.author();
            session.note(Event::Wrote { by, contents }, self.now(), Duration::ZERO);
        }
        Ok(())
    }

    fn follow_balances(
        &self,
        session: &mut Session,
        world: &World,
        columns: &BTreeSet<ColumnId>,
    ) -> Result<()> {
        let touched = !world.policies.tallied().is_disjoint(columns);
        let balances = match (self.lens.balances, &session.stage) {
            (Looking::Closely, Some(_)) if touched => world.balances()?,
            _ => BTreeMap::new(),
        };
        balances.into_iter().for_each(|(balance, after)| {
            let before = session.balances.insert(balance, after).unwrap_or(0);
            if before != after {
                let event = Event::Unbalanced {
                    by: session.author(),
                    quantity: balance.quantity.to_string(),
                    key: balance.key,
                    before,
                    after,
                };
                session.note(event, self.now(), Duration::ZERO);
            }
        });
        Ok(())
    }

    fn look(&self, session: &mut Session) {
        let watched = &mut session.watched;
        let meter = watched.first().map(|watch| watch.device.meter.clone());
        let looked = meter.map(|meter| {
            meter.aside(|| {
                let raises = watched.iter_mut().map(FaultWatch::look);
                raises.collect::<Result<Vec<_>>>()
            })
        });
        match looked {
            None => {}
            Some(Ok(raises)) => raises
                .into_iter()
                .flatten()
                .for_each(|raise| session.raise(raise, self.now())),
            Some(Err(error)) => self.lose(session, &error),
        }
    }
}

impl Observer for Recorder {
    fn observe(&self, observed: Observed) {
        let Observed {
            occurrence,
            began,
            took,
        } = observed;
        let began = self.since_opening(began);
        let mut session = self.session();
        match occurrence {
            Occurrence::Launch {
                system,
                groups,
                elapsed,
            } => {
                session.system = system;
                let event = Event::Launch {
                    by: session.author(),
                    groups,
                    device: elapsed,
                };
                session.note(event, began, took);
                self.look(&mut session);
            }
            Occurrence::Transfer(Transfer::Read { bytes }) => {
                session.note(Event::Read { bytes }, began, took);
            }
            Occurrence::Transfer(Transfer::Write { bytes }) => {
                session.system = "a host write".to_string();
                session.note(Event::Write { bytes }, began, took);
            }
            Occurrence::Transfer(Transfer::Sync) => session.note(Event::Sync, began, took),
        }
    }
}
