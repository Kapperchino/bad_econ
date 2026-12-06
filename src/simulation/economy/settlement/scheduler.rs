use crate::ledger::{EMPTY, LEG_WORDS, LegLayout, MAX_LEGS};
use crate::simulation::storage::tiles::Words;
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::storage::tiles::{WordStore, WordStoreExpand};
use crate::simulation::system::Members;
use crate::simulation::{
    economy::parameters::SchedulerParameters,
    parallel::{
        self, Reduction,
        search::{Midpoint, SortedProbe, SortedProbeExpand, partition_point},
        sort::MergeRun,
    },
    storage::{
        codes::max_word,
        flags::{
            COMPLETED_WORD, CONTROL_WORDS, DependencyFlag, EventStatus, FaultFlags,
            KernelAuthorization, KernelEventStatus, KernelFaults, PROGRESS_WORD, record_dependency,
        },
        layout::*,
        words::*,
    },
    system::{Kernel, Partitioning},
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SchedulerStage {
    Initialize,
    Merge,
    Dependencies,
    CheckChains,
    Chains,
    Frontier,
    Fold(Tally),
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct ScheduleInput {
    pub balances: Box<[u32]>,
    pub events: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[u32]>,
    pub links: Box<[u32]>,
    pub params: SchedulerParameters,
    #[cube(comptime)]
    pub stage: SchedulerStage,
}

#[derive(CubeType)]
pub(in crate::simulation) struct ScheduleTiles {
    pub balances: Words,
    pub events: Words,
    pub scratch: Words,
    pub control: Box<[u32]>,
    pub links: Words,
    pub params: SchedulerParameters,
    #[cube(comptime)]
    pub stage: SchedulerStage,
}

#[cube]
impl ScheduleTiles {
    pub(in crate::simulation) fn of(input: ScheduleInput) -> ScheduleTiles {
        ScheduleTiles {
            balances: Words::buffer(&input.balances),
            events: Words::buffer(&input.events),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            links: Words::buffer(&input.links),
            params: input.params,
            stage: comptime!(input.stage),
        }
    }
}

pub(in crate::simulation) struct EventScheduling;

#[cube]
impl Kernel for EventScheduling {
    type Input = ScheduleInput;

    fn execute(input: ScheduleInput, space: &Partitioning) {
        let mut input = ScheduleTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                schedule(
                    &mut input.balances,
                    &input.events,
                    &mut input.scratch,
                    &input.control,
                    &mut input.links,
                    &input.params,
                    comptime!(input.stage),
                    &members,
                );
            }
        }
    }
}

#[derive(CubeType, Clone, Copy)]
struct LegScratch {
    total: u32,
}

#[cube]
impl LegScratch {
    fn merged(&self, source: u32, position: u32) -> u32 {
        self.total - source + position
    }

    fn predecessor(&self, leg: u32) -> u32 {
        self.total * ScratchLayout::PREDECESSORS as u32 + leg
    }

    fn status(&self, event: u32) -> u32 {
        self.total * ScratchLayout::STATUSES as u32 + event
    }
}

#[cube]
fn sorted_leg(source: u32, position: u32) -> u32 {
    source + position
}

#[cube]
fn link(#[comptime] word: usize, count: u32, event: u32) -> u32 {
    comptime!(word as u32) * count + event
}

#[cube]
fn leg_word(id: u32, slot: u32) -> u32 {
    (id * MAX_LEGS as u32 + slot) * LEG_WORDS as u32
}

#[cube]
fn coordinate(events: &Words, incidence: u32) -> u32 {
    events.get(incidence * comptime!(LEG_WORDS as u32) + comptime!(LegLayout::COORDINATE as u32))
}
#[cube]
fn before(events: &Words, a: u32, b: u32) -> bool {
    let ca = coordinate(events, a);
    let cb = coordinate(events, b);
    ca < cb || (ca == cb && a < b)
}

#[derive(CubeType)]
struct EventOrder<'a> {
    events: &'a Words,
    order: &'a Words,
    source: u32,
    item: u32,
}

#[cube]
impl<'a> SortedProbe for EventOrder<'a> {
    fn precedes(&self, index: u32) -> bool {
        before(
            self.events,
            self.order.get(sorted_leg(self.source, index)),
            self.item,
        )
    }
}

#[cube]
fn merged_rank<'a>(
    events: &'a Words,
    order: &'a Words,
    source: u32,
    item: u32,
    run: &MergeRun,
) -> u32 {
    let probe = EventOrder::<'a> {
        events,
        order,
        source,
        item,
    };
    partition_point::<EventOrder<'a>>(&probe, run.start, run.stop, comptime!(Midpoint::Sum))
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Tally {
    Chains,
    Frontier,
}

impl Tally {
    const fn progress(self) -> Reduction {
        match self {
            Self::Chains => Reduction::Maximum,
            Self::Frontier => Reduction::Sum,
        }
    }
}

#[cube]
fn successor_leg(count: u32, leg: u32) -> u32 {
    link(comptime!(LinkLayout::SUCCESSORS), count, leg)
}

#[cube]
fn fold_value(total: u32, value: u32, #[comptime] reduction: Reduction) -> u32 {
    match reduction {
        Reduction::Sum => total + value,
        Reduction::Minimum => min(total, value),
        Reduction::Maximum => max(total, value),
    }
}

#[cube]
fn publish_tally(
    links: &mut Words,
    count: u32,
    completed: u32,
    progress: u32,
    #[comptime] tally: Tally,
    members: &Members,
) {
    let completed = parallel::reduce::<u32>(completed, comptime!(Reduction::Sum), members);
    let progress = parallel::reduce::<u32>(progress, comptime!(tally.progress()), members);
    if members.unit == 0 {
        links.set(
            link(LinkLayout::COMPLETED_TALLY, count, members.group),
            completed,
        );
        links.set(
            link(LinkLayout::PROGRESS_TALLY, count, members.group),
            progress,
        );
    }
}

#[cube]
fn fold_tally(
    control: &[u32],
    links: &Words,
    count: u32,
    #[comptime] tally: Tally,
    members: &Members,
) {
    let groups = ceildiv(count, members.width);
    let mut completed = 0u32;
    let mut progress = 0u32;
    let mut group = members.unit;
    while group < groups {
        completed += links.get(link(LinkLayout::COMPLETED_TALLY, count, group));
        progress = fold_value(
            progress,
            links.get(link(LinkLayout::PROGRESS_TALLY, count, group)),
            comptime!(tally.progress()),
        );
        group += members.width;
    }
    let completed = parallel::reduce::<u32>(completed, comptime!(Reduction::Sum), members);
    let progress = parallel::reduce::<u32>(progress, comptime!(tally.progress()), members);
    if members.unit == 0 {
        control.store_word(COMPLETED_WORD, control[COMPLETED_WORD] + completed);
        control.store_word(PROGRESS_WORD, progress);
    }
}

#[cube]
pub fn schedule(
    balances: &mut Words,
    events: &Words,
    scratch: &mut Words,
    control: &[u32],
    links: &mut Words,
    params: &SchedulerParameters,
    #[comptime] stage: SchedulerStage,
    members: &Members,
) {
    let id = members.item;
    let count = params.count;
    let total = count * MAX_LEGS as u32;
    let legs = LegScratch { total };
    match stage {
        SchedulerStage::Initialize => {
            if id < total {
                scratch.set(id, id);
                scratch.set(legs.predecessor(id), NO_PREDECESSOR);
                links.set(successor_leg(count, id), NO_SUCCESSOR);
            }
            if id < count {
                let mut status = KernelEventStatus::new(comptime!(EventStatus::Inactive));
                if events.get(
                    id * comptime!(EVENT_WORDS as u32) + comptime!(LegLayout::COORDINATE as u32),
                ) != EMPTY
                {
                    status.set(comptime!(EventStatus::Pending));
                }
                status.store(scratch, legs.status(id));
            }
            if id < CONTROL_WORDS as u32 {
                control.store_word(id as usize, 0);
            }
        }
        SchedulerStage::Merge => {
            if id < total {
                let source = params.source;
                let run = MergeRun::new(id, params.width, total);
                let item = scratch.get(sorted_leg(source, id));
                let low = merged_rank(events, &*scratch, source, item, &run);
                scratch.set(legs.merged(source, run.target(low)), item);
            }
        }
        SchedulerStage::Dependencies => {
            if id > 0 && id < total {
                let previous = scratch.get(sorted_leg(params.source, id - 1));
                let current = scratch.get(sorted_leg(params.source, id));
                if coordinate(events, current) != EMPTY
                    && coordinate(events, previous) == coordinate(events, current)
                {
                    scratch.set(legs.predecessor(current), previous / MAX_LEGS as u32);
                    links.set(successor_leg(count, previous), current / MAX_LEGS as u32);
                }
            }
        }
        SchedulerStage::CheckChains => {
            if id < count {
                let mut first = max_word();
                let mut last = 0u32;
                let mut successor = max_word();
                let mut latest = 0u32;
                for slot in 0..MAX_LEGS as u32 {
                    let leg = id * MAX_LEGS as u32 + slot;
                    let prior = scratch.get(legs.predecessor(leg));
                    first = min(first, prior);
                    last = max(last, select(prior != NO_PREDECESSOR, prior, 0u32));
                    let next = links.get(successor_leg(count, leg));
                    successor = min(successor, next);
                    latest = max(latest, select(next != NO_SUCCESSOR, next, 0u32));
                }
                links.set(link(LinkLayout::FIRST_PREDECESSOR, count, id), first);
                links.set(link(LinkLayout::SUCCESSOR, count, id), successor);
                if first != NO_PREDECESSOR && first != last {
                    record_dependency(control, comptime!(DependencyFlag::MultiplePredecessors));
                }
                if successor != NO_SUCCESSOR && successor != latest {
                    record_dependency(control, comptime!(DependencyFlag::MultipleSuccessors));
                }
            }
        }
        SchedulerStage::Chains => {
            let mut depth = 0u32;
            if id < count {
                let status = KernelEventStatus::load(scratch, legs.status(id));
                if links.get(link(LinkLayout::FIRST_PREDECESSOR, count, id)) == NO_PREDECESSOR
                    && status.contains(comptime!(EventStatus::Pending))
                {
                    let mut event = id;
                    while event != NO_SUCCESSOR {
                        apply::<Words>(balances, events, control, event)
                            .store(scratch, legs.status(event));
                        event = links.get(link(LinkLayout::SUCCESSOR, count, event));
                        depth += 1;
                    }
                }
            }
            publish_tally(
                links,
                count,
                depth,
                depth,
                comptime!(Tally::Chains),
                members,
            );
        }
        SchedulerStage::Frontier => {
            let mut posted = 0u32;
            let mut pending = 0u32;
            if id < count {
                let old = legs.status(params.status_offset);
                let next = legs.status(count - params.status_offset);
                let mut status = KernelEventStatus::load(scratch, old + id);
                if status.contains(comptime!(EventStatus::Pending)) {
                    let mut ready = true;
                    for slot in 0..MAX_LEGS as u32 {
                        let predecessor =
                            scratch.get(legs.predecessor(id * MAX_LEGS as u32 + slot));
                        if predecessor != NO_PREDECESSOR {
                            let prior = KernelEventStatus::load(scratch, old + predecessor);
                            ready = ready && !prior.contains(comptime!(EventStatus::Pending));
                        }
                    }
                    if ready {
                        status.replace(apply::<Words>(balances, events, control, id));
                        posted = 1;
                    }
                }
                status.store(scratch, next + id);
                pending = u32::cast_from(status.contains(comptime!(EventStatus::Pending)));
            }
            publish_tally(
                links,
                count,
                posted,
                pending,
                comptime!(Tally::Frontier),
                members,
            );
        }
        SchedulerStage::Fold(tally) => fold_tally(control, &*links, count, tally, members),
    }
}

#[cube]
pub(in crate::simulation) fn apply<S: WordStore>(
    balances: &mut Words,
    events: &S,
    control: &[u32],
    id: u32,
) -> KernelEventStatus {
    settle::<S>(balances, events, control, id, 0, 1, comptime!(Posting::All))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::simulation) enum Posting {
    All,
    CheckActor,
    CheckAll,
    ApplyActor,
}

#[cube]
pub(in crate::simulation) fn settle<S: WordStore>(
    balances: &mut Words,
    events: &S,
    control: &[u32],
    id: u32,
    actor: u32,
    actors: u32,
    #[comptime] posting: Posting,
) -> KernelEventStatus {
    let mut valid = true;
    let mut faults = KernelFaults::none();
    let mut after = Array::<u32>::new(MAX_LEGS * TICK_WORDS);
    for slot in 0..MAX_LEGS as u32 {
        let base = leg_word(id, slot);
        let cell = events.word(base + comptime!(LegLayout::COORDINATE as u32));
        let relevant = comptime!(posting == Posting::All || posting == Posting::CheckAll)
            || cell % actors == actor;
        if cell != EMPTY && relevant {
            if cell < balances.len() as u32 / TICK_WORDS as u32 {
                let balance = load(balances, cell);
                let debit = ticks(
                    events.word(base + comptime!(LegLayout::DEBIT_LOW as u32)),
                    events.word(base + comptime!(LegLayout::DEBIT_HIGH as u32)),
                );
                let credit = ticks(
                    events.word(base + comptime!(LegLayout::CREDIT_LOW as u32)),
                    events.word(base + comptime!(LegLayout::CREDIT_HIGH as u32)),
                );
                let guard = ticks(
                    events.word(base + comptime!(LegLayout::GUARD_LOW as u32)),
                    events.word(base + comptime!(LegLayout::GUARD_HIGH as u32)),
                );
                let funded = !lt(balance, debit);
                valid = valid && funded;
                let authorization = KernelAuthorization::load(
                    events.word(base + comptime!(LegLayout::AUTHORIZATION as u32)),
                );
                valid = valid && authorization.permits(balance, guard);
                if funded {
                    let proposed = plus(minus(balance, debit), credit);
                    after[(slot * TICK_WORDS as u32) as usize] = proposed.value.extract(LOW_WORD);
                    after[(slot * TICK_WORDS as u32 + 1) as usize] =
                        proposed.value.extract(HIGH_WORD);
                    faults.insert(proposed.faults);
                }
            } else {
                faults.insert(KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)));
            }
        }
    }
    let status = KernelEventStatus::decide(valid, faults, control);
    if comptime!(posting != Posting::CheckActor && posting != Posting::CheckAll)
        && status.contains(comptime!(EventStatus::Accepted))
    {
        for slot in 0..MAX_LEGS as u32 {
            let cell = events.word(leg_word(id, slot) + comptime!(LegLayout::COORDINATE as u32));
            let relevant = comptime!(posting == Posting::All || posting == Posting::CheckAll)
                || cell % actors == actor;
            if cell != EMPTY && relevant {
                store(
                    balances,
                    cell,
                    ticks(
                        after[(slot * TICK_WORDS as u32) as usize],
                        after[(slot * TICK_WORDS as u32 + 1) as usize],
                    ),
                );
            }
        }
    }
    status
}
