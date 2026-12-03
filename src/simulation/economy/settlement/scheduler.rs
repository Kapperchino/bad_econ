use crate::ledger::{EMPTY, LEG_WORDS, LegLayout, MAX_LEGS};
use crate::simulation::{
    economy::parameters::SchedulerParameters,
    parallel::{
        search::{Midpoint, SortedProbe, SortedProbeExpand, partition_point},
        sort::MergeRun,
    },
    storage::{
        flags::{
            COMPLETED_WORD, CONTROL_WORDS, DependencyFlag, EventStatus, FaultFlags,
            KernelAuthorization, KernelEventStatus, KernelFaults, PROGRESS_WORD, record_dependency,
        },
        layout::*,
        words::*,
    },
    system::Kernel,
};
use cubecl::prelude::*;

#[enumflags2::bitflags]
#[repr(u32)]
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SchedulerStage {
    Initialize,
    Merge,
    Dependencies,
    CheckChains,
    Chains,
    Clear,
    Frontier,
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct ScheduleInput {
    pub balances: Box<[u32]>,
    pub events: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub links: Box<[Atomic<u32>]>,
    pub params: SchedulerParameters,
    #[cube(comptime)]
    pub stage: SchedulerStage,
}

pub(in crate::simulation) struct EventScheduling;

#[cube]
impl Kernel for EventScheduling {
    type Input = ScheduleInput;

    fn execute(mut input: ScheduleInput) {
        schedule(
            &mut input.balances,
            &input.events,
            &mut input.scratch,
            &input.control,
            &input.links,
            input.params,
            comptime!(input.stage),
        );
    }
}

#[cube]
fn coordinate(events: &[u32], incidence: u32) -> u32 {
    events[incidence as usize * LEG_WORDS + LegLayout::COORDINATE]
}
#[cube]
fn before(events: &[u32], a: u32, b: u32) -> bool {
    let ca = coordinate(events, a);
    let cb = coordinate(events, b);
    ca < cb || (ca == cb && a < b)
}

#[derive(CubeType)]
struct EventOrder<'a> {
    events: &'a [u32],
    order: &'a [u32],
    source: u32,
    item: u32,
}

#[cube]
impl<'a> SortedProbe for EventOrder<'a> {
    fn precedes(&self, index: u32) -> bool {
        before(
            self.events,
            self.order[(self.source + index) as usize],
            self.item,
        )
    }
}

#[cube]
fn merged_rank<'a>(
    events: &'a [u32],
    order: &'a [u32],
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

#[allow(
    clippy::collapsible_if,
    reason = "Guard the storage read before indexing a partial workgroup"
)]
#[cube]
pub fn schedule(
    balances: &mut [u32],
    events: &[u32],
    scratch: &mut [u32],
    control: &[Atomic<u32>],
    links: &[Atomic<u32>],
    params: SchedulerParameters,
    #[comptime] stage: SchedulerStage,
) {
    let id = ABSOLUTE_POS as u32;
    let count = params.count;
    let total = count * MAX_LEGS as u32;
    match stage {
        SchedulerStage::Initialize => {
            if id < total {
                scratch[id as usize] = id;
                scratch[(total * ScratchLayout::PREDECESSORS as u32 + id) as usize] =
                    NO_PREDECESSOR;
            }
            if id < count {
                let mut status = KernelEventStatus::new(comptime!(EventStatus::Inactive));
                if events[id as usize * EVENT_WORDS + LegLayout::COORDINATE] != EMPTY {
                    status.set(comptime!(EventStatus::Pending));
                }
                status.store(scratch, total * ScratchLayout::STATUSES as u32 + id);
                links[LinkLayout::FIRST_PREDECESSOR * count as usize + id as usize]
                    .store(NO_PREDECESSOR);
                links[LinkLayout::LAST_PREDECESSOR * count as usize + id as usize].store(0);
                links[LinkLayout::SUCCESSOR * count as usize + id as usize].store(NO_SUCCESSOR);
            }
            if id < CONTROL_WORDS as u32 {
                control[id as usize].store(0);
            }
        }
        SchedulerStage::Merge => {
            if id < total {
                let source = params.source;
                let run = MergeRun::new(id, params.width, total);
                let item = scratch[(source + id) as usize];
                let low = merged_rank(events, &*scratch, source, item, &run);
                scratch[(total - source + run.target(low)) as usize] = item;
            }
        }
        SchedulerStage::Dependencies => {
            if id > 0 && id < total {
                let previous = scratch[(params.source + id - 1) as usize];
                let current = scratch[(params.source + id) as usize];
                if coordinate(events, current) != EMPTY
                    && coordinate(events, previous) == coordinate(events, current)
                {
                    scratch[(total * ScratchLayout::PREDECESSORS as u32 + current) as usize] =
                        previous / MAX_LEGS as u32;
                    let prior = previous / MAX_LEGS as u32;
                    let event = current / MAX_LEGS as u32;
                    links[LinkLayout::FIRST_PREDECESSOR * count as usize + event as usize]
                        .fetch_min(prior);
                    links[LinkLayout::LAST_PREDECESSOR * count as usize + event as usize]
                        .fetch_max(prior);
                    let old = links[LinkLayout::SUCCESSOR * count as usize + prior as usize]
                        .exchange(event);
                    if old != NO_SUCCESSOR && old != event {
                        record_dependency(control, comptime!(DependencyFlag::MultipleSuccessors));
                    }
                }
            }
        }
        SchedulerStage::CheckChains => {
            if id < count {
                let low =
                    links[LinkLayout::FIRST_PREDECESSOR * count as usize + id as usize].load();
                let high =
                    links[LinkLayout::LAST_PREDECESSOR * count as usize + id as usize].load();
                if low != NO_PREDECESSOR && low != high {
                    record_dependency(control, comptime!(DependencyFlag::MultiplePredecessors));
                }
            }
        }
        SchedulerStage::Chains => {
            if id < count {
                let status =
                    KernelEventStatus::load(scratch, total * ScratchLayout::STATUSES as u32 + id);
                if links[LinkLayout::FIRST_PREDECESSOR * count as usize + id as usize].load()
                    == NO_PREDECESSOR
                    && status.contains(comptime!(EventStatus::Pending))
                {
                    let mut event = id;
                    let mut depth = 0u32;
                    while event != NO_SUCCESSOR {
                        post(balances, events, control, event)
                            .store(scratch, total * ScratchLayout::STATUSES as u32 + event);
                        event =
                            links[LinkLayout::SUCCESSOR * count as usize + event as usize].load();
                        depth += 1;
                    }
                    control[PROGRESS_WORD].fetch_max(depth);
                }
            }
        }
        SchedulerStage::Clear => {
            if id == 0 {
                control[PROGRESS_WORD].store(0);
            }
        }
        SchedulerStage::Frontier => {
            if id < count {
                let old = total * ScratchLayout::STATUSES as u32 + params.status_offset;
                let next = total * ScratchLayout::STATUSES as u32 + count - params.status_offset;
                let mut status = KernelEventStatus::load(scratch, old + id);
                if status.contains(comptime!(EventStatus::Pending)) {
                    let mut ready = true;
                    for slot in 0..MAX_LEGS as u32 {
                        let predecessor = scratch[(total * ScratchLayout::PREDECESSORS as u32
                            + id * MAX_LEGS as u32
                            + slot) as usize];
                        if predecessor != NO_PREDECESSOR {
                            let prior = KernelEventStatus::load(scratch, old + predecessor);
                            ready = ready && !prior.contains(comptime!(EventStatus::Pending));
                        }
                    }
                    if ready {
                        status.replace(post(balances, events, control, id));
                    }
                }
                status.store(scratch, next + id);
                if status.contains(comptime!(EventStatus::Pending)) {
                    control[PROGRESS_WORD].fetch_add(1);
                }
            }
        }
    }
}

#[cube]
pub(in crate::simulation) fn post(
    balances: &mut [u32],
    events: &[u32],
    control: &[Atomic<u32>],
    id: u32,
) -> KernelEventStatus {
    control[COMPLETED_WORD].fetch_add(1);
    apply(balances, events, control, id)
}

#[cube]
pub(in crate::simulation) fn apply(
    balances: &mut [u32],
    events: &[u32],
    control: &[Atomic<u32>],
    id: u32,
) -> KernelEventStatus {
    settle(balances, events, control, id, 0, 1, comptime!(Posting::All))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::simulation) enum Posting {
    All,
    CheckActor,
    CheckAll,
    ApplyActor,
}

#[cube]
pub(in crate::simulation) fn settle(
    balances: &mut [u32],
    events: &[u32],
    control: &[Atomic<u32>],
    id: u32,
    actor: u32,
    actors: u32,
    #[comptime] posting: Posting,
) -> KernelEventStatus {
    let mut valid = true;
    let mut faults = KernelFaults::none();
    let mut after = Array::<u32>::new(MAX_LEGS * TICK_WORDS);
    for slot in 0..MAX_LEGS as u32 {
        let base = (id * MAX_LEGS as u32 + slot) * LEG_WORDS as u32;
        let cell = events[base as usize + LegLayout::COORDINATE];
        let relevant = comptime!(posting == Posting::All || posting == Posting::CheckAll)
            || cell % actors == actor;
        if cell != EMPTY && relevant {
            if cell < balances.len() as u32 / TICK_WORDS as u32 {
                let balance = load(balances, cell);
                let debit = ticks(
                    events[base as usize + LegLayout::DEBIT_LOW],
                    events[base as usize + LegLayout::DEBIT_HIGH],
                );
                let credit = ticks(
                    events[base as usize + LegLayout::CREDIT_LOW],
                    events[base as usize + LegLayout::CREDIT_HIGH],
                );
                let guard = ticks(
                    events[base as usize + LegLayout::GUARD_LOW],
                    events[base as usize + LegLayout::GUARD_HIGH],
                );
                let funded = !lt(balance, debit);
                valid = valid && funded;
                let authorization =
                    KernelAuthorization::load(events[base as usize + LegLayout::AUTHORIZATION]);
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
    let mut status = KernelEventStatus::new(comptime!(EventStatus::Rejected));
    if valid {
        status.set(comptime!(EventStatus::Accepted));
    }
    if !faults.is_empty() {
        status.set(comptime!(EventStatus::Faulted));
        faults.record(control);
    }
    if comptime!(posting != Posting::CheckActor && posting != Posting::CheckAll)
        && status.contains(comptime!(EventStatus::Accepted))
    {
        for slot in 0..MAX_LEGS as u32 {
            let cell = events[((id * MAX_LEGS as u32 + slot) * LEG_WORDS as u32) as usize];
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
