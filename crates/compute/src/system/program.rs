use super::{
    AccessScope, BoundArgument, Cast, ConfigId, DISPATCH_WORDS, LaneMode, Lanes, Members, Stage,
    StageInput, System, SystemHandle, SystemSpec, Writers, dispatch::Dispatched,
    stage::group_count, tiling::count_binding,
};
use crate::GpuBuffer;
use crate::runtime::Grid;
use crate::{
    Device,
    capabilities::{SIMDGROUP_WIDTH, SharedMemory},
    gpu::{device::MAX_WORKGROUP_SIZE, profiling::Workload},
    parallel::{
        crew::hand_over,
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::{tiles::Words, words::ceildiv},
    system::AsBufferArg,
};
use bad_econ_compute::kernel::prelude::*;
use std::sync::Arc;

const FUSED_WIDTH: u32 = MAX_WORKGROUP_SIZE;
const FUSED_THREADS: usize = 2 * FUSED_WIDTH as usize;
const MOST_CALLED: usize = u16::MAX as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Work {
    Items,
    Teams,
    Crews,
}

impl Work {
    pub fn over_rows(lanes: Lanes) -> Self {
        match lanes {
            Lanes::Single | Lanes::Search => Self::Items,
            Lanes::Tile(_) | Lanes::Plane => Self::Teams,
            Lanes::Workgroup | Lanes::Fixed(_) => Self::Crews,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Step {
    work: Work,
    lanes: u32,
}

impl Step {
    fn rows_per_group(self, width: u32) -> u32 {
        match self.work {
            Work::Items => width,
            Work::Teams => width / self.lanes,
            Work::Crews => 1,
        }
    }
}

#[derive(KernelType, KernelArgs)]
pub struct CallInput {
    words: Box<[Atomic<u32>]>,
    first: u32,
    stride: u32,
    rows_per_group: FixedSequence<u32>,
}

#[device_fn]
impl CallInput {
    pub fn call(&self, part: u32, rows: u32, #[comptime] place: usize) {
        let call = self.first + comptime!(place as u32) * self.stride;
        self.words[(call + comptime!(DISPATCH_WORDS as u32) + part) as usize].store(rows);
        self.words[call as usize].fetch_add(ceildiv(rows, *self.rows_per_group.index(place)));
    }
}

#[derive(Clone, Copy)]
pub struct Calls<'a> {
    pub words: &'a GpuBuffer,
    pub run: usize,
}

impl Calls<'_> {
    fn stride(parts: usize) -> usize {
        DISPATCH_WORDS + parts
    }

    pub fn waiting(parts: usize, places: usize, runs: usize) -> Vec<u32> {
        (0..places * runs)
            .flat_map(|_| [0, 1, 1].into_iter().chain((0..parts).map(|_| 0)))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Pace {
    Fused(Arc<[Step]>),
    Spread(Step),
}

impl Pace {
    pub fn fusing(&self) -> Fusing {
        match self {
            Self::Fused(_) => Fusing::Fused,
            Self::Spread(_) => Fusing::Spread,
        }
    }
}

#[derive(KernelType, KernelArgs)]
pub(super) struct Roster {
    pub counts: FixedSequence<u32>,
    pub tables: FixedSequence<Words>,
    pub first: u32,
    pub parts: u32,
    pub past_groups: u32,
    #[fixed]
    pub gathering: Gathering,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Gathering {
    Alone,
    Many,
    Called,
}

impl Gathering {
    fn of(parts: usize) -> Self {
        match parts {
            1 => Self::Alone,
            _ => Self::Many,
        }
    }
}

#[derive(KernelType)]
struct PastGroups {
    table: Words,
    first: u32,
    group: u32,
}

#[device_fn]
impl SortedProbe for PastGroups {
    fn precedes(&self, index: u32) -> bool {
        self.table.get(self.first + index) <= self.group
    }
}

#[device_fn]
impl Roster {
    fn count(&self, part: u32, #[comptime] at: usize) -> u32 {
        match comptime!(self.gathering) {
            Gathering::Alone => *self.counts.index(at),
            Gathering::Many => {
                let row = self.first + comptime!(at as u32);
                self.tables.index(0usize).get(row * self.parts + part)
            }
            Gathering::Called => self.tables.index(0usize).get(self.first + part),
        }
    }

    pub(super) fn seat(&self, members: &Members) -> Members {
        match comptime!(self.gathering) {
            Gathering::Alone | Gathering::Called => members.clone(),
            Gathering::Many => self.seated(members),
        }
    }

    fn place(&self, members: &Members, #[comptime] rows_per_group: u32) -> Members {
        match comptime!(self.gathering) {
            Gathering::Alone | Gathering::Many => self.seat(members),
            Gathering::Called => self.called(members, rows_per_group),
        }
    }

    fn called(&self, members: &Members, #[comptime] rows_per_group: u32) -> Members {
        let mut part = 0u32;
        let mut earlier = 0u32;
        let mut past = ceildiv(self.count(0u32, comptime!(0usize)), rows_per_group);
        while members.group >= past && part + 1 < self.parts {
            part += 1;
            earlier = past;
            past += ceildiv(self.count(part, comptime!(0usize)), rows_per_group);
        }
        let group = members.group - earlier;
        Members {
            unit: members.unit,
            width: members.width,
            item: group * members.width + members.unit,
            group,
            part,
        }
    }

    fn seated(&self, members: &Members) -> Members {
        let probe = PastGroups {
            table: self.tables.index(0usize).clone(),
            first: self.past_groups,
            group: members.group,
        };
        let part = min(
            partition_point::<PastGroups>(&probe, 0u32, self.parts),
            self.parts - 1,
        );
        let mut earlier = 0u32;
        if part > 0 {
            earlier = self.tables.index(0usize).get(self.past_groups + part - 1);
        }
        let group = members.group - earlier;
        Members {
            unit: members.unit,
            width: members.width,
            item: group * members.width + members.unit,
            group,
            part,
        }
    }
}

#[device_fn]
fn teammate(unit: u32, team: u32, part: u32, #[comptime] lanes: u32) -> Members {
    Members {
        unit,
        width: lanes,
        item: team * lanes + unit,
        group: team,
        part,
    }
}

#[device_fn]
fn walk_alone(
    input: &StageInput,
    roster: &Roster,
    members: &Members,
    #[comptime] step: Step,
    #[comptime] at: usize,
) {
    let count = roster.count(members.part, at);
    match comptime!(step.work) {
        Work::Items => {
            let mut item = members.unit;
            while item < count {
                input.run_step(
                    &Members {
                        unit: members.unit,
                        width: members.width,
                        item,
                        group: item / members.width,
                        part: members.part,
                    },
                    at,
                );
                item += members.width;
            }
        }
        Work::Teams => {
            let lanes = comptime!(step.lanes);
            let mut team = members.unit / lanes;
            while team < count {
                input.run_step(
                    &teammate(
                        members.unit % lanes,
                        team,
                        members.part,
                        comptime!(step.lanes),
                    ),
                    at,
                );
                team += members.width / lanes;
            }
        }
        Work::Crews => {
            if count > 0 {
                input.run_step(members, at);
            }
        }
    }
}

#[device_fn]
fn walk_spread(input: &StageInput, roster: &Roster, members: &Members, #[comptime] step: Step) {
    let count = roster.count(members.part, comptime!(0usize));
    match comptime!(step.work) {
        Work::Items => {
            if members.item < count {
                input.run_step(members, comptime!(0usize));
            }
        }
        Work::Teams => {
            let lanes = comptime!(step.lanes);
            let team = members.item / lanes;
            if team < count {
                input.run_step(
                    &teammate(
                        members.item % lanes,
                        team,
                        members.part,
                        comptime!(step.lanes),
                    ),
                    comptime!(0usize),
                );
            }
        }
        Work::Crews => {
            if members.group < count {
                input.run_step(members, comptime!(0usize));
            }
        }
    }
}

#[device_fn]
fn walk_steps(
    input: &StageInput,
    roster: &Roster,
    members: &Members,
    #[comptime] steps: Arc<[Step]>,
) {
    #[unroll]
    for at in 0..comptime!(steps.len()) {
        if comptime!(at > 0) {
            input.release_shared();
            hand_over();
        }
        walk_alone(input, roster, members, comptime!(steps[at]), comptime!(at));
    }
}

#[device_fn]
pub(super) fn thread_members(#[comptime] width: u32) -> Members {
    Members {
        unit: UNIT_POS,
        width,
        item: WORKGROUP_INDEX as u32 * width + UNIT_POS,
        group: WORKGROUP_INDEX as u32,
        part: 0u32,
    }
}

#[device_fn]
pub(super) fn part_members(#[comptime] width: u32) -> Members {
    Members {
        unit: UNIT_POS,
        width,
        item: UNIT_POS,
        group: 0u32,
        part: WORKGROUP_INDEX as u32,
    }
}

#[device_fn]
pub(super) fn walk_instances(input: StageInput, #[comptime] pace: Pace) {
    match comptime!(pace.clone()) {
        Pace::Fused(steps) => walk_steps(&input, input.roster(), &input.seated(), steps),
        Pace::Spread(step) => walk_spread(&input, input.roster(), &input.seated(), step),
    }
    input.settle();
}

#[device_fn]
pub(super) fn walk_program(
    input: StageInput,
    roster: Roster,
    #[comptime] width: u32,
    #[comptime] pace: Pace,
) {
    match comptime!(pace.clone()) {
        Pace::Fused(steps) => walk_steps(&input, &roster, &part_members(width), steps),
        Pace::Spread(step) => {
            let members = roster.place(
                &thread_members(width),
                comptime!(step.rows_per_group(width)),
            );
            walk_spread(&input, &roster, &members, step)
        }
    }
}

#[derive(Clone)]
pub(super) struct Linked {
    cast: Cast,
    system: SystemHandle,
    mode: LaneMode,
    work: Work,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Footing {
    OwnBuffers,
    World,
}

impl Footing {
    pub fn of(spec: &SystemSpec) -> Self {
        let writes = spec.scope == AccessScope::Everything || !spec.writes.is_empty();
        match writes || !spec.emits.is_empty() {
            true => Self::World,
            false => Self::OwnBuffers,
        }
    }
}

impl Linked {
    pub fn footing(&self) -> Footing {
        Footing::of(&self.cast.spec)
    }

    pub fn new<S: System>(device: &Device, system: S, cast: Cast, work: Work) -> Self {
        let mode = cast.spec.lanes.mode(device);
        Self::planned(device, system, cast, work, mode)
    }

    pub fn planned<S: System>(
        device: &Device,
        system: S,
        cast: Cast,
        work: Work,
        mode: LaneMode,
    ) -> Self {
        let (lane_mode, work) = match (cast.spec.lanes, mode, work) {
            (Lanes::Search, LaneMode::Tile(_) | LaneMode::Plane, Work::Items)
            | (Lanes::Tile(_), LaneMode::Tile(_), Work::Teams) => (mode, Work::Teams),
            (Lanes::Search, LaneMode::Shared, Work::Items) => (LaneMode::Shared, Work::Crews),
            (Lanes::Search, mode, work) => (mode, work),
            (_, _, Work::Teams) => (LaneMode::of(device), work),
            (_, _, work) => (LaneMode::Shared, work),
        };
        Self {
            cast,
            system: SystemHandle::new(Dispatched { system, lane_mode }),
            mode: lane_mode,
            work,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    most: usize,
    likely: usize,
    shared: Option<usize>,
}

impl Rows {
    pub fn expecting(likely: usize, most: usize) -> Self {
        Self {
            most,
            likely,
            shared: None,
        }
    }

    pub fn shared_by(crews: usize, rows: usize) -> Self {
        Self {
            shared: Some(rows),
            ..Self::from(crews)
        }
    }
}

impl From<usize> for Rows {
    fn from(count: usize) -> Self {
        Self::expecting(count, count)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Summons {
    Planned,
    Called(usize),
}

struct Link {
    linked: Linked,
    counts: Vec<Rows>,
    summons: Summons,
}

impl Link {
    fn lone(&self) -> bool {
        self.linked.work == Work::Crews && self.counts.iter().all(|count| count.most <= 1)
    }

    fn light(&self, part: usize, lanes: u32) -> bool {
        let Rows { most, likely, .. } = self.counts[part];
        match self.linked.work {
            Work::Items => likely <= FUSED_THREADS,
            Work::Teams => likely * lanes as usize <= FUSED_THREADS,
            Work::Crews => most <= 1,
        }
    }

    fn rows(&self) -> Option<usize> {
        let rows = |count: &Rows| match self.linked.work {
            Work::Items | Work::Teams => Some(count.likely),
            Work::Crews => count.shared,
        };
        self.counts.iter().map(rows).sum()
    }
}

struct Segment {
    links: Vec<usize>,
    fusing: Fusing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Fusing {
    Fused,
    Spread,
}

pub struct ProgramBuilder<'a> {
    device: &'a Device,
    parts: usize,
    links: Vec<Link>,
}

impl<'a> ProgramBuilder<'a> {
    pub(super) fn counted(device: &'a Device, linked: &[Linked], counts: &[&[Rows]]) -> Self {
        Self {
            device,
            parts: counts.len(),
            links: linked
                .iter()
                .enumerate()
                .map(|(at, linked)| Link {
                    linked: linked.clone(),
                    counts: counts.iter().map(|counts| counts[at]).collect(),
                    summons: Summons::Planned,
                })
                .collect(),
        }
    }

    fn link<S: System, E: Into<Rows>>(
        mut self,
        system: S,
        work: Work,
        count: impl Fn(usize) -> E,
    ) -> Self {
        let cast = Cast::of(&system);
        self.links.push(Link {
            linked: Linked::new(self.device, system, cast, work),
            counts: (0..self.parts).map(|part| count(part).into()).collect(),
            summons: Summons::Planned,
        });
        self
    }

    pub fn called(mut self, place: usize) -> Self {
        self.links
            .iter_mut()
            .last()
            .into_iter()
            .for_each(|link| link.summons = Summons::Called(place));
        self
    }

    pub fn items<S: System, E: Into<Rows>>(self, system: S, count: impl Fn(usize) -> E) -> Self {
        self.link(system, Work::Items, count)
    }

    pub fn teams<S: System, E: Into<Rows>>(self, system: S, count: impl Fn(usize) -> E) -> Self {
        self.link(system, Work::Teams, count)
    }

    pub fn crews<S: System, E: Into<Rows>>(self, system: S, count: impl Fn(usize) -> E) -> Self {
        self.link(system, Work::Crews, count)
    }

    pub fn crew<S: System>(self, system: S) -> Self {
        self.crews(system, |_| 1usize)
    }

    fn fusing(&self, at: usize) -> Fusing {
        let whole = self.links.len() > 1
            && self.device.capabilities.shared_memory == SharedMemory::Reused
            && self.links.iter().enumerate().all(|(index, link)| {
                (0..self.parts).all(|part| link.light(part, self.step(index, FUSED_WIDTH).lanes))
            });
        match whole || self.links[at].lone() {
            true => Fusing::Fused,
            false => Fusing::Spread,
        }
    }

    fn segments(&self) -> Vec<Segment> {
        (0..self.links.len()).fold(Vec::new(), |mut segments, at| {
            let fusing = self.fusing(at);
            match segments.last_mut() {
                Some(Segment {
                    links,
                    fusing: Fusing::Fused,
                }) if fusing == Fusing::Fused => links.push(at),
                _ => segments.push(Segment {
                    links: vec![at],
                    fusing,
                }),
            }
            segments
        })
    }

    fn step(&self, at: usize, width: u32) -> Step {
        Step {
            work: self.links[at].linked.work,
            lanes: match self.links[at].linked.mode {
                LaneMode::Tile(tile) => tile.width(),
                LaneMode::Plane => SIMDGROUP_WIDTH,
                LaneMode::Single | LaneMode::Shared => width,
            },
        }
    }

    fn groups(&self, at: usize, part: usize, width: u32) -> usize {
        let step = self.step(at, width);
        let count = self.links[at].counts[part].most;
        match step.work {
            Work::Items => count.div_ceil(width as usize),
            Work::Teams => (count * step.lanes as usize).div_ceil(width as usize),
            Work::Crews => count,
        }
    }

    fn launch(&self, segment: &Segment, table: &mut Vec<u32>) -> Launch {
        let first = segment.links[0];
        let width = match (segment.fusing, self.links[first].linked.work) {
            (Fusing::Fused, _) | (_, Work::Crews) => FUSED_WIDTH,
            (Fusing::Spread, _) => self.device.workgroup(),
        };
        let past_groups = table.len() as u32;
        let (pace, groups) = match segment.fusing {
            Fusing::Fused => {
                let steps = segment.links.iter().map(|&link| self.step(link, width));
                (Pace::Fused(steps.collect()), self.parts)
            }
            Fusing::Spread => {
                let step = self.step(first, width);
                let groups = (0..self.parts).fold(0, |past, part| {
                    let past = past + self.groups(first, part, width);
                    table.push(past as u32);
                    past
                });
                (Pace::Spread(step), groups)
            }
        };
        Launch {
            writers: Writers {
                threads: segment
                    .links
                    .iter()
                    .flat_map(|&link| {
                        (0..self.parts).map(move |part| self.groups(link, part, width))
                    })
                    .max()
                    .unwrap_or_default()
                    .max(1)
                    * width as usize,
                parts: self.parts,
            },
            links: segment.links.clone(),
            systems: segment
                .links
                .iter()
                .map(|&link| self.links[link].linked.system.clone())
                .collect(),
            casts: segment
                .links
                .iter()
                .map(|&link| self.links[link].linked.cast.clone())
                .collect(),
            pace,
            summons: match (segment.fusing, groups) {
                (Fusing::Spread, ..=MOST_CALLED) => self.links[first].summons,
                _ => Summons::Planned,
            },
            width,
            workload: Workload {
                groups,
                rows: segment
                    .links
                    .iter()
                    .filter_map(|&link| self.links[link].rows())
                    .max(),
            },
            past_groups,
        }
    }

    fn rows_per_group(&self) -> Vec<u32> {
        let mut called = self
            .links
            .iter()
            .enumerate()
            .filter_map(|(at, link)| match link.summons {
                Summons::Planned => None,
                Summons::Called(place) => {
                    let width = self.device.workgroup();
                    Some((place, self.step(at, width).rows_per_group(width)))
                }
            })
            .collect::<Vec<_>>();
        called.sort_unstable();
        called.dedup_by_key(|&mut (place, _)| place);
        called.into_iter().map(|(_, rows)| rows).collect()
    }

    pub(super) fn planned(&self) -> Planned {
        let mut table = self
            .links
            .iter()
            .flat_map(|link| link.counts.iter().map(|count| count.most as u32))
            .collect::<Vec<_>>();
        let launches = self
            .segments()
            .iter()
            .map(|segment| self.launch(segment, &mut table))
            .filter(|launch| launch.workload.groups > 0)
            .collect();
        Planned { launches, table }
    }

    pub fn build(self) -> Program {
        let Planned { launches, table } = self.planned();
        Program {
            launches,
            rows_per_group: self.rows_per_group(),
            table: match Gathering::of(self.parts) {
                Gathering::Many => Some(self.device.tensor(&table)),
                Gathering::Alone | Gathering::Called => None,
            },
            counts: table,
            parts: self.parts,
        }
    }
}

pub(super) struct Planned {
    pub launches: Vec<Launch>,
    pub table: Vec<u32>,
}

pub trait ProgramHost {
    fn query_mode(&self, spec: &SystemSpec, _work: &[super::QueryWork]) -> LaneMode {
        spec.lanes.mode(self.device())
    }

    fn device(&self) -> &Device;

    fn host(&self, casts: &[Cast], writers: Writers, launch: impl FnOnce(Vec<BoundArgument>));
}

impl ProgramHost for Device {
    fn device(&self) -> &Device {
        self
    }

    fn host(&self, _casts: &[Cast], _writers: Writers, launch: impl FnOnce(Vec<BoundArgument>)) {
        launch(Vec::new());
    }
}

pub(super) struct Launch {
    pub writers: Writers,
    pub links: Vec<usize>,
    pub systems: Vec<SystemHandle>,
    pub casts: Vec<Cast>,
    pub pace: Pace,
    summons: Summons,
    pub width: u32,
    pub workload: Workload,
    pub past_groups: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Taker {
    Every,
    Asking(ConfigId),
}

impl Launch {
    pub fn takes(&self, taker: Taker) -> bool {
        match taker {
            Taker::Every => true,
            Taker::Asking(config) => self
                .casts
                .iter()
                .flat_map(|cast| cast.spec.sources())
                .any(|source| source == config),
        }
    }
}

pub struct Binding<'a> {
    taker: Taker,
    argument: Box<dyn Fn() -> BoundArgument + 'a>,
}

impl<'a> Binding<'a> {
    pub fn bound(config: ConfigId, argument: impl Fn() -> BoundArgument + 'a) -> Self {
        Self::taken(Taker::Asking(config), argument)
    }

    pub(super) fn taken(taker: Taker, argument: impl Fn() -> BoundArgument + 'a) -> Self {
        Self {
            taker,
            argument: Box::new(argument),
        }
    }

    pub fn of<C: LaunchArg>(argument: impl Fn() -> C::RuntimeArg + 'a) -> Self
    where
        C::RuntimeArg: 'static,
    {
        Self::bound(ConfigId::of::<C>(), move || {
            ConfigId::argument::<C>(argument())
        })
    }
}

pub struct Program {
    launches: Vec<Launch>,
    rows_per_group: Vec<u32>,
    counts: Vec<u32>,
    table: Option<GpuBuffer>,
    parts: usize,
}

impl Program {
    pub fn over(device: &Device, parts: usize) -> ProgramBuilder<'_> {
        ProgramBuilder {
            device,
            parts,
            links: Vec::new(),
        }
    }

    fn roster(&self, launch: &Launch) -> RosterLaunch {
        let gathering = Gathering::of(self.parts);
        let mut counts = SequenceArg::new();
        let mut tables = SequenceArg::new();
        match gathering {
            Gathering::Alone => launch
                .links
                .iter()
                .for_each(|&link| counts.push(self.counts[link])),
            Gathering::Many | Gathering::Called => {}
        }
        self.table
            .iter()
            .for_each(|table| tables.push(table.buffer_arg()));
        RosterLaunch {
            counts,
            tables,
            first: launch.links[0] as u32,
            parts: self.parts as u32,
            past_groups: launch.past_groups,
            gathering,
        }
    }

    pub fn call_input(&self, calls: Calls<'_>) -> CallInputLaunch {
        let mut rows_per_group = SequenceArg::new();
        self.rows_per_group
            .iter()
            .for_each(|&rows| rows_per_group.push(rows));
        CallInputLaunch {
            words: calls.words.buffer_arg(),
            first: self.called_at(calls, 0) as u32,
            stride: Calls::stride(self.parts) as u32,
            rows_per_group,
        }
    }

    fn called_at(&self, calls: Calls<'_>, place: usize) -> usize {
        (calls.run * self.rows_per_group.len() + place) * Calls::stride(self.parts)
    }

    fn summoned(
        &self,
        device: &Device,
        launch: &Launch,
        calls: Option<Calls<'_>>,
    ) -> (Grid, RosterLaunch) {
        match (launch.summons, calls) {
            (Summons::Called(place), Some(calls)) => {
                let at = self.called_at(calls, place);
                let tables = vec![calls.words.buffer_arg()];
                (
                    Grid::Dynamic(count_binding(calls.words, at)),
                    RosterLaunch {
                        counts: SequenceArg::new(),
                        tables,
                        first: (at + DISPATCH_WORDS) as u32,
                        parts: self.parts as u32,
                        past_groups: 0,
                        gathering: Gathering::Called,
                    },
                )
            }
            _ => (
                group_count(device, launch.workload.groups, launch.width),
                self.roster(launch),
            ),
        }
    }

    pub fn run(&self, host: &impl ProgramHost, bindings: &[Binding<'_>]) {
        self.launch(host, bindings, None);
    }

    pub fn run_called(&self, host: &impl ProgramHost, bindings: &[Binding<'_>], calls: Calls<'_>) {
        self.launch(host, bindings, Some(calls));
    }

    fn launch(&self, host: &impl ProgramHost, bindings: &[Binding<'_>], calls: Option<Calls<'_>>) {
        self.launches.iter().for_each(|launch| {
            host.host(&launch.casts, launch.writers, |standing| {
                let bound = bindings
                    .iter()
                    .filter(|binding| launch.takes(binding.taker))
                    .map(|binding| (binding.argument)());
                let (count, roster) = self.summoned(host.device(), launch, calls);
                Stage::holding(launch.systems.iter().cloned(), bound.chain(standing))
                    .launch_program(
                        host.device(),
                        launch.workload,
                        count,
                        roster,
                        launch.width,
                        launch.pace.clone(),
                    );
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        parallel::crew::{Chunk, Tally},
        storage::codes::max_word,
        system,
        system::{Config, Group, Tiling, dispatch},
        testing::device,
    };
    use anyhow::Result;

    const STRIDE: usize = 6000;
    const CANDIDATES: usize = 100;

    #[derive(KernelType, KernelArgs)]
    struct LedgerInput {
        rows: Words,
        counts: Words,
        totals: Words,
        nearest: Words,
        scores: Words,
    }

    #[device_fn]
    impl LedgerInput {
        fn at(&self, part: u32, item: u32) -> u32 {
            part * comptime!(STRIDE as u32) + item
        }
    }

    #[system(threads)]
    fn scale_rows(input: Config<LedgerInput>, members: Members) {
        let mut input = input.value;
        let at = input.at(members.part, members.item);
        let value = input.rows.get(at);
        input.rows.set(at, value * 3 + members.item);
    }

    #[system(threads)]
    fn total_rows(input: Config<LedgerInput>, members: Members) {
        let mut input = input.value;
        let mut tally = Tally::<u32>::idle();
        let chunk = Chunk::of(input.counts.get(members.part), &members);
        let mut sum = 0u32;
        for item in chunk.start..chunk.end {
            sum += input.rows.get(input.at(members.part, item));
        }
        let total = tally.prefix(sum, &members).total;
        if members.unit == 0 {
            input.totals.set(members.part, total);
        }
    }

    #[system(threads)]
    fn lift_rows(input: Config<LedgerInput>, members: Members) {
        let mut input = input.value;
        let at = input.at(members.part, members.item);
        let value = input.rows.get(at) + input.totals.get(members.part);
        input.rows.set(at, value);
    }

    #[device_fn]
    fn choose(input: &mut LedgerInput, at: u32, sought: u32, group: &Group) {
        let mut key = max_word();
        let mut id = max_word();
        let mut candidate = group.lane();
        while candidate < comptime!(CANDIDATES as u32) {
            let score = input.scores.get(candidate) ^ sought;
            if score < key {
                key = score;
                id = candidate;
            }
            candidate += group.width();
        }
        let best = group.min_by(key, id);
        if group.leader() {
            input.nearest.set(at, best.id);
        }
    }

    #[system(threads)]
    fn choose_together(input: Config<LedgerInput>, members: Members, group: Group) {
        let mut input = input.value;
        let at = input.at(members.part, members.group);
        let sought = input.rows.get(at) % 1024;
        choose(&mut input, at, sought, &group);
    }

    #[system(threads, lanes = Search)]
    fn choose_fitted(input: Config<LedgerInput>, id: system::RowId, group: Group) {
        let mut input = input.value;
        if id.row < input.counts.get(0) {
            choose(&mut input, id.row, id.row, &group);
        }
    }

    #[system(threads)]
    fn choose_alone(input: Config<LedgerInput>, members: Members) {
        let mut input = input.value;
        if members.item < input.counts.get(0) {
            choose(&mut input, members.item, members.item, &Group::alone());
        }
    }

    struct Ledger {
        rows: GpuBuffer,
        counts: GpuBuffer,
        totals: GpuBuffer,
        nearest: GpuBuffer,
        scores: GpuBuffer,
    }

    impl Ledger {
        fn new(device: &Device, counts: &[usize]) -> Self {
            let words = counts.len() * STRIDE;
            let nearest = device.empty(words);
            device.clear(&nearest);
            Self {
                rows: device.tensor(&(0..words as u32).map(opening).collect::<Vec<_>>()),
                counts: device
                    .tensor(&counts.iter().map(|&count| count as u32).collect::<Vec<_>>()),
                totals: device.tensor(&vec![0; counts.len()]),
                nearest,
                scores: device.tensor(&scores()),
            }
        }

        fn launch(&self) -> LedgerInputLaunch {
            LedgerInputLaunch {
                rows: self.rows.buffer_arg(),
                counts: self.counts.buffer_arg(),
                totals: self.totals.buffer_arg(),
                nearest: self.nearest.buffer_arg(),
                scores: self.scores.buffer_arg(),
            }
        }
    }

    #[derive(KernelType, KernelArgs)]
    struct VisitInput {
        visits: Words,
        groups: Words,
        strays: u32,
    }

    #[system(threads)]
    fn note_visits(input: Config<VisitInput>, members: Members) {
        let mut input = input.value;
        let invited = members.group < input.groups.get(members.part);
        input
            .visits
            .set(select(invited, members.part, input.strays), 1);
    }

    fn opening(at: u32) -> u32 {
        at.wrapping_mul(2_654_435_761) >> 22
    }

    fn scores() -> Vec<u32> {
        (0..CANDIDATES as u32)
            .map(|candidate| candidate.wrapping_mul(40_503) % 1024)
            .collect()
    }

    fn nearest(sought: u32) -> u32 {
        (0..CANDIDATES as u32)
            .zip(scores())
            .min_by_key(|&(candidate, score)| (score ^ sought, candidate))
            .map_or(u32::MAX, |(candidate, _)| candidate)
    }

    fn finished(part: usize, count: usize) -> Vec<u32> {
        let scaled = (0..count)
            .map(|item| opening((part * STRIDE + item) as u32) * 3 + item as u32)
            .collect::<Vec<_>>();
        let total = scaled.iter().sum::<u32>();
        scaled.into_iter().map(|value| value + total).collect()
    }

    #[test]
    fn steps_give_the_same_rows_fused_and_spread_on_gpu() -> Result<()> {
        for workgroup in [64, 256] {
            let device = device(workgroup)?;
            for (counts, launches) in [
                (vec![5usize], 1),
                (vec![5, 300, 0, 64, 512], 1),
                (vec![5000], 4),
                (vec![5, 5000, 0, 64], 4),
            ] {
                let ledger = Ledger::new(&device, &counts);
                let searched = |part: usize| counts[part].min(STRIDE).min(10);
                let program = Program::over(&device, counts.len())
                    .items(scale_rows, |part| counts[part])
                    .crew(total_rows)
                    .items(lift_rows, |part| counts[part])
                    .teams(choose_together, searched)
                    .build();
                assert_eq!(program.launches.len(), launches, "{counts:?}");
                program.run(&device, &[Binding::of::<LedgerInput>(|| ledger.launch())]);
                let rows = device.read(&ledger.rows)?;
                let chosen = device.read(&ledger.nearest)?;
                counts.iter().enumerate().for_each(|(part, &count)| {
                    let expected = finished(part, count);
                    let first = part * STRIDE;
                    assert_eq!(rows[first..first + count], expected, "{counts:?} {part}");
                    (0..searched(part)).for_each(|item| {
                        assert_eq!(
                            chosen[first + item],
                            nearest(expected[item] % 1024),
                            "{counts:?} {part} {item}"
                        );
                    });
                    assert!(
                        (count..STRIDE)
                            .all(|item| { rows[first + item] == opening((first + item) as u32) })
                    );
                });
            }
        }
        Ok(())
    }

    #[test]
    fn spare_groups_of_a_large_launch_stay_idle_on_gpu() -> Result<()> {
        let device = device(64)?;
        let groups = [65_536usize, 1];
        let items = Program::over(&device, groups.len())
            .items(note_visits, |part| groups[part] * 64)
            .build();
        let crews = Program::over(&device, groups.len())
            .crews(note_visits, |part| groups[part])
            .build();
        for program in [items, crews] {
            let visits = device.tensor(&[0; 3]);
            let invited = device.tensor(&[65_536, 1, 0]);
            program.run(
                &device,
                &[Binding::of::<VisitInput>(|| VisitInputLaunch {
                    visits: visits.buffer_arg(),
                    groups: invited.buffer_arg(),
                    strays: 2,
                })],
            );
            assert_eq!(device.read(&visits)?, [1, 1, 0]);
        }
        Ok(())
    }

    #[test]
    fn a_search_finds_the_same_winner_alone_and_in_a_fitted_team_on_gpu() -> Result<()> {
        let device = device(64)?;
        let count = 333usize;
        let expected = (0..count as u32).map(nearest).collect::<Vec<_>>();
        let alone = Ledger::new(&device, &[count]);
        dispatch(&device, choose_alone, Tiling::items(count), {
            alone.launch()
        });
        for counts in [vec![12], vec![count]] {
            let linked = Ledger::new(&device, &counts);
            Program::over(&device, 1)
                .crew(total_rows)
                .items(choose_fitted, |part| counts[part])
                .build()
                .run(&device, &[Binding::of::<LedgerInput>(|| linked.launch())]);
            assert_eq!(
                device.read(&linked.nearest)?[..counts[0]],
                expected[..counts[0]]
            );
        }
        if device.capabilities.platform == crate::capabilities::Platform::MetalSimdgroups {
            use system::Tile;
            for tile in [Tile::Pair, Tile::Quad, Tile::Eight, Tile::Sixteen] {
                for rows in [13, count] {
                    let ledger = Ledger::new(&device, &[rows]);
                    let links = [
                        Linked::new(&device, total_rows, Cast::of(&total_rows), Work::Crews),
                        Linked::planned(
                            &device,
                            choose_fitted,
                            Cast::of(&choose_fitted),
                            Work::Items,
                            LaneMode::Tile(tile),
                        ),
                    ];
                    ProgramBuilder::counted(&device, &links, &[&[Rows::from(1), Rows::from(rows)]])
                        .build()
                        .run(&device, &[Binding::of::<LedgerInput>(|| ledger.launch())]);
                    assert_eq!(
                        device.read(&ledger.nearest)?[..rows],
                        expected[..rows],
                        "{tile:?}"
                    );
                }
            }
        }
        let fitted = Ledger::new(&device, &[count]);
        dispatch(&device, choose_fitted, Tiling::items(count), {
            fitted.launch()
        });
        assert_eq!(device.read(&alone.nearest)?[..count], expected);
        assert_eq!(device.read(&fitted.nearest)?[..count], expected);
        Ok(())
    }
}
