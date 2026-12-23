use super::{
    AccessScope, BoundArgument, Cast, ConfigId, LaneMode, Lanes, Members, Stage, StageInput,
    System, SystemHandle, SystemSpec,
};
use crate::{
    Device,
    capabilities::{SIMDGROUP_WIDTH, SharedMemory},
    gpu::device::MAX_WORKGROUP_SIZE,
    parallel::{
        crew::hand_over,
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::tiles::Words,
    system::AsBufferArg,
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::Arc;

const FUSED_WIDTH: u32 = MAX_WORKGROUP_SIZE;
const FUSED_THREADS: usize = 2 * FUSED_WIDTH as usize;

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
            Lanes::Plane => Self::Teams,
            Lanes::Workgroup | Lanes::Fixed(_) => Self::Crews,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Step {
    work: Work,
    lanes: u32,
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

#[derive(CubeType, CubeLaunch)]
pub(super) struct Roster {
    pub counts: Sequence<u32>,
    pub tables: Sequence<Words>,
    pub first: u32,
    pub parts: u32,
    pub past_groups: u32,
    #[cube(comptime)]
    pub gathering: Gathering,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Gathering {
    Alone,
    Many,
}

impl Gathering {
    fn of(parts: usize) -> Self {
        match parts {
            1 => Self::Alone,
            _ => Self::Many,
        }
    }
}

#[derive(CubeType)]
struct PastGroups {
    table: Words,
    first: u32,
    group: u32,
}

#[cube]
impl SortedProbe for PastGroups {
    fn precedes(&self, index: u32) -> bool {
        self.table.get(self.first + index) <= self.group
    }
}

#[cube]
impl Roster {
    fn count(&self, part: u32, #[comptime] at: usize) -> u32 {
        match comptime!(self.gathering) {
            Gathering::Alone => *self.counts.index(at),
            Gathering::Many => {
                let row = self.first + comptime!(at as u32);
                self.tables.index(0usize).get(row * self.parts + part)
            }
        }
    }

    pub(super) fn seat(&self, members: &Members) -> Members {
        match comptime!(self.gathering) {
            Gathering::Alone => members.clone(),
            Gathering::Many => self.seated(members),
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

#[cube]
fn teammate(unit: u32, team: u32, part: u32, #[comptime] lanes: u32) -> Members {
    Members {
        unit,
        width: lanes,
        item: team * lanes + unit,
        group: team,
        part,
    }
}

#[cube]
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

#[cube]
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

#[cube]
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

#[cube]
pub(super) fn thread_members(#[comptime] width: u32) -> Members {
    Members {
        unit: UNIT_POS,
        width,
        item: CUBE_POS as u32 * width + UNIT_POS,
        group: CUBE_POS as u32,
        part: 0u32,
    }
}

#[cube]
pub(super) fn part_members(#[comptime] width: u32) -> Members {
    Members {
        unit: UNIT_POS,
        width,
        item: UNIT_POS,
        group: 0u32,
        part: CUBE_POS as u32,
    }
}

#[cube(launch)]
pub(super) fn walk_instances(input: StageInput, #[comptime] pace: Pace) {
    match comptime!(pace.clone()) {
        Pace::Fused(steps) => walk_steps(&input, input.roster(), &input.seated(), steps),
        Pace::Spread(step) => walk_spread(&input, input.roster(), &input.seated(), step),
    }
    input.settle();
}

#[cube(launch)]
pub(super) fn walk_program(
    input: StageInput,
    roster: Roster,
    #[comptime] width: u32,
    #[comptime] pace: Pace,
) {
    match comptime!(pace.clone()) {
        Pace::Fused(steps) => walk_steps(&input, &roster, &part_members(width), steps),
        Pace::Spread(step) => {
            walk_spread(&input, &roster, &roster.seat(&thread_members(width)), step)
        }
    }
}

#[derive(Clone)]
pub(super) struct Linked {
    cast: Cast,
    system: SystemHandle,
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
        let lanes = cast.spec.lanes;
        let (lane_mode, work) = match (lanes, lanes.mode(device), work) {
            (Lanes::Search, LaneMode::Plane, Work::Items) => (LaneMode::Plane, Work::Teams),
            (Lanes::Search, mode, work) => (mode, work),
            (_, _, Work::Teams) => (LaneMode::of(device), work),
            (_, _, work) => (LaneMode::Shared, work),
        };
        Self {
            cast,
            system: SystemHandle::teamed(system, lane_mode),
            work,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub most: usize,
    pub likely: usize,
}

impl From<usize> for Rows {
    fn from(count: usize) -> Self {
        Self {
            most: count,
            likely: count,
        }
    }
}

struct Link {
    linked: Linked,
    counts: Vec<Rows>,
}

impl Link {
    fn lone(&self) -> bool {
        self.linked.work == Work::Crews && self.counts.iter().all(|count| count.most <= 1)
    }

    fn light(&self, part: usize, lanes: u32) -> bool {
        let Rows { most, likely } = self.counts[part];
        match self.linked.work {
            Work::Items => likely <= FUSED_THREADS,
            Work::Teams => likely * lanes as usize <= FUSED_THREADS,
            Work::Crews => most <= 1,
        }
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
        });
        self
    }

    pub fn items<S: System, E: Into<Rows>>(self, system: S, count: impl Fn(usize) -> E) -> Self {
        self.link(system, Work::Items, count)
    }

    pub fn teams<S: System, E: Into<Rows>>(self, system: S, count: impl Fn(usize) -> E) -> Self {
        self.link(system, Work::Teams, count)
    }

    pub fn crews<S: System>(self, system: S, count: impl Fn(usize) -> usize) -> Self {
        self.link(system, Work::Crews, count)
    }

    pub fn crew<S: System>(self, system: S) -> Self {
        self.crews(system, |_| 1)
    }

    fn fusing(&self, at: usize) -> Fusing {
        let lanes = self.lanes(FUSED_WIDTH);
        let whole = self.links.len() > 1
            && self.device.capabilities.shared_memory == SharedMemory::Reused
            && self
                .links
                .iter()
                .all(|link| (0..self.parts).all(|part| link.light(part, lanes)));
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

    fn lanes(&self, width: u32) -> u32 {
        match LaneMode::of(self.device) {
            LaneMode::Plane => SIMDGROUP_WIDTH,
            LaneMode::Shared | LaneMode::Single => width,
        }
    }

    fn step(&self, at: usize, width: u32) -> Step {
        Step {
            work: self.links[at].linked.work,
            lanes: self.lanes(width),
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
            width,
            groups,
            past_groups,
        }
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
            .filter(|launch| launch.groups > 0)
            .collect();
        Planned { launches, table }
    }

    pub fn build(self) -> Program {
        let Planned { launches, table } = self.planned();
        Program {
            launches,
            table: match Gathering::of(self.parts) {
                Gathering::Alone => None,
                Gathering::Many => Some(self.device.tensor(&table)),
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
    fn device(&self) -> &Device;

    fn host(&self, casts: &[Cast], launch: impl FnOnce(Vec<BoundArgument>));
}

impl ProgramHost for Device {
    fn device(&self) -> &Device {
        self
    }

    fn host(&self, _casts: &[Cast], launch: impl FnOnce(Vec<BoundArgument>)) {
        launch(Vec::new());
    }
}

pub(super) struct Launch {
    pub links: Vec<usize>,
    pub systems: Vec<SystemHandle>,
    pub casts: Vec<Cast>,
    pub pace: Pace,
    pub width: u32,
    pub groups: usize,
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
    counts: Vec<u32>,
    table: Option<CubeTensor>,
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

    pub fn launches(&self) -> usize {
        self.launches.len()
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
            Gathering::Many => {}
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

    pub fn run(&self, host: &impl ProgramHost, bindings: &[Binding<'_>]) {
        self.launches.iter().for_each(|launch| {
            host.host(&launch.casts, |standing| {
                let bound = bindings
                    .iter()
                    .filter(|binding| launch.takes(binding.taker))
                    .map(|binding| (binding.argument)());
                Stage::holding(launch.systems.iter().cloned(), bound.chain(standing))
                    .launch_program(
                        host.device(),
                        launch.groups,
                        self.roster(launch),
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

    #[derive(CubeType, CubeLaunch)]
    struct LedgerInput {
        rows: Words,
        counts: Words,
        totals: Words,
        nearest: Words,
        scores: Words,
    }

    #[cube]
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

    #[cube]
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
        rows: CubeTensor,
        counts: CubeTensor,
        totals: CubeTensor,
        nearest: CubeTensor,
        scores: CubeTensor,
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

    #[derive(CubeType, CubeLaunch)]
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
                assert_eq!(program.launches(), launches, "{counts:?}");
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
        let fitted = Ledger::new(&device, &[count]);
        dispatch(&device, choose_fitted, Tiling::items(count), {
            fitted.launch()
        });
        assert_eq!(device.read(&alone.nearest)?[..count], expected);
        assert_eq!(device.read(&fitted.nearest)?[..count], expected);
        Ok(())
    }
}
