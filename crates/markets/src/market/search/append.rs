use super::*;
use crate::scratch::{TailSlot, block_slot, tail_slot};
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::parallel::ScanMode;

pub const APPEND_RUN: u32 = 16;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum AppendBlock {
    Group,
    Plane,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum AppendList {
    Jobs,
    Candidates,
}

const _: () = assert!((AppendList::Candidates as u32) < TailSlot::APPEND_LISTS);

impl AppendList {
    const fn staging(self) -> ScratchRegion {
        match self {
            Self::Jobs => ScratchRegion::StagingA,
            Self::Candidates => ScratchRegion::StagingB,
        }
    }

    const fn column(self) -> SearchColumn {
        match self {
            Self::Jobs => SearchColumn::Jobs,
            Self::Candidates => SearchColumn::Prepared,
        }
    }

    const fn word(self) -> usize {
        match self {
            Self::Jobs => SEARCHES_WORD,
            Self::Candidates => flags::PREPARATION_ACTORS_WORD,
        }
    }

    const fn block(self) -> u32 {
        self as u32
    }

    const fn origin(self) -> TailSlot {
        TailSlot::AppendOrigin(self as u32)
    }

    const fn width(self) -> TailSlot {
        TailSlot::AppendWidth(self as u32)
    }
}

#[derive(CubeType)]
pub(super) struct AppendStaging {
    actors: u32,
    scratch: Words,
    control: Box<[u32]>,
    #[cube(comptime)]
    scan: ScanMode,
}

#[cube]
impl AppendStaging {
    pub(super) fn of(input: &MarketSearch) -> Self {
        AppendStaging {
            actors: input.config.actors,
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            scan: comptime!(input.parameters.scan),
        }
    }

    pub(super) fn append(
        &mut self,
        #[comptime] list: AppendList,
        #[comptime] block: AppendBlock,
        value: u32,
        members: &Members,
    ) {
        match comptime!((block, self.scan)) {
            (AppendBlock::Plane, ScanMode::Plane) => self.append_plane(list, value, members),
            _ => self.append_group(list, value, members),
        }
    }

    fn append_plane(&mut self, #[comptime] list: AppendList, value: u32, members: &Members) {
        let width = min(PLANE_DIM, members.width);
        self.open(list, width, members);
        let flag = u32::cast_from(value != NO_ACTOR);
        let rank = plane_exclusive_sum(flag);
        let total = plane_sum(flag);
        let block = members.item / width;
        if value != NO_ACTOR {
            self.stage(list, block * width + rank, value);
        }
        if members.unit.is_multiple_of(width) {
            self.close(list, block, total);
        }
    }

    fn append_group(&mut self, #[comptime] list: AppendList, value: u32, members: &Members) {
        self.open(list, members.width, members);
        let prefix = parallel::scan_prefix(
            u32::cast_from(value != NO_ACTOR),
            comptime!(self.scan),
            members,
        );
        if value != NO_ACTOR {
            self.stage(
                list,
                members.group * members.width + prefix.inclusive - 1,
                value,
            );
        }
        if members.unit == 0 {
            self.close(list, members.group, prefix.total);
        }
    }

    fn open(&mut self, #[comptime] list: AppendList, width: u32, members: &Members) {
        if members.item == 0 {
            self.scratch.set(
                tail_slot(self.actors, comptime!(list.origin())),
                self.control[comptime!(list.word())],
            );
            self.scratch
                .set(tail_slot(self.actors, comptime!(list.width())), width);
        }
    }

    fn stage(&mut self, #[comptime] list: AppendList, item: u32, value: u32) {
        self.scratch.set(
            scratch_slot(comptime!(list.staging()), self.actors, item),
            value,
        );
    }

    fn close(&mut self, #[comptime] list: AppendList, block: u32, total: u32) {
        self.scratch.set(
            block_slot(comptime!(list.block()), self.actors, block),
            total,
        );
    }
}

#[derive(CubeType)]
struct AppendGather<'a> {
    actors: u32,
    domain: u32,
    scratch: &'a Words,
    #[cube(comptime)]
    list: AppendList,
    #[cube(comptime)]
    scan: ScanMode,
}

#[cube]
impl<'a> AppendGather<'a> {
    fn width(&self) -> u32 {
        max(
            self.scratch
                .get(tail_slot(self.actors, comptime!(self.list.width()))),
            1u32,
        )
    }

    fn blocks(&self) -> u32 {
        ceildiv(self.domain, self.width())
    }

    fn block_total(&self, block: u32) -> u32 {
        self.scratch
            .get(block_slot(comptime!(self.list.block()), self.actors, block))
    }

    fn total_before(&self, end: u32, members: &Members) -> u32 {
        let mut sum = 0u32;
        let mut block = members.unit;
        while block < end {
            sum += self.block_total(block);
            block += members.width;
        }
        self.scratch
            .get(tail_slot(self.actors, comptime!(self.list.origin())))
            + parallel::scan_prefix(sum, comptime!(self.scan), members).total
    }

    fn gather(&self, searches: &Words, members: &Members) {
        let blocks = self.blocks();
        let span = min(
            ceildiv(members.width * APPEND_RUN, self.width()),
            members.width,
        );
        let first = min(members.group * span, blocks);
        let last = min(first + span, blocks);
        if first < last {
            self.gather_blocks(searches, first, last, members);
        }
    }

    fn gather_blocks(&self, searches: &Words, first: u32, last: u32, members: &Members) {
        let base = self.total_before(first, members);
        let own = first + members.unit;
        let mut present = 0u32;
        if own < last {
            present = self.block_total(own);
        }
        let prefix = parallel::scan_prefix(present, comptime!(self.scan), members);
        let mut offsets = Shared::<[u32]>::new_slice(MAX_WORKGROUP_SIZE as usize);
        offsets[members.unit as usize] = prefix.inclusive - present;
        sync_cube();
        let width = self.width();
        let span = last - first;
        let mut index = members.unit;
        while index < prefix.total {
            let mut low = 0u32;
            let mut high = span;
            while high - low > 1 {
                let middle = (low + high) / 2;
                let below = offsets[middle as usize] <= index;
                low = select(below, middle, low);
                high = select(below, high, middle);
            }
            let value = self.scratch.get(scratch_slot(
                comptime!(self.list.staging()),
                self.actors,
                (first + low) * width + index - offsets[low as usize],
            ));
            ColumnsMut::<SearchColumn>::new(searches, self.actors).set(
                comptime!(self.list.column()),
                base + index,
                value,
            );
            index += members.width;
        }
    }

    fn settle(&self, control: &mut [u32], latch: u32, members: &Members) {
        let total = self.total_before(self.blocks(), members);
        if members.unit == 0 && latch == 0 {
            control[comptime!(self.list.word())] = total;
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct BoundaryInput {
    pub scratch: Words,
    pub searches: Words,
    pub dispatches: Words,
    pub actors: u32,
    pub preparation_resets: u32,
    #[cube(comptime)]
    pub round: PreparationRound,
    #[cube(comptime)]
    pub scan: ScanMode,
    #[cube(comptime)]
    pub shape: orders::DispatchShape,
}

#[cube]
impl BoundaryInput {
    fn appended<'a>(&'a self, control: &[u32], #[comptime] list: AppendList) -> AppendGather<'a> {
        AppendGather::<'a> {
            actors: self.actors,
            domain: match comptime!(self.round) {
                PreparationRound::Selected => control[flags::PREPARATION_ACTORS_WORD],
                _ => self.actors,
            },
            scratch: &self.scratch,
            list,
            scan: comptime!(self.scan),
        }
    }
}

#[system(threads)]
pub fn gather_prepared_buyers(control: Control, input: Config<BoundaryInput>, members: Members) {
    let input = input.value;
    let mut tiles = orders::DispatchTiles::shaped(
        control.words,
        input.dispatches.clone(),
        input.preparation_resets,
        comptime!(input.shape),
    );
    let latch = parallel::reduce::<u32>(
        tiles.control[LATCH_WORD],
        comptime!(Reduction::Maximum),
        &members,
    );
    let jobs = input.appended(&tiles.control, comptime!(AppendList::Jobs));
    let candidates = input.appended(&tiles.control, comptime!(AppendList::Candidates));
    let captures = comptime!(input.round == PreparationRound::Capture);
    if latch == 0 {
        jobs.gather(&input.searches, &members);
        if comptime!(captures) {
            sync_cube();
            candidates.gather(&input.searches, &members);
        }
    }
    if members.group == 0 {
        jobs.settle(&mut tiles.control, latch, &members);
        if comptime!(captures) {
            candidates.settle(&mut tiles.control, latch, &members);
        }
        if members.unit == 0 {
            tiles.store_dispatches();
        }
    }
}
