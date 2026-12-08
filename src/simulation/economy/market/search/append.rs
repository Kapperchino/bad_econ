use super::*;
use crate::simulation::economy::flags;
use crate::simulation::economy::scratch::{TailSlot, block_slot, tail_slot};
use crate::simulation::gpu::device::MAX_WORKGROUP_SIZE;
use crate::simulation::parallel::ScanMode;
use crate::simulation::system::{Kernel, Partitioning};

pub(crate) const APPEND_RUN: u32 = 16;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum AppendSet {
    Prepared,
    Candidates,
    Selected,
    Local,
    Purchases,
    Published,
    UnmatchedPurchases,
    Placed,
    GrainFirms,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum AppendBlock {
    Group,
    Plane,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum AppendCount {
    Blocks,
    Items,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum AppendList {
    Jobs,
    Candidates,
    Unmatched,
    InputBuyers,
    Placed,
    GrainFirms,
    GrainQuotes,
}

const _: () = assert!((AppendList::GrainQuotes as u32) < TailSlot::APPEND_LISTS);

impl AppendList {
    const fn staging(self) -> ScratchRegion {
        match self {
            Self::Candidates | Self::InputBuyers | Self::GrainQuotes => ScratchRegion::StagingB,
            Self::Jobs | Self::Unmatched | Self::Placed | Self::GrainFirms => {
                ScratchRegion::StagingA
            }
        }
    }

    const fn block(self) -> u32 {
        match self.staging() {
            ScratchRegion::StagingA => 0,
            _ => 1,
        }
    }

    const fn word(self) -> usize {
        match self {
            Self::Jobs => SEARCHES_WORD,
            Self::Candidates => flags::PREPARATION_ACTORS_WORD,
            Self::Unmatched => UNMATCHED_WORD,
            Self::InputBuyers | Self::Placed => CONSTRUCTED_EVENTS_WORD,
            Self::GrainFirms => GRAIN_FIRMS_WORD,
            Self::GrainQuotes => MINIMUM_QUOTE_WORD,
        }
    }

    const fn origin(self) -> TailSlot {
        TailSlot::AppendOrigin(self as u32)
    }

    const fn width(self) -> TailSlot {
        TailSlot::AppendWidth(self as u32)
    }
}

impl AppendSet {
    const fn first(self) -> AppendList {
        match self {
            Self::Prepared | Self::Candidates | Self::Selected => AppendList::Jobs,
            Self::Local => AppendList::Unmatched,
            Self::Purchases | Self::Published | Self::UnmatchedPurchases => AppendList::InputBuyers,
            Self::Placed => AppendList::Placed,
            Self::GrainFirms => AppendList::GrainFirms,
        }
    }

    const fn second(self, collection: OrderCollection) -> Option<AppendList> {
        match (self, collection) {
            (Self::Candidates, _) => Some(AppendList::Candidates),
            (Self::Local, OrderCollection::InputTile | OrderCollection::InputQueue) => {
                Some(AppendList::InputBuyers)
            }
            _ => None,
        }
    }

    const fn quotes(self) -> Option<AppendList> {
        match self {
            Self::GrainFirms => Some(AppendList::GrainQuotes),
            _ => None,
        }
    }

    const fn count(self) -> AppendCount {
        match self {
            Self::Purchases | Self::UnmatchedPurchases => AppendCount::Items,
            _ => AppendCount::Blocks,
        }
    }
}

#[cube]
pub(super) fn stage_append(
    scratch: &mut Words,
    actors: u32,
    #[comptime] list: AppendList,
    item: u32,
    value: u32,
) {
    scratch.set(scratch_slot(comptime!(list.staging()), actors, item), value);
}

#[cube]
pub(super) fn open_append(
    scratch: &mut Words,
    control: &[u32],
    actors: u32,
    #[comptime] list: AppendList,
    width: u32,
    members: &Members,
) {
    if members.item == 0 {
        scratch.set(
            tail_slot(actors, comptime!(list.origin())),
            control[comptime!(list.word())],
        );
        scratch.set(tail_slot(actors, comptime!(list.width())), width);
    }
}

#[cube]
pub(super) fn open_purchases(
    scratch: &mut Words,
    control: &[u32],
    actors: u32,
    #[comptime] collection: OrderCollection,
    members: &Members,
) {
    if comptime!(matches!(
        collection,
        OrderCollection::InputTile | OrderCollection::InputQueue
    )) {
        open_append(
            scratch,
            control,
            actors,
            comptime!(AppendList::InputBuyers),
            members.width,
            members,
        );
    }
}

#[derive(CubeType)]
pub(super) struct AppendLists<'a> {
    config: &'a EconomyConfig,
    spatial: Words,
    searches: Words,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
    #[cube(comptime)]
    program: SearchProgram,
}

#[cube]
impl<'a> AppendLists<'a> {
    pub(super) fn of(input: &'a SearchInput) -> Self {
        AppendLists::<'a> {
            config: &input.config,
            spatial: input.spatial.clone(),
            searches: input.searches.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
            program: comptime!(input.program),
        }
    }

    pub(super) fn append_purchase(&mut self, slot: u32, limit: u32, buyer: u32, members: &Members) {
        if comptime!(matches!(
            self.program.options.collection,
            OrderCollection::InputTile | OrderCollection::InputQueue
        )) {
            self.append_item(
                comptime!(AppendList::InputBuyers),
                comptime!(AppendBlock::Plane),
                slot,
                limit,
                buyer,
                members,
            );
        }
    }

    pub(super) fn append_domain(&self, #[comptime] set: AppendSet) -> u32 {
        match comptime!(set) {
            AppendSet::Prepared | AppendSet::Candidates => self.config.actors,
            AppendSet::Selected | AppendSet::Placed => self.control[flags::PREPARATION_ACTORS_WORD],
            AppendSet::Local => self.control[SEARCHES_WORD],
            AppendSet::Purchases | AppendSet::Published => {
                orders::job_count(&self.control, SEARCHES_WORD)
            }
            AppendSet::UnmatchedPurchases => orders::job_count(&self.control, UNMATCHED_WORD),
            AppendSet::GrainFirms => {
                SpatialView::single_cell(&self.spatial, self.config).seller_count()
            }
        }
    }

    pub(super) fn append_item(
        &mut self,
        #[comptime] list: AppendList,
        #[comptime] block: AppendBlock,
        item: u32,
        limit: u32,
        value: u32,
        members: &Members,
    ) {
        match comptime!((block, self.parameters.scan)) {
            (AppendBlock::Plane, ScanMode::Plane) => {
                self.append_plane(list, item, limit, value, members)
            }
            _ => self.append_group(list, item, limit, value, members),
        }
    }

    fn append_plane(
        &mut self,
        #[comptime] list: AppendList,
        item: u32,
        limit: u32,
        value: u32,
        members: &Members,
    ) {
        let actors = self.config.actors;
        let width = min(PLANE_DIM, members.width);
        open_append(
            &mut self.scratch,
            &self.control,
            actors,
            comptime!(list),
            width,
            members,
        );
        let present = item < limit && value != NO_ACTOR;
        let flag = u32::cast_from(present);
        let rank = plane_exclusive_sum(flag);
        let total = plane_sum(flag);
        let block = members.item / width;
        if present {
            stage_append(
                &mut self.scratch,
                actors,
                comptime!(list),
                block * width + rank,
                value,
            );
        }
        if members.unit.is_multiple_of(width) {
            self.scratch
                .set(block_slot(comptime!(list.block()), actors, block), total);
        }
    }

    fn append_group(
        &mut self,
        #[comptime] list: AppendList,
        item: u32,
        limit: u32,
        value: u32,
        members: &Members,
    ) {
        let actors = self.config.actors;
        open_append(
            &mut self.scratch,
            &self.control,
            actors,
            comptime!(list),
            members.width,
            members,
        );
        let present = item < limit && value != NO_ACTOR;
        let prefix = parallel::scan_prefix(
            u32::cast_from(present),
            comptime!(self.parameters.scan),
            members,
        );
        if present {
            stage_append(
                &mut self.scratch,
                actors,
                comptime!(list),
                members.group * members.width + prefix.inclusive - 1,
                value,
            );
        }
        if members.unit == 0 {
            self.scratch.set(
                block_slot(comptime!(list.block()), actors, members.group),
                prefix.total,
            );
        }
    }

    pub(super) fn append_quote(&mut self, quote: u32, members: &Members) {
        let lowest = parallel::reduce::<u32>(quote, comptime!(Reduction::Minimum), members);
        if members.unit == 0 {
            self.scratch.set(
                block_slot(
                    comptime!(AppendList::GrainQuotes.block()),
                    self.config.actors,
                    members.group,
                ),
                lowest,
            );
        }
    }

    fn staged(&self, #[comptime] list: AppendList, item: u32, end: u32) -> u32 {
        let mut value = no_actor();
        if item < end {
            value = self.scratch.get(scratch_slot(
                comptime!(list.staging()),
                self.config.actors,
                item,
            ));
        }
        value
    }

    fn producer_width(&self, #[comptime] list: AppendList) -> u32 {
        producer_width(&self.scratch, self.config.actors, list)
    }

    fn appended_before(&self, #[comptime] list: AppendList, start: u32, members: &Members) -> u32 {
        let mut before = 0u32;
        let mut item = members.unit;
        while item < start {
            before += u32::cast_from(self.staged(list, item, start) != NO_ACTOR);
            item += members.width;
        }
        parallel::scan_prefix(before, comptime!(self.parameters.scan), members).total
    }

    pub(super) fn append_step(&mut self, #[comptime] set: AppendSet, members: &Members) {
        let domain = self.append_domain(set);
        self.append_list(
            comptime!(set.first()),
            comptime!(set.count()),
            domain,
            members,
        );
        match comptime!(set.second(self.program.options.collection)) {
            Some(second) => {
                sync_cube();
                self.append_list(second, comptime!(set.count()), domain, members);
            }
            None => (),
        }
        match comptime!(set.quotes()) {
            Some(quotes) => {
                sync_cube();
                self.fold_quotes_of(comptime!(set.first()), quotes, domain, members);
            }
            None => (),
        }
    }

    fn append_list(
        &mut self,
        #[comptime] list: AppendList,
        #[comptime] count: AppendCount,
        domain: u32,
        members: &Members,
    ) {
        match comptime!(count) {
            AppendCount::Blocks => self.gather_list(list, domain, members),
            AppendCount::Items => self.scatter_list(list, domain, members),
        }
    }

    fn gather_list(&mut self, #[comptime] list: AppendList, domain: u32, members: &Members) {
        gather_appended(
            &self.scratch,
            &mut self.searches,
            &mut self.control,
            &AppendGather::new(
                self.config.actors,
                domain,
                comptime!(list),
                comptime!(self.parameters.scan),
                comptime!(self.program.options.collection),
                comptime!(CountWriter::LastBlock),
            ),
            members,
        );
    }

    fn scatter_list(&mut self, #[comptime] list: AppendList, domain: u32, members: &Members) {
        let chunk = members.width * APPEND_RUN;
        let start = min(members.group * chunk, domain);
        let end = min(start + chunk, domain);
        if start < end {
            self.scatter_items(list, start, end, domain, members);
        }
    }

    fn scatter_items(
        &mut self,
        #[comptime] list: AppendList,
        start: u32,
        end: u32,
        domain: u32,
        members: &Members,
    ) {
        let origin = self
            .scratch
            .get(tail_slot(self.config.actors, comptime!(list.origin())));
        let mut base = origin + self.appended_before(list, start, members);
        sync_cube();
        let span = members.width * APPEND_RUN;
        let mut step = start;
        while step < end {
            let first = step + members.unit * APPEND_RUN;
            let mut present = 0u32;
            #[unroll]
            for offset in 0..APPEND_RUN {
                present += u32::cast_from(self.staged(list, first + offset, end) != NO_ACTOR);
            }
            let prefix = parallel::scan_prefix(present, comptime!(self.parameters.scan), members);
            let mut slot = base + prefix.inclusive - present;
            #[unroll]
            for offset in 0..APPEND_RUN {
                let value = self.staged(list, first + offset, end);
                if value != NO_ACTOR {
                    self.store_appended(list, slot, value);
                    slot += 1;
                }
            }
            base += prefix.total;
            step += span;
            sync_cube();
        }
        let writer = members.unit == 0 && end == domain;
        if writer {
            self.control[comptime!(list.word())] = base;
        }
    }

    fn fold_quotes_of(
        &mut self,
        #[comptime] list: AppendList,
        #[comptime] quotes: AppendList,
        domain: u32,
        members: &Members,
    ) {
        if members.group == 0 {
            let actors = self.config.actors;
            let blocks = ceildiv(domain, self.producer_width(list));
            let mut lowest = max_word();
            let mut block = members.unit;
            while block < blocks {
                lowest = min(
                    lowest,
                    self.scratch
                        .get(block_slot(comptime!(quotes.block()), actors, block)),
                );
                block += members.width;
            }
            let lowest = parallel::reduce::<u32>(lowest, comptime!(Reduction::Minimum), members);
            if members.unit == 0 {
                let word = comptime!(quotes.word());
                self.control[word] = min(self.control[word], lowest);
            }
        }
    }

    fn store_appended(&mut self, #[comptime] list: AppendList, slot: u32, value: u32) {
        store_entry(
            &mut self.searches,
            self.config.actors,
            comptime!(list),
            comptime!(self.program.options.collection),
            slot,
            value,
        );
    }
}

#[cube]
pub(super) fn stage_purchase(
    scratch: &mut Words,
    actors: u32,
    job: u32,
    buyer: u32,
    #[comptime] collection: OrderCollection,
) {
    if comptime!(matches!(
        collection,
        OrderCollection::InputTile | OrderCollection::InputQueue
    )) {
        stage_append(
            scratch,
            actors,
            comptime!(AppendList::InputBuyers),
            job,
            buyer,
        );
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum CountWriter {
    LastBlock,
    Boundary,
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct AppendGather {
    actors: u32,
    domain: u32,
    #[cube(comptime)]
    list: AppendList,
    #[cube(comptime)]
    scan: ScanMode,
    #[cube(comptime)]
    collection: OrderCollection,
    #[cube(comptime)]
    writer: CountWriter,
}

#[cube]
impl AppendGather {
    pub(super) fn new(
        actors: u32,
        domain: u32,
        #[comptime] list: AppendList,
        #[comptime] scan: ScanMode,
        #[comptime] collection: OrderCollection,
        #[comptime] writer: CountWriter,
    ) -> AppendGather {
        AppendGather {
            actors,
            domain,
            list,
            scan,
            collection,
            writer,
        }
    }

    fn blocks(&self, scratch: &Words) -> u32 {
        ceildiv(
            self.domain,
            producer_width(scratch, self.actors, comptime!(self.list)),
        )
    }

    fn settle(&self, scratch: &Words, control: &mut [u32], latch: u32, members: &Members) {
        let total = self.list_total(scratch, members);
        if members.unit == 0 && latch == 0 {
            control[comptime!(self.list.word())] = total;
        }
    }

    fn list_total(&self, scratch: &Words, members: &Members) -> u32 {
        let blocks = self.blocks(scratch);
        let mut sum = 0u32;
        let mut block = members.unit;
        while block < blocks {
            sum += scratch.get(block_slot(comptime!(self.list.block()), self.actors, block));
            block += members.width;
        }
        scratch.get(tail_slot(self.actors, comptime!(self.list.origin())))
            + parallel::scan_prefix(sum, comptime!(self.scan), members).total
    }
}

#[cube]
fn producer_width(scratch: &Words, actors: u32, #[comptime] list: AppendList) -> u32 {
    max(
        scratch.get(tail_slot(actors, comptime!(list.width()))),
        1u32,
    )
}

#[cube]
fn gather_appended(
    scratch: &Words,
    searches: &mut Words,
    control: &mut [u32],
    gather: &AppendGather,
    members: &Members,
) {
    let width = producer_width(scratch, gather.actors, comptime!(gather.list));
    let blocks = gather.blocks(scratch);
    let span = min(ceildiv(members.width * APPEND_RUN, width), members.width);
    let first = min(members.group * span, blocks);
    let last = min(first + span, blocks);
    if first < last {
        gather_block_range(scratch, searches, control, gather, first, last, members);
    }
}

#[cube]
fn gather_block_range(
    scratch: &Words,
    searches: &mut Words,
    control: &mut [u32],
    gather: &AppendGather,
    first: u32,
    last: u32,
    members: &Members,
) {
    let actors = gather.actors;
    let list = comptime!(gather.list);
    let width = producer_width(scratch, actors, list);
    let mut before = 0u32;
    let mut block = members.unit;
    while block < first {
        before += scratch.get(block_slot(comptime!(list.block()), actors, block));
        block += members.width;
    }
    let origin = scratch.get(tail_slot(actors, comptime!(list.origin())));
    let base = origin + parallel::scan_prefix(before, comptime!(gather.scan), members).total;
    let own = first + members.unit;
    let mut present = 0u32;
    if own < last {
        present = scratch.get(block_slot(comptime!(list.block()), actors, own));
    }
    let prefix = parallel::scan_prefix(present, comptime!(gather.scan), members);
    let mut offsets = Shared::<[u32]>::new_slice(MAX_WORKGROUP_SIZE as usize);
    offsets[members.unit as usize] = prefix.inclusive - present;
    sync_cube();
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
        let value = scratch.get(scratch_slot(
            comptime!(list.staging()),
            actors,
            (first + low) * width + index - offsets[low as usize],
        ));
        store_entry(
            searches,
            actors,
            list,
            comptime!(gather.collection),
            base + index,
            value,
        );
        index += members.width;
    }
    let writer = comptime!(gather.writer == CountWriter::LastBlock)
        && members.unit == 0
        && last == gather.blocks(scratch);
    if writer {
        control[comptime!(list.word())] = base + prefix.total;
    }
}

#[cube]
fn store_entry(
    searches: &mut Words,
    actors: u32,
    #[comptime] list: AppendList,
    #[comptime] collection: OrderCollection,
    slot: u32,
    value: u32,
) {
    match comptime!(list) {
        AppendList::Jobs => {
            ColumnsMut::<SearchColumn>::new(searches, actors).set(SearchColumn::Jobs, slot, value)
        }
        AppendList::Candidates => ColumnsMut::<SearchColumn>::new(searches, actors).set(
            SearchColumn::Prepared,
            slot,
            value,
        ),
        AppendList::Unmatched => ColumnsMut::<InputColumn>::new(searches, actors).set(
            InputColumn::Unmatched,
            slot,
            value,
        ),
        AppendList::InputBuyers => {
            if comptime!(collection == OrderCollection::InputQueue)
                || slot < comptime!(sorting::INPUT_TILE as u32)
            {
                ColumnsMut::<InputColumn>::new(searches, actors).set(
                    InputColumn::InputBuyers,
                    slot,
                    value,
                );
            }
        }
        AppendList::Placed => {
            ColumnsMut::<BreadColumn>::new(searches, actors).set(BreadColumn::Placed, slot, value)
        }
        AppendList::GrainFirms => ColumnsMut::<InputColumn>::new(searches, actors).set(
            InputColumn::GrainFirms,
            slot,
            value,
        ),
        AppendList::GrainQuotes => (),
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum BoundarySet {
    Prepared,
    Candidates,
    Selected,
}

impl BoundarySet {
    pub(crate) fn of(stage: SearchStage) -> Option<Self> {
        match stage {
            SearchStage::Prepare(PreparationRound::First | PreparationRound::Continue) => {
                Some(Self::Prepared)
            }
            SearchStage::Prepare(PreparationRound::Capture) => Some(Self::Candidates),
            SearchStage::Prepare(PreparationRound::Selected) => Some(Self::Selected),
            _ => None,
        }
    }

    pub(crate) const fn set(self) -> AppendSet {
        match self {
            Self::Prepared => AppendSet::Prepared,
            Self::Candidates => AppendSet::Candidates,
            Self::Selected => AppendSet::Selected,
        }
    }
}

#[cube]
fn boundary_domain(control: &[u32], actors: u32, #[comptime] set: BoundarySet) -> u32 {
    match comptime!(set) {
        BoundarySet::Selected => control[flags::PREPARATION_ACTORS_WORD],
        BoundarySet::Prepared | BoundarySet::Candidates => actors,
    }
}

#[derive(CubeType, CubeLaunch)]
pub(crate) struct BoundaryInput {
    pub scratch: Words,
    pub searches: Words,
    pub control: Box<[u32]>,
    pub dispatches: Words,
    pub actors: u32,
    pub preparation_resets: u32,
    #[cube(comptime)]
    pub set: BoundarySet,
    #[cube(comptime)]
    pub scan: ScanMode,
    #[cube(comptime)]
    pub collection: OrderCollection,
    #[cube(comptime)]
    pub shape: orders::DispatchShape,
}

pub(crate) struct AppendBoundary;

#[cube]
impl Kernel for AppendBoundary {
    type Input = BoundaryInput;

    #[allow(
        clippy::single_match,
        reason = "CubeCL expands match on comptime options but not if let"
    )]
    fn execute(input: BoundaryInput, space: &Partitioning) {
        let scratch = input.scratch;
        let mut searches = input.searches;
        let mut tiles = orders::DispatchTiles::shaped(
            input.control,
            input.dispatches,
            input.preparation_resets,
            comptime!(input.shape),
        );
        let set = comptime!(input.set.set());
        let first = comptime!(set.first());
        let second = comptime!(set.second(input.collection));
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let latch = parallel::reduce::<u32>(
                    tiles.control[LATCH_WORD],
                    comptime!(Reduction::Maximum),
                    &members,
                );
                let domain = boundary_domain(&tiles.control, input.actors, comptime!(input.set));
                let primary = AppendGather::new(
                    input.actors,
                    domain,
                    first,
                    comptime!(input.scan),
                    comptime!(input.collection),
                    comptime!(CountWriter::Boundary),
                );
                if latch == 0 {
                    gather_appended(
                        &scratch,
                        &mut searches,
                        &mut tiles.control,
                        &primary,
                        &members,
                    );
                    match comptime!(second) {
                        Some(list) => {
                            sync_cube();
                            let secondary = AppendGather::new(
                                input.actors,
                                domain,
                                list,
                                comptime!(input.scan),
                                comptime!(input.collection),
                                comptime!(CountWriter::Boundary),
                            );
                            gather_appended(
                                &scratch,
                                &mut searches,
                                &mut tiles.control,
                                &secondary,
                                &members,
                            );
                        }
                        None => (),
                    }
                }
                if members.group == 0 {
                    primary.settle(&scratch, &mut tiles.control, latch, &members);
                    match comptime!(second) {
                        Some(list) => AppendGather::new(
                            input.actors,
                            domain,
                            list,
                            comptime!(input.scan),
                            comptime!(input.collection),
                            comptime!(CountWriter::Boundary),
                        )
                        .settle(
                            &scratch,
                            &mut tiles.control,
                            latch,
                            &members,
                        ),
                        None => (),
                    }
                    if members.unit == 0 {
                        tiles.store_dispatches();
                    }
                }
            }
        }
    }
}
