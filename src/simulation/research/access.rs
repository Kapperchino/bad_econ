use super::{kernels::ResearchInput, layout::*};
use crate::simulation::system::WORD;
use crate::{
    domain::{Field, Good, GoodAccount, MillModel},
    simulation::{
        economy::state::good_column,
        storage::{
            flags::{FaultFlags, KernelFaults},
            layout::TICK_WORDS,
            rows::RowIndex,
            tiles::Words,
            words::*,
        },
        system::Partitioning,
    },
};

#[derive(CubeType, Clone, Copy)]
pub(super) struct ShardRange {
    count: usize,
    chunk: usize,
    shard: usize,
}

#[cube]
impl ShardRange {
    pub fn new(count: usize, shards: usize, shard: usize) -> ShardRange {
        ShardRange {
            count,
            chunk: ceildiv(count as u32, shards as u32) as usize,
            shard,
        }
    }

    pub fn start(&self) -> usize {
        self.shard * self.chunk
    }

    pub fn end(&self) -> usize {
        min((self.shard + 1) * self.chunk, self.count)
    }
}
use cubecl::prelude::*;

#[derive(CubeType, Clone)]
pub(super) struct ActorWords {
    words: Words,
    stride: u32,
}

#[cube]
impl ActorWords {
    pub fn new(words: Words, stride: u32) -> ActorWords {
        ActorWords { words, stride }
    }

    fn word(&self, field: u32, actor: u32) -> u32 {
        (field * self.stride + actor) * comptime!(TICK_WORDS as u32)
    }

    pub fn value_at(&self, field: u32, actor: u32) -> Ticks {
        self.words.amount(self.word(field, actor))
    }

    pub fn value(&self, #[comptime] field: Field, actor: u32) -> Ticks {
        self.value_at(comptime!(field as u32), actor)
    }

    pub fn good_value(&self, #[comptime] account: GoodAccount, good: u32, actor: u32) -> Ticks {
        self.value_at(good_column(account, good), actor)
    }

    pub fn set_at(&mut self, field: u32, actor: u32, value: Ticks) {
        let word = self.word(field, actor);
        self.words.set_amount(word, value);
    }

    pub fn set(&mut self, #[comptime] field: Field, actor: u32, value: Ticks) {
        self.set_at(comptime!(field as u32), actor, value);
    }

    pub fn set_number(&mut self, #[comptime] field: Field, actor: u32, value: u32) {
        self.set(field, actor, ticks(value, 0));
    }

    pub fn set_good(
        &mut self,
        #[comptime] account: GoodAccount,
        good: u32,
        actor: u32,
        value: Ticks,
    ) {
        self.set_at(good_column(account, good), actor, value);
    }

    pub fn increase(
        &mut self,
        control: &mut [u32],
        #[comptime] field: Field,
        actor: u32,
        amount: Ticks,
    ) {
        let total = plus(self.value(field, actor), amount).record(control);
        self.set(field, actor, total);
    }

    pub fn main(input: &mut ResearchInput, space: &Partitioning) -> ActorWords {
        ActorWords::new(
            Words::of(&input.main.tile_mut(space), WORD),
            input.config.parameters.state_stride,
        )
    }

    pub fn cap_plan(&mut self, firm: u32, capacity: Ticks) {
        let capped = minimum(self.value(Field::Plan, firm), capacity);
        self.set(Field::Plan, firm, capped);
        self.set(Field::Slots, firm, capped);
    }
}

#[derive(CubeType)]
pub(super) struct ResearchRow {
    pub definition: RowIndex,
    pub saved: RowIndex,
}

#[cube]
impl ResearchRow {
    fn new(definition: u32, state: u32, count: u32, id: usize) -> Self {
        ResearchRow {
            definition: RowIndex::new(definition as usize, count as usize, id),
            saved: RowIndex::new(state as usize, count as usize, id),
        }
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct ResearchParameters {
    #[cube(comptime)]
    pub mills: MillModel,
    pub state_stride: u32,
    pub tables: ResearchTables,
}

#[cube]
impl ResearchParameters {
    pub fn count(&self, #[comptime] table: ResearchTable) -> u32 {
        match table {
            ResearchTable::Lab => self.tables.lab_count,
            ResearchTable::Project => self.tables.project_count,
            ResearchTable::Machine => self.tables.machine_count,
            ResearchTable::Stock => self.tables.stock_count,
            ResearchTable::Strike => self.tables.strike_count,
        }
    }

    pub fn contains(&self, #[comptime] table: ResearchTable, id: usize) -> bool {
        id < self.count(table) as usize
    }

    pub fn row(&self, #[comptime] table: ResearchTable, id: usize) -> ResearchRow {
        match table {
            ResearchTable::Lab => ResearchRow::new(
                self.tables.labs,
                self.tables.lab_state,
                self.tables.lab_count,
                id,
            ),
            ResearchTable::Project => ResearchRow::new(
                self.tables.projects,
                self.tables.project_state,
                self.tables.project_count,
                id,
            ),
            ResearchTable::Machine => ResearchRow::new(
                self.tables.machines,
                self.tables.machine_state,
                self.tables.machine_count,
                id,
            ),
            ResearchTable::Stock => ResearchRow::new(
                self.tables.stocks,
                self.tables.stock_state,
                self.tables.stock_count,
                id,
            ),
            ResearchTable::Strike => ResearchRow::new(
                self.tables.strikes,
                self.tables.strike_state,
                self.tables.strike_count,
                id,
            ),
        }
    }

    pub fn shard(
        &self,
        #[comptime] table: ResearchTable,
        shards: usize,
        shard: usize,
    ) -> ShardRange {
        ShardRange::new(self.count(table) as usize, shards, shard)
    }

    pub fn method(&self, id: u32) -> RowIndex {
        RowIndex::new(
            self.tables.methods as usize,
            self.tables.method_count as usize,
            id as usize,
        )
    }
}

#[cube]
pub(super) fn record_mismatch(control: &mut [u32]) {
    KernelFaults::new(comptime!(FaultFlags::RESEARCH_MISMATCH)).record(control);
}

#[derive(CubeType, Clone)]
pub(super) struct ResearchWords {
    words: Words,
}

#[cube]
impl ResearchWords {
    pub fn new(words: Words) -> Self {
        ResearchWords { words }
    }

    pub fn number(&self, row: &RowIndex, #[comptime] field: usize) -> u32 {
        self.words.get(row.field(field, 1usize) as u32)
    }

    pub fn set_number(&mut self, row: &RowIndex, #[comptime] field: usize, value: u32) {
        self.words.set(row.field(field, 1usize) as u32, value);
    }

    pub fn amount(&self, row: &RowIndex, #[comptime] field: usize) -> Ticks {
        self.words.amount(row.field(field, TICK_WORDS) as u32)
    }

    pub fn set_amount(&mut self, row: &RowIndex, #[comptime] field: usize, value: Ticks) {
        self.words
            .set_amount(row.field(field, TICK_WORDS) as u32, value);
    }

    pub fn increase(
        &mut self,
        row: &RowIndex,
        #[comptime] field: usize,
        value: Ticks,
        control: &mut [u32],
    ) {
        let sum = plus(self.amount(row, field), value).record(control);
        self.set_amount(row, field, sum);
    }

    pub fn project_input(&self, project: &RowIndex, good: usize) -> u32 {
        self.words
            .get((project.field(ProjectLayout::INPUTS, Good::COUNT) + good) as u32)
    }

    fn consumed_word(&self, lab: &RowIndex, good: usize) -> u32 {
        (lab.field(LabState::CONSUMED, Good::COUNT * TICK_WORDS) + good * TICK_WORDS) as u32
    }

    pub fn lab_consumed(&self, lab: &RowIndex, good: usize) -> Ticks {
        self.words.amount(self.consumed_word(lab, good))
    }

    pub fn consume(&mut self, lab: &RowIndex, good: usize, used: Ticks, control: &mut [u32]) {
        let word = self.consumed_word(lab, good);
        let sum = plus(self.words.amount(word), used).record(control);
        self.words.set_amount(word, sum);
    }

    pub fn lab_access(&self, lab: &RowIndex) -> u32 {
        self.number(lab, LabState::DISCOVERED)
            & self.number(lab, LabState::MASTERED)
            & self.number(lab, LabState::PERMITTED)
            & self.number(lab, LabState::ADOPTED)
    }

    pub fn adopt(&mut self, lab: &RowIndex) {
        let mastered =
            self.number(lab, LabState::MASTERED) | self.number(lab, LabState::DISCOVERED);
        let adopted = self.number(lab, LabState::ADOPTED)
            | (mastered & self.number(lab, LabState::PERMITTED));
        self.set_number(lab, LabState::MASTERED, mastered);
        self.set_number(lab, LabState::ADOPTED, adopted);
    }

    pub fn state(input: &mut ResearchInput, space: &Partitioning) -> ResearchWords {
        ResearchWords::new(Words::of(&input.state.tile_mut(space), WORD))
    }

    pub fn records(config: &KernelResearchConfig, space: &Partitioning) -> ResearchWords {
        ResearchWords::new(Words::of(&config.records.tile(space), WORD))
    }
}
