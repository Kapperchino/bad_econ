use super::layout::*;
pub use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::TICK_WORDS,
    rows::RowIndex,
    tiles::Words,
    words::*,
};
use bad_econ_compute::system::AsBufferArg;
use bad_econ_domain::{Field, Good, MillModel};
use bad_econ_world::state::Ledger;
use burn_wgpu::CubeTensor;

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

#[cube]
pub(super) fn cap_plan(ledger: &mut Ledger<'_>, firm: u32, capacity: Ticks) {
    let capped = minimum(ledger.value(Field::Plan, firm), capacity);
    ledger.set(Field::Plan, firm, capped);
    ledger.set(Field::Slots, firm, capped);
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

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct ResearchWords {
    words: Words,
}

impl ResearchWords {
    pub fn launch(words: &CubeTensor) -> ResearchWordsLaunch {
        ResearchWordsLaunch {
            words: words.buffer_arg(),
        }
    }
}

#[cube]
impl ResearchWords {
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
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ResearchStore {
    pub parameters: ResearchParameters,
    pub records: ResearchWords,
    pub state: ResearchWords,
}
