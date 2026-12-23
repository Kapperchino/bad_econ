use super::scatter::{Posted, Scatter};
use crate::{
    Ticks,
    fault::{Faults, FaultsLaunch},
    stream::{Counts, FieldSpan},
    system,
    table::{ColumnSpan, amount_at, cell_word, set_amount_at},
};
use bad_econ_compute::{
    Device,
    storage::{
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        tiles::Words,
        words::{lt, ticks},
    },
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Extreme {
    Lowest,
    Highest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ExtremePass {
    HighWord,
    LowWord,
    Post,
}

#[derive(CubeType, CubeLaunch)]
struct ExtremeInput {
    source: Words,
    counts: Words,
    table: Words,
    faults: Faults,
    high: Box<[Atomic<u32>]>,
    low: Box<[Atomic<u32>]>,
    capacity: u32,
    count_word: u32,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    target: FieldSpan,
    #[cube(comptime)]
    value: FieldSpan,
    #[cube(comptime)]
    column: ColumnSpan,
    #[cube(comptime)]
    extreme: Extreme,
    #[cube(comptime)]
    pass: ExtremePass,
}

#[cube]
impl ExtremeInput {
    fn ranked(&self, amount: Ticks) -> Ticks {
        match comptime!(self.extreme) {
            Extreme::Highest => amount,
            Extreme::Lowest => ticks(!amount.extract(LOW_WORD), !amount.extract(HIGH_WORD)),
        }
    }

    fn offer(&self, record: u32) {
        let target =
            self.source
                .get(comptime!(self.target.start) * self.capacity + record) as usize;
        let offered = self.ranked(self.source.amount(
            comptime!(self.value.start) * self.capacity + record * comptime!(TICK_WORDS as u32),
        ));
        let high = offered.extract(HIGH_WORD);
        match comptime!(self.pass) {
            ExtremePass::HighWord => {
                self.high[target].fetch_max(high);
            }
            ExtremePass::LowWord => {
                if self.high[target].load() == high {
                    self.low[target].fetch_max(offered.extract(LOW_WORD));
                }
            }
            ExtremePass::Post => {}
        }
    }

    fn post(&mut self, row: u32) {
        let cell = cell_word(self.column, self.base, self.stride, row, 0u32);
        let held = self.ranked(amount_at(&self.table, cell, comptime!(self.column)));
        let best = ticks(
            self.low[row as usize].load(),
            self.high[row as usize].load(),
        );
        if lt(held, best) {
            let posted = self.ranked(best);
            set_amount_at(
                &mut self.table,
                &mut self.faults,
                cell,
                comptime!(self.column),
                posted,
            );
        }
    }
}

#[system(threads)]
fn find_extremes(input: Config<ExtremeInput>, members: Members) {
    let mut input = input.value;
    match comptime!(input.pass) {
        ExtremePass::HighWord | ExtremePass::LowWord => {
            if members.item < input.counts.get(input.count_word) {
                input.offer(members.item);
            }
        }
        ExtremePass::Post => {
            if members.item < input.rows {
                input.post(members.item);
            }
        }
    }
}

impl Extreme {
    pub fn post(self, device: &Device, scatter: &Scatter, posted: &Posted<'_>) {
        let table = posted.table;
        let stream = posted.stream;
        let rows = table.rows.max(1);
        let [high, low] = [(); 2].map(|()| device.empty(rows));
        [&high, &low]
            .into_iter()
            .for_each(|words| device.clear(words));
        [
            (ExtremePass::HighWord, stream.capacity),
            (ExtremePass::LowWord, stream.capacity),
            (ExtremePass::Post, rows),
        ]
        .into_iter()
        .for_each(|(pass, items)| {
            dispatch(device, find_extremes, Tiling::items(items), {
                ExtremeInputLaunch {
                    source: stream.records().buffer_arg(),
                    counts: posted.counts.words.buffer_arg(),
                    table: table.buffer.buffer_arg(),
                    faults: FaultsLaunch::bound(posted.faults.buffer_arg(), posted.kinds.clone()),
                    high: high.buffer_arg(),
                    low: low.buffer_arg(),
                    capacity: stream.capacity as u32,
                    count_word: Counts::count_word(stream.slot) as u32,
                    base: table.base as u32,
                    stride: table.stride as u32,
                    rows: table.rows as u32,
                    target: scatter.target,
                    value: scatter.value,
                    column: table.layout.span(scatter.column),
                    extreme: self,
                    pass,
                }
            });
        });
    }
}
