use crate::{
    Ticks,
    stream::{Counts, FieldSpan, StreamStore},
    system,
    table::ColumnSpan,
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    storage::{
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        tiles::Words,
        words::{lt, ticks},
    },
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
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
        let cell = self.base
            + comptime!(self.column.start) * self.stride
            + row * comptime!(TICK_WORDS as u32);
        let held = self.ranked(self.table.amount(cell));
        let best = ticks(
            self.low[row as usize].load(),
            self.high[row as usize].load(),
        );
        if lt(held, best) {
            let posted = self.ranked(best);
            self.table.set_amount(cell, posted);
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

pub(super) struct Reaching<'a> {
    pub counts: &'a Counts,
    pub table: &'a TableStore,
    pub stream: &'a StreamStore,
    pub target: FieldSpan,
    pub value: FieldSpan,
    pub column: ColumnSpan,
}

impl Reaching<'_> {
    pub fn run(&self, device: &Device, extreme: Extreme) {
        let rows = self.table.rows.max(1);
        let [high, low] = [(); 2].map(|()| device.empty(rows));
        [&high, &low]
            .into_iter()
            .for_each(|words| device.clear(words));
        [
            (ExtremePass::HighWord, self.stream.capacity),
            (ExtremePass::LowWord, self.stream.capacity),
            (ExtremePass::Post, rows),
        ]
        .into_iter()
        .for_each(|(pass, items)| {
            dispatch::<_, ExtremeInput>(
                device,
                find_extremes,
                Tiling::whole(ITEMS, items, device.workgroup()),
                |_| ExtremeInputLaunch {
                    source: self.stream.records().buffer_arg(),
                    counts: self.counts.words.buffer_arg(),
                    table: self.table.buffer.buffer_arg(),
                    high: high.buffer_arg(),
                    low: low.buffer_arg(),
                    capacity: self.stream.capacity as u32,
                    count_word: Counts::count_word(self.stream.slot) as u32,
                    base: self.table.base as u32,
                    stride: self.table.stride as u32,
                    rows: self.table.rows as u32,
                    target: self.target,
                    value: self.value,
                    column: self.column,
                    extreme,
                    pass,
                },
            );
        });
    }
}
