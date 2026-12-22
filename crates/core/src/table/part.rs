use super::{ColumnId, TableLayout};
use crate::{
    fault::{Fault, FaultId, Faults},
    gift::AtomicWords,
};
use cubecl::prelude::*;

pub struct SeatsExhausted;

impl Fault for SeatsExhausted {}

pub(super) const HOME_STRIPS: u32 = 1 << 24;

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct SeatingInput {
    pub seats: AtomicWords,
    pub count: u32,
    pub room: u32,
    pub first: u32,
    pub rows: u32,
}

#[cube]
impl SeatingInput {
    pub fn seat(&self, row: u32) -> u32 {
        let mut seat = select(row < self.rows, self.room + row - self.first, 0u32);
        if row < self.first {
            seat = self.seats[row as usize].load();
        }
        seat
    }

    pub fn occupy(&self, row: u32, vacant: bool, faults: &mut Faults) -> u32 {
        let mut seat = self.seat(row);
        if seat == 0u32 && row < self.first && !vacant {
            let free = self.seats[self.count as usize].fetch_add(1u32);
            if free < self.room {
                let held = self.seats[row as usize].compare_exchange_weak(0u32, free);
                seat = select(held == 0u32, free, held);
            }
            faults.raise(
                comptime!(FaultId::of::<SeatsExhausted>()),
                free >= self.room,
            );
        }
        seat
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Home {
    Table,
    Part(usize),
}

impl Home {
    pub fn of(parts: &[TableLayout], column: ColumnId) -> Self {
        parts
            .iter()
            .position(|part| part.lists(column))
            .map_or(Self::Table, Self::Part)
    }

    pub fn number(self) -> u32 {
        match self {
            Self::Table => 0,
            Self::Part(at) => at as u32 + 1,
        }
    }

    pub fn index(self, strip: u32) -> u32 {
        assert!(strip < HOME_STRIPS, "strip {strip} lies past every home");
        self.number() * HOME_STRIPS + strip
    }

    pub fn layout<'a>(self, table: &'a TableLayout, parts: &'a [TableLayout]) -> &'a TableLayout {
        match self {
            Self::Table => table,
            Self::Part(at) => &parts[at],
        }
    }
}
