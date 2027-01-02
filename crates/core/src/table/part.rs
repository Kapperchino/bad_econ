use super::{ColumnId, KeySet, PartSchema, TableLayout};
use crate::{
    fault::{Fault, FaultId, Faults},
    gift::AtomicWords,
    system::Unit,
};
use bad_econ_compute::kernel::prelude::*;

pub struct SeatsExhausted;

impl Fault for SeatsExhausted {}

pub(super) const HOME_STRIPS: u32 = 1 << 24;

#[derive(KernelType, KernelArgs, Clone)]
#[expand(derive(Clone))]
pub struct SeatingInput {
    pub seats: AtomicWords,
    pub terms: SeatingTerms,
}

#[derive(KernelType, KernelArgs, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct SeatingTerms {
    pub base: u32,
    pub count: u32,
    pub room: u32,
    pub first: u32,
    pub rows: u32,
}

#[device_fn]
impl SeatingInput {
    pub fn seat(&self, row: u32) -> u32 {
        let terms = self.terms;
        let mut seat = select(row < terms.rows, terms.room + row - terms.first, 0u32);
        if row < terms.first {
            seat = self.seats[(terms.base + row) as usize].load();
        }
        seat
    }

    pub fn occupy(&self, row: u32, vacant: bool, faults: &mut Faults) -> u32 {
        let terms = self.terms;
        let mut seat = self.seat(row);
        if seat == 0u32 && row < terms.first && !vacant {
            let free = self.seats[terms.count as usize].fetch_add(1u32);
            if free < terms.room {
                let held =
                    self.seats[(terms.base + row) as usize].compare_exchange_weak(0u32, free);
                seat = select(held == 0u32, free, held);
            }
            faults.raise(
                comptime!(FaultId::of::<SeatsExhausted>()),
                free >= terms.room,
            );
        }
        seat
    }
}

impl SeatingInputExpand {
    pub(crate) fn of(unit: &Unit<'_>, part: PartSchema) -> Self {
        Self {
            seats: *unit.arguments.read::<AtomicWords>(part.store),
            terms: *unit.arguments.read::<SeatingTerms>(part.seats),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Home {
    Table,
    Part(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Homes {
    Alone(Home),
    Shared { part: usize, keys: KeySet },
}

impl Homes {
    pub fn of(parts: &[TableLayout], column: ColumnId) -> Self {
        let mut kept = parts.iter().map(|part| part.kept(column)).enumerate();
        kept.find_map(|(at, kept)| {
            kept.map(|keys| match keys {
                KeySet::Every => Self::Alone(Home::Part(at)),
                keys => Self::Shared { part: at, keys },
            })
        })
        .unwrap_or(Self::Alone(Home::Table))
    }

    pub fn of_key(self, key: u32) -> Home {
        match self {
            Self::Alone(home) => home,
            Self::Shared { part, keys } => match keys.holds(key) {
                true => Home::Part(part),
                false => Home::Table,
            },
        }
    }

    pub fn alone(self, column: ColumnId) -> Home {
        match self {
            Self::Alone(home) => home,
            Self::Shared { .. } => panic!(
                "the keys of {}::{} lie in two places",
                column.table, column.name
            ),
        }
    }
}

impl Home {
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
