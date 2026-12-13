use crate::tables::{final_sales, firm_tail};
use anyhow::{Result, anyhow};
use bad_econ_compute::storage::words::{Ticks, read_ticks, store, zero};
use bad_econ_compute::storage::{layout::TICK_WORDS, tiles::Words};
use bad_econ_domain::{BASE_FIELDS, ColumnIndex, Good, Scenario, StateLayout};
use cubecl::prelude::*;
use std::ops::Range;

pub const FIRM_ALIGNMENT: usize = 256;
const GOODS: usize = Good::COUNT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    Actors(usize),
    Firms(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LedgerShape {
    pub stride: usize,
    pub first_firm: usize,
    pub ring: usize,
    pub fields: usize,
    pub firm_tail: usize,
    pub final_sales: usize,
}

impl LedgerShape {
    pub fn of(scenario: &Scenario, stride: usize) -> Self {
        let layout = scenario.layout();
        Self {
            stride,
            first_firm: scenario.population_rows() / FIRM_ALIGNMENT * FIRM_ALIGNMENT,
            ring: layout.ring(),
            fields: layout.fields(),
            firm_tail: firm_tail(layout),
            final_sales: final_sales(layout),
        }
    }

    pub fn actor_fields(self) -> usize {
        self.firm_tail + GOODS
    }

    pub fn firm_fields(self) -> usize {
        self.fields - self.actor_fields()
    }

    pub fn firm_rows(self) -> usize {
        self.stride - self.first_firm
    }

    pub fn firm_cells(self) -> usize {
        self.actor_fields() * self.stride
    }

    pub fn cells(self) -> usize {
        self.firm_cells() + self.firm_fields() * self.firm_rows()
    }

    pub fn words(self) -> usize {
        self.cells() * TICK_WORDS
    }

    pub fn ring_words(self) -> Range<usize> {
        let words = self.stride * TICK_WORDS;
        BASE_FIELDS * words..StateLayout::ring_end_for(self.ring) * words
    }

    pub fn with_stride(self, stride: usize) -> Self {
        Self { stride, ..self }
    }

    pub fn segment(self, field: usize) -> Segment {
        match field {
            field if field < self.firm_tail => Segment::Actors(field),
            field if field < self.final_sales => Segment::Firms(field - self.firm_tail),
            field if field < self.final_sales + GOODS => {
                Segment::Actors(field - self.final_sales + self.firm_tail)
            }
            field => Segment::Firms(field - self.firm_tail - GOODS),
        }
    }

    pub fn cell(self, column: impl Into<ColumnIndex>, row: usize) -> Option<usize> {
        match self.segment(column.into().get()) {
            Segment::Actors(index) => Some(index * self.stride + row),
            Segment::Firms(index) => row
                .checked_sub(self.first_firm)
                .map(|firm| self.firm_cells() + index * self.firm_rows() + firm),
        }
    }

    pub fn held(self, column: impl Into<ColumnIndex>, rows: Range<usize>) -> Range<usize> {
        match self.segment(column.into().get()) {
            Segment::Actors(_) => rows,
            Segment::Firms(_) => {
                let start = rows.start.max(self.first_firm).min(rows.end);
                start..rows.end
            }
        }
    }

    pub fn store(self, values: &[u64], rows: usize) -> Result<Vec<u64>> {
        let logical = rows * self.fields;
        (0..self.fields)
            .filter(|&field| matches!(self.segment(field), Segment::Firms(_)))
            .find(|field| {
                values[field * rows..field * rows + self.first_firm.min(rows)]
                    .iter()
                    .any(|&value| value != 0)
            })
            .map_or(Ok(()), |field| {
                Err(anyhow!("a household holds firm-only column {field}"))
            })?;
        let mut cells = vec![0; self.cells()];
        (0..self.fields).for_each(|field| {
            let column = &values[field * rows..(field + 1) * rows];
            let (start, column) = match self.segment(field) {
                Segment::Actors(index) => (index * self.stride, column),
                Segment::Firms(index) => (
                    self.firm_cells() + index * self.firm_rows(),
                    &column[self.first_firm.min(rows)..],
                ),
            };
            cells[start..start + column.len()].copy_from_slice(column);
        });
        cells.extend_from_slice(&values[logical..]);
        Ok(cells)
    }

    pub fn load(self, cells: &[u64], rows: usize) -> Vec<u64> {
        let mut values = vec![0; rows * self.fields];
        (0..self.fields).for_each(|field| {
            let column = &mut values[field * rows..(field + 1) * rows];
            let (start, column) = match self.segment(field) {
                Segment::Actors(index) => (index * self.stride, column),
                Segment::Firms(index) => (
                    self.firm_cells() + index * self.firm_rows(),
                    &mut column[self.first_firm.min(rows)..],
                ),
            };
            column.copy_from_slice(&cells[start..start + column.len()]);
        });
        values.extend_from_slice(&cells[self.cells()..]);
        values
    }

    pub fn launch(self) -> StoredShapeLaunch {
        StoredShapeLaunch {
            stride: self.stride as u32,
            first_firm: self.first_firm as u32,
            firm_tail: self.firm_tail as u32,
            final_sales: self.final_sales as u32,
        }
    }
}

#[derive(CubeType, CubeLaunch, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct StoredShape {
    pub stride: u32,
    pub first_firm: u32,
    pub firm_tail: u32,
    pub final_sales: u32,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct StoredColumn {
    pub origin: u32,
    pub first: u32,
}

#[cube]
impl StoredShape {
    pub fn actors(&self, index: u32) -> StoredColumn {
        StoredColumn {
            origin: index * self.stride,
            first: 0u32,
        }
    }

    pub fn firms(&self, index: u32) -> StoredColumn {
        StoredColumn {
            origin: (self.firm_tail + comptime!(GOODS as u32)) * self.stride
                + index * (self.stride - self.first_firm)
                - self.first_firm,
            first: self.first_firm,
        }
    }

    pub fn logical(&self, field: u32) -> StoredColumn {
        let past_final = field >= self.final_sales + comptime!(GOODS as u32);
        let is_final = field >= self.final_sales && !past_final;
        let firm = field >= self.firm_tail && !is_final;
        let firms =
            self.firms(field - self.firm_tail - select(past_final, comptime!(GOODS as u32), 0u32));
        let actors = self.actors(select(
            is_final,
            field - self.final_sales + self.firm_tail,
            field,
        ));
        StoredColumn {
            origin: select(firm, firms.origin, actors.origin),
            first: select(firm, firms.first, actors.first),
        }
    }
}

#[cube]
impl StoredColumn {
    pub fn holds(&self, actor: u32) -> bool {
        actor >= self.first
    }

    pub fn cell(&self, actor: u32) -> u32 {
        self.origin + actor
    }

    pub fn load(&self, words: &Words, actor: u32) -> Ticks {
        let held = self.holds(actor);
        let value = read_ticks(words, select(held, self.cell(actor), 0u32));
        select(held, value, zero())
    }

    pub fn store(&self, words: &mut Words, actor: u32, value: Ticks) {
        if self.holds(actor) {
            store(words, self.cell(actor), value);
        }
    }
}
