use super::{Partition, World};
use crate::table::{ColumnId, ColumnSpan};
use bad_econ_compute::gpu::device::Piece;
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellRun {
    pub column: ColumnId,
    pub key: u32,
    pub rows: Range<usize>,
}

pub(super) type SeatWords = BTreeMap<&'static str, Vec<u32>>;

pub(super) struct StoredRun<'a> {
    pub cells: Piece,
    run: &'a CellRun,
    span: ColumnSpan,
    partition: Option<Partition>,
}

impl<'a> StoredRun<'a> {
    pub fn of(world: &World, run: &'a CellRun) -> Self {
        let home = world.home_of(run.column, run.key);
        let span = home.layout.span(run.column);
        let width = span.words as usize;
        let strip = home.strip(run.column, run.key);
        let partition = world
            .tables
            .partition(run.column)
            .filter(|held| held.cells.layout.holds(run.column, run.key));
        let words = match partition {
            None => strip.start + run.rows.start * width..strip.start + run.rows.end * width,
            Some(_) => strip,
        };
        Self {
            cells: Piece::of(&home.buffer, words),
            run,
            span,
            partition,
        }
    }

    pub fn seats(&self) -> Option<(&'static str, Piece)> {
        self.partition.as_ref().map(|held| {
            let first = held.seats.base;
            let words = first..first + held.seating.first;
            (held.part.name, Piece::of(&held.seats.buffer, words))
        })
    }

    pub fn unpacked(&self, held: Vec<u32>, seats: &SeatWords) -> Vec<u32> {
        let stored = match &self.partition {
            None => held,
            Some(Partition { part, seating, .. }) => {
                let width = self.span.words as usize;
                let mut target = vec![0; seating.rows * width];
                let seated = seating.seated(&seats[part.name]);
                seating.spread(&seated, width, &held, &mut target);
                target[self.run.rows.start * width..self.run.rows.end * width].to_vec()
            }
        };
        self.span.unpacked(&stored).into_owned()
    }
}

#[derive(Default)]
pub struct CellCache {
    runs: Vec<CellRun>,
    stamps: Vec<super::Revisions>,
    values: Vec<Vec<u32>>,
}

impl CellCache {
    pub fn read(&mut self, world: &World, runs: &[CellRun]) -> anyhow::Result<&[Vec<u32>]> {
        let pending = runs
            .iter()
            .enumerate()
            .filter(|(i, run)| {
                self.runs.get(*i) != Some(*run) || !self.stamps[*i].matches(world, &[run.column])
            })
            .map(|(i, run)| (i, run.clone()))
            .collect::<Vec<_>>();
        if !pending.is_empty() {
            let (indices, changed): (Vec<_>, Vec<_>) = pending.into_iter().unzip();
            let values = world.read_cells(&changed)?;
            self.values.resize_with(runs.len(), Vec::new);
            self.stamps
                .resize_with(runs.len(), super::Revisions::default);
            for (i, value) in indices.into_iter().zip(values) {
                self.values[i] = value;
                self.stamps[i] = super::Revisions::of(world, &[runs[i].column]);
            }
        }
        self.values.truncate(runs.len());
        self.stamps.truncate(runs.len());
        runs.clone_into(&mut self.runs);
        Ok(&self.values)
    }
}
