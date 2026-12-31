use super::Entity;
use crate::{
    table::{Column, ColumnId, ColumnSpan},
    world::{CellRun, Revisions, World},
};
use anyhow::{Result, anyhow};
use std::{marker::PhantomData, ops::Range};

struct RequestedColumn {
    layout: ColumnSpan,
    data: bad_econ_compute::gpu::device::PendingRange,
}

pub struct PendingProjection<T> {
    columns: Vec<RequestedColumn>,
    rows: usize,
    render: fn(&[Vec<u32>], usize) -> T,
}

impl<T> PendingProjection<T> {
    pub fn wait(self) -> Result<Vec<T>> {
        let words = self
            .columns
            .into_iter()
            .map(|column| {
                let words = column.data.wait()?;
                Ok(column.layout.unpacked(&words).into_owned())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((0..self.rows)
            .map(|row| (self.render)(&words, row))
            .collect())
    }
}

pub struct Projection<E, T> {
    entity: PhantomData<E>,
    columns: Vec<ColumnId>,
    render: fn(&[Vec<u32>], usize) -> T,
    previous: Revisions,
}

impl<E: Entity, T> Projection<E, T> {
    #[doc(hidden)]
    pub fn new(fields: &[&'static str], render: fn(&[Vec<u32>], usize) -> T) -> Self {
        Self {
            entity: PhantomData,
            columns: fields
                .iter()
                .map(|&name| ColumnId {
                    table: E::NAME,
                    name,
                })
                .collect(),
            render,
            previous: Revisions::default(),
        }
    }

    pub fn read(&self, world: &World) -> Result<Vec<T>> {
        self.range(world, 0..world.rows::<E>())
    }

    fn checked(world: &World, rows: Range<usize>) -> Result<Range<usize>> {
        (rows.start <= rows.end && rows.end <= world.rows::<E>())
            .then(|| rows.clone())
            .ok_or_else(|| {
                anyhow!(
                    "{} has {} rows, requested {rows:?}",
                    E::NAME,
                    world.rows::<E>()
                )
            })
    }

    pub fn request(&self, world: &World, rows: Range<usize>) -> Result<PendingProjection<T>> {
        let rows = Self::checked(world, rows)?;
        let columns = self
            .columns
            .iter()
            .filter(|_| !rows.is_empty())
            .map(|&column| {
                let table = world.table(E::NAME);
                let layout = table.layout.span(column);
                let width = layout.words as usize;
                let start = table.strip(column, 0).start + width * rows.start;
                let data = world
                    .device
                    .request_range(&table.buffer, start, width * rows.len())?;
                Ok(RequestedColumn { layout, data })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(PendingProjection {
            columns,
            rows: rows.len(),
            render: self.render,
        })
    }

    pub fn range(&self, world: &World, rows: Range<usize>) -> Result<Vec<T>> {
        let rows = Self::checked(world, rows)?;
        match rows.is_empty() {
            true => Ok(Vec::new()),
            false => {
                let runs = self
                    .columns
                    .iter()
                    .map(|&column| CellRun {
                        column,
                        rows: rows.clone(),
                        key: 0,
                    })
                    .collect::<Vec<_>>();
                let words = world.read_cells(&runs)?;
                Ok((0..rows.len())
                    .map(|row| (self.render)(&words, row))
                    .collect())
            }
        }
    }

    pub fn by_id(&self, world: &World, identities: &[u64]) -> Result<Vec<Option<T>>> {
        let rows = world.find_many::<E>(identities)?;
        let runs = rows
            .iter()
            .flatten()
            .flat_map(|&row| {
                self.columns.iter().map(move |&column| CellRun {
                    column,
                    key: 0,
                    rows: row..row + 1,
                })
            })
            .collect::<Vec<_>>();
        let data = world.read_cells(&runs)?;
        let mut values = data.chunks_exact(self.columns.len());
        Ok(rows
            .into_iter()
            .map(|row| {
                row.map(|_| (self.render)(values.next().expect("one result per live row"), 0))
            })
            .collect())
    }

    pub fn changed(&mut self, world: &World) -> Result<Option<Vec<T>>> {
        match self.previous.matches(world, &self.columns) {
            true => Ok(None),
            false => {
                let values = self.read(world)?;
                self.previous = Revisions::of(world, &self.columns);
                Ok(Some(values))
            }
        }
    }
}

#[doc(hidden)]
pub fn decode<C: Column>(words: &[u32], index: usize) -> C::Host {
    let start = index * C::WORDS;
    C::decode(&words[start..start + C::WORDS])
}
