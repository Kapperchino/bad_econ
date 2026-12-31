use super::{
    Entity,
    frame::{Frame, Packed, Selection, Snapshot},
};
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

#[derive(Debug, PartialEq)]
pub struct ChangedRow<T> {
    pub index: usize,
    pub value: T,
}

#[derive(Debug, PartialEq)]
pub struct Delta<T> {
    pub rows: usize,
    pub changes: Vec<ChangedRow<T>>,
}

struct Rendered {
    field: Option<ColumnId>,
    visibility: Revisions,
    data: Revisions,
    positions: crate::Buffer,
    frame: Frame,
}

pub struct Projection<E, T> {
    entity: PhantomData<E>,
    columns: Vec<ColumnId>,
    render: fn(&[Vec<u32>], usize) -> T,
    previous: Revisions,
    snapshot: Option<Snapshot>,
    rendered: std::sync::Mutex<Option<Rendered>>,
    patches: Option<Snapshot>,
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
            snapshot: None,
            rendered: std::sync::Mutex::default(),
            patches: None,
        }
    }

    pub fn evaluate(&self, world: &mut World) -> Result<Vec<T>> {
        world.evaluate(&self.columns)?;
        self.read(world)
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

    pub fn visible_buffer(&self, world: &World, field: &str) -> Result<Frame> {
        let id = world
            .table(E::NAME)
            .schema
            .columns
            .iter()
            .find(|column| column.id.name == field)
            .ok_or_else(|| anyhow!("{} has no visibility field {field}", E::NAME))?
            .id;
        self.render_frame(world, Some(id))
    }

    pub fn frame(&self, world: &World) -> Result<Frame> {
        match E::VISIBILITY {
            Some(field) => self.visible_buffer(world, field),
            None => self.render_frame(world, None),
        }
    }

    fn render_frame(&self, world: &World, field: Option<ColumnId>) -> Result<Frame> {
        let mut last = self.rendered.lock().expect("projection frame");
        let previous = last
            .as_ref()
            .filter(|old| old.field == field && old.visibility.matches(world, field.as_slice()));
        match previous {
            Some(saved) if saved.data.matches(world, &self.columns) => Ok(saved.frame.clone()),
            _ => {
                let selection = match (field, previous) {
                    (None, _) => Selection::All,
                    (Some(_), Some(saved)) => Selection::Reuse(&saved.positions),
                    (Some(id), None) => Selection::Visible(id),
                };
                let packed = Packed::new(world, &self.columns, selection)?;
                *last = Some(Rendered {
                    field,
                    visibility: Revisions::of(world, field.as_slice()),
                    data: Revisions::of(world, &self.columns),
                    positions: packed.positions,
                    frame: packed.frame.clone(),
                });
                Ok(packed.frame)
            }
        }
    }

    pub fn changed_buffer(&mut self, world: &World) -> Result<Option<Frame>> {
        match self.patches.as_ref() {
            Some(last) if last.revisions.matches(world, &self.columns) => Ok(None),
            last => {
                let packed = Packed::new(world, &self.columns, Selection::Changes(last))?;
                self.patches = packed.snapshot;
                Ok(Some(packed.frame))
            }
        }
    }

    pub fn changed_rows(&mut self, world: &World) -> Result<Delta<T>> {
        let rows = world.rows::<E>();
        let unchanged = self
            .snapshot
            .as_ref()
            .is_some_and(|old| old.revisions.matches(world, &self.columns));
        let changes = match unchanged {
            true => Vec::new(),
            false => {
                let packed = Packed::new(
                    world,
                    &self.columns,
                    Selection::Changes(self.snapshot.as_ref()),
                )?;
                let frame = packed.frame;
                let data = world.device.read_counted(&frame.buffer, frame.stride, 0)?;
                let mut words = self
                    .columns
                    .iter()
                    .map(|&id| {
                        let width = world.table(E::NAME).layout.span(id).value_words();
                        vec![0; width as usize]
                    })
                    .collect::<Vec<_>>();
                self.snapshot = packed.snapshot;
                data.chunks_exact(frame.stride)
                    .map(|row| {
                        let mut values = &row[1..];
                        for field in &mut words {
                            let (first, rest) = values.split_at(field.len());
                            field.copy_from_slice(first);
                            values = rest;
                        }
                        ChangedRow {
                            index: row[0] as usize,
                            value: (self.render)(&words, 0),
                        }
                    })
                    .collect()
            }
        };
        Ok(Delta { rows, changes })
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
