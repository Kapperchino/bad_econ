use crate::{
    Buffer, system,
    table::ColumnId,
    world::{Revisions, World},
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    parallel::{ScanHierarchy, scan},
    storage::{layout::LOW_WORD, tiles::Words},
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::{prelude::*, storage::ManagedResource};
use std::sync::Arc;

#[derive(Clone)]
pub struct Frame {
    pub buffer: Buffer,
    pub stride: usize,
    pub capacity: usize,
}

impl Frame {
    pub fn wgpu(&self) -> Result<ManagedResource<cubecl::wgpu::WgpuResource>> {
        use cubecl::wgpu::{AutoCompiler, WgpuServer};
        self.buffer.client.flush()?;
        Ok(self
            .buffer
            .client
            .get_resource::<WgpuServer<AutoCompiler>>(self.buffer.handle.clone())?)
    }

    #[cfg(target_os = "macos")]
    pub fn metal(&self) -> Result<ManagedResource<cubecl::metal::memory::MetalResource>> {
        self.buffer.client.flush()?;
        Ok(self
            .buffer
            .client
            .get_resource::<cubecl::metal::compute::MetalServer>(self.buffer.handle.clone())?)
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Field {
    offset: u32,
    stored: u32,
    width: u32,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Pass {
    Compare,
    All,
    Visible,
    Copy,
}

#[derive(CubeType, CubeLaunch)]
struct Project {
    source: Words,
    previous: Words,
    current: Words,
    positions: Words,
    output: Words,
    rows: u32,
    previous_rows: u32,
    visible: u32,
    stride: u32,
    #[cube(comptime)]
    fields: Arc<[Field]>,
    #[cube(comptime)]
    pass: Pass,
}

#[cube]
impl Project {
    fn write(&mut self, row: u32, offset: u32) {
        let mut changed = row >= self.previous_rows;
        let mut slot = offset;
        #[unroll]
        for index in 0..comptime!(self.fields.len()) {
            let field = comptime!(self.fields[index]);
            let start = comptime!(field.offset) + row * comptime!(field.stored);
            #[unroll]
            for word in 0..comptime!(field.width) {
                let mut value = 0u32;
                #[comptime]
                if comptime!(field.stored == field.width) {
                    value = self.source.get(start + word);
                } else if word == comptime!(LOW_WORD as u32) {
                    value = self.source.get(start);
                }
                match comptime!(self.pass) {
                    Pass::Compare => {
                        if row < self.previous_rows {
                            changed = changed || self.previous.get(slot) != value;
                        }
                        self.current.set(slot, value);
                    }
                    _ => self.output.set(slot, value),
                }
                slot += 1;
            }
        }
        #[comptime]
        if comptime!(self.pass == Pass::Compare) {
            self.positions.set(row, u32::cast_from(changed));
        }
    }
}

#[system(threads)]
fn project(input: Config<Project>, members: Members) {
    let mut p = input.value;
    let row = members.item;
    if row < p.rows {
        match comptime!(p.pass) {
            Pass::Compare => p.write(row, row * (p.stride - 1)),
            Pass::All => {
                if row == 0 {
                    p.output.set(0, p.rows);
                }
                let at = 1 + row * p.stride;
                p.output.set(at, row);
                p.write(row, at + 1);
            }
            Pass::Visible => {
                let show = p.source.get(p.visible + row) != 0;
                p.positions.set(row, u32::cast_from(show));
            }
            Pass::Copy => {
                let place = p.positions.get(row);
                if row == 0 {
                    p.output.set(0, p.positions.get(p.rows - 1));
                }
                let mut prior = 0u32;
                if row > 0 {
                    prior = p.positions.get(row - 1);
                }
                if place > prior {
                    let at = 1 + prior * p.stride;
                    p.output.set(at, row);
                    p.write(row, at + 1);
                }
            }
        }
    }
}

pub(super) struct Snapshot {
    pub revisions: Revisions,
    rows: usize,
    words: Buffer,
}

pub(super) enum Selection<'a> {
    Changes(Option<&'a Snapshot>),
    Visible(ColumnId),
    All,
    Reuse(&'a Buffer),
}

pub(super) struct Packed {
    pub frame: Frame,
    pub positions: Buffer,
    pub snapshot: Option<Snapshot>,
}

impl Packed {
    pub fn new(world: &World, columns: &[ColumnId], selection: Selection<'_>) -> Result<Self> {
        let device = &world.device;
        let table = world.table(columns[0].table);
        let rows = table.rows;
        let fields: Arc<[Field]> = columns
            .iter()
            .map(|&id| {
                let layout = table.layout.span(id);
                Field {
                    offset: table.strip(id, 0).start as u32,
                    stored: layout.words,
                    width: layout.value_words(),
                }
            })
            .collect();
        let stride = 1 + fields.iter().map(|f| f.width as usize).sum::<usize>();
        let size = rows
            .checked_mul(stride)
            .filter(|&size| size < u32::MAX as usize)
            .context("projection exceeds the GPU address space")?;
        let positions = match selection {
            Selection::All => device.blank(),
            Selection::Reuse(positions) => positions.clone(),
            _ => device.empty(
                ScanHierarchy::new(0, rows, device.workgroup(), 1)
                    .end
                    .max(1),
            ),
        };
        let buffer = device.empty(1 + size);
        let mut previous = device.blank();
        let mut previous_rows = 0;
        let mut visible = 0;
        let first = match selection {
            Selection::All => Pass::All,
            Selection::Reuse(_) => Pass::Copy,
            Selection::Visible(id) => {
                let span = table.layout.span(id);
                (span.value_words() == 1)
                    .then_some(())
                    .context("visibility needs a single word")?;
                visible = table.strip(id, 0).start;
                Pass::Visible
            }
            Selection::Changes(old) => {
                if let Some(snapshot) = old
                    && snapshot.words.handle.service == table.buffer.handle.service
                {
                    previous = snapshot.words.clone();
                    previous_rows = snapshot.rows;
                }
                Pass::Compare
            }
        };
        let current = match first {
            Pass::Compare => device.empty((rows * (stride - 1)).max(1)),
            _ => device.blank(),
        };
        let launch = |pass| {
            dispatch(
                device,
                project,
                Tiling::items(rows),
                ProjectLaunch {
                    source: table.buffer.buffer_arg(),
                    previous: previous.buffer_arg(),
                    current: current.buffer_arg(),
                    positions: positions.buffer_arg(),
                    output: buffer.buffer_arg(),
                    rows: rows as u32,
                    previous_rows: previous_rows as u32,
                    visible: visible as u32,
                    stride: stride as u32,
                    fields: fields.clone(),
                    pass,
                },
            )
        };
        match rows {
            0 => device.clear(&buffer),
            _ if matches!(first, Pass::All | Pass::Copy) => launch(first),
            _ => {
                launch(first);
                scan(device, &positions, 0, rows);
                launch(Pass::Copy);
            }
        }
        Ok(Self {
            positions,
            frame: Frame {
                buffer,
                stride,
                capacity: rows,
            },
            snapshot: (first == Pass::Compare).then(|| Snapshot {
                revisions: Revisions::of(world, columns),
                rows,
                words: current,
            }),
        })
    }
}
