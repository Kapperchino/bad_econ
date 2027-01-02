use super::{FrameContents, ShaderInput, Shaders, Tiling};
use crate::{Device, storage::tiles::Words};
use bad_econ_compute::kernel::prelude::BufferArg;
use bad_econ_ir::row::{Cell, Kind, Program};
use bad_econ_shader::{Related, RowBindings};

pub struct RowProgram {
    program: Program,
    shaders: Shaders<RowBindings>,
}

pub struct RelatedTable {
    pub buffer: BufferArg,
    pub rows: usize,
}

pub struct RowTable {
    pub related: Option<RelatedTable>,
    pub buffer: BufferArg,
    pub rows: usize,
    pub stride: usize,
    pub keys: u32,
}

impl RowProgram {
    pub fn new(program: Program) -> Self {
        Self {
            program,
            shaders: Shaders::new(),
        }
    }

    pub fn launch(
        &self,
        device: &Device,
        tiling: &Tiling,
        mut table: RowTable,
        start: impl Fn(Cell, Kind) -> Option<u32>,
        label: impl FnOnce() -> String,
    ) -> Option<()> {
        let target = tiling.shader_target(device)?;
        let mut frame = FrameContents::default();
        let words = Words::bind(&mut table.buffer, &mut frame)?;
        let rows = u32::bind(&mut u32::try_from(table.rows).ok()?, &mut frame)?;
        let stride = u32::bind(&mut u32::try_from(table.stride).ok()?, &mut frame)?;
        let starts = self
            .program
            .columns
            .iter()
            .map(|(&cell, &kind)| Some((cell, u32::bind(&mut start(cell, kind)?, &mut frame)?)))
            .collect::<Option<_>>()?;
        let related = match table.related {
            Some(mut source) => Some(Related {
                words: Words::bind(&mut source.buffer, &mut frame)?,
                rows: u32::bind(&mut u32::try_from(source.rows).ok()?, &mut frame)?,
            }),
            None => None,
        };
        let bindings = RowBindings {
            words,
            rows,
            stride,
            starts,
            keys: table.keys,
            related,
        };
        let shader =
            self.shaders
                .prepare(self.program.name, target, frame, bindings, |code, input| {
                    input.value.build(code, &self.program)
                })?;
        shader.launch(device, tiling, label);
        Some(())
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn compiled(&self) -> bool {
        self.shaders
            .cache
            .values()
            .iter()
            .any(|kernel| kernel.is_some())
    }
}
