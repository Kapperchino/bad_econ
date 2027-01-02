use super::{Builder, FrameContents, ShaderInput, Shaders, Tiling};
use crate::{Device, storage::tiles::Words};
use bad_econ_shader::{
    BinaryOperator::{Add, Less},
    Buffer, Local, Parameter,
};
use cubecl::prelude::BufferArg;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug)]
pub struct RowShader {
    pub name: &'static str,
    pub columns: &'static [&'static str],
    pub writes: &'static [&'static str],
    pub build: fn(&Builder, &BTreeMap<&'static str, Local>),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Fields {
    words: Buffer,
    rows: Parameter,
    starts: BTreeMap<&'static str, Parameter>,
}

pub struct RowProgram {
    rules: Vec<RowShader>,
    columns: BTreeSet<&'static str>,
    writes: BTreeSet<&'static str>,
    shaders: Shaders<Fields>,
}

impl RowProgram {
    pub fn new(rules: Vec<RowShader>) -> Self {
        let columns = rules
            .iter()
            .flat_map(|rule| rule.columns.iter().copied())
            .collect();
        let writes = rules
            .iter()
            .flat_map(|rule| rule.writes.iter().copied())
            .collect();
        Self {
            rules,
            columns,
            writes,
            shaders: Shaders::new(),
        }
    }

    fn build(&self, code: &Builder, fields: Fields) {
        let row = code.members().item;
        code.branch(
            code.binary(Less, row, fields.rows),
            || {
                let addresses = fields
                    .starts
                    .iter()
                    .map(|(&name, &start)| (name, code.binary(Add, start, row)))
                    .collect::<BTreeMap<_, _>>();
                let values = addresses
                    .iter()
                    .map(|(&name, &at)| (name, code.flow().word(fields.words.get(code, at))))
                    .collect();
                for rule in &self.rules {
                    (rule.build)(code, &values);
                }
                for name in &self.writes {
                    fields
                        .words
                        .set(code, addresses[name], values[name].load(code));
                }
            },
            || {},
        );
    }

    pub fn launch(
        &self,
        device: &Device,
        tiling: &Tiling,
        mut buffer: BufferArg,
        rows: usize,
        start: impl Fn(&'static str) -> Option<u32>,
        label: impl FnOnce() -> String,
    ) -> Option<()> {
        let target = tiling.shader_target(device)?;
        let entry = self.rules.first()?.name;
        let mut frame = FrameContents::default();
        let words = Words::bind(&mut buffer, &mut frame)?;
        let rows = u32::bind(&mut u32::try_from(rows).ok()?, &mut frame)?;
        let starts = self
            .columns
            .iter()
            .map(|&name| Some((name, u32::bind(&mut start(name)?, &mut frame)?)))
            .collect::<Option<_>>()?;
        let fields = Fields {
            words,
            rows,
            starts,
        };
        let shader = self
            .shaders
            .prepare(entry, target, frame, fields, |code, input| {
                self.build(code, input.value)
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
