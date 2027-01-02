use crate::{
    Device,
    storage::tiles::Words,
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct Columns<'a> {
    pub words: &'a CubeTensor,
    pub base: usize,
    pub stride: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnRun {
    pub source: u32,
    pub target: u32,
    pub held: u32,
    pub width: u32,
    pub columns: u32,
}

#[derive(Clone, Copy)]
pub enum Places<'a> {
    Padded { held: usize },
    After(usize),
    From(&'a CubeTensor),
    To(&'a CubeTensor),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Placing {
    Padded,
    After,
    From,
    To,
}

pub struct ColumnCopy<'a> {
    pub source: Columns<'a>,
    pub target: Columns<'a>,
    pub runs: Arc<[ColumnRun]>,
    pub rows: usize,
    pub places: Places<'a>,
}

#[derive(CubeType, CubeLaunch, crate::system::shader::ShaderInput)]
struct ColumnCopyInput {
    source: Words,
    target: Words,
    places: Words,
    source_base: u32,
    source_stride: u32,
    target_base: u32,
    target_stride: u32,
    rows: u32,
    offset: u32,
    #[cube(comptime)]
    runs: Arc<[ColumnRun]>,
    #[cube(comptime)]
    placing: Placing,
}

#[derive(CubeType, Clone, Copy, crate::system::shader::ShaderRecord)]
#[expand(derive(Clone, Copy))]
struct RowPair {
    source: u32,
    target: u32,
    held: bool,
}

#[crate::calculation]
#[shader]
impl ColumnCopyInput {
    fn pair(&self, item: u32) -> RowPair {
        match comptime!(self.placing) {
            Placing::Padded => RowPair {
                source: item,
                target: item,
                held: item < self.offset,
            },
            Placing::After => RowPair {
                source: item,
                target: self.offset + item,
                held: true,
            },
            Placing::From => RowPair {
                source: self.places.get(item),
                target: item,
                held: true,
            },
            Placing::To => RowPair {
                source: item,
                target: self.places.get(item),
                held: true,
            },
        }
    }

    fn copy(&mut self, row: RowPair, #[comptime] run: ColumnRun) {
        let width = comptime!(run.width);
        let held = comptime!(run.held);
        for column in 0..comptime!(run.columns) {
            let from = self.source_base
                + (comptime!(run.source) + column * held) * self.source_stride
                + row.source * held;
            let to = self.target_base
                + (comptime!(run.target) + column * width) * self.target_stride
                + row.target * width;
            #[unroll]
            for word in 0..held {
                let mut value = 0u32;
                if row.held {
                    value = self.source.get(from + word);
                }
                self.target.set(to + word, value);
            }
            #[unroll]
            for word in held..width {
                self.target.set(to + word, 0u32);
            }
        }
    }
}

#[system(threads)]
#[shader]
fn copy_columns(input: Config<ColumnCopyInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.rows {
        let row = input.pair(members.item);
        #[unroll]
        for at in 0..comptime!(input.runs.len()) {
            input.copy(row, comptime!(input.runs[at]));
        }
    }
}

impl ColumnCopy<'_> {
    pub fn run(self, device: &Device) {
        let unplaced = || device.blank();
        let (placing, offset, places) = match self.places {
            Places::Padded { held } => (Placing::Padded, held, unplaced()),
            Places::After(first) => (Placing::After, first, unplaced()),
            Places::From(rows) => (Placing::From, 0, rows.clone()),
            Places::To(rows) => (Placing::To, 0, rows.clone()),
        };
        dispatch(
            device,
            copy_columns,
            Tiling::items(self.rows),
            ColumnCopyInputLaunch {
                source: self.source.words.buffer_arg(),
                target: self.target.words.buffer_arg(),
                places: places.buffer_arg(),
                source_base: self.source.base as u32,
                source_stride: self.source.stride as u32,
                target_base: self.target.base as u32,
                target_stride: self.target.stride as u32,
                rows: self.rows as u32,
                offset: offset as u32,
                runs: self.runs,
                placing,
            },
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WordPatch {
    pub at: u32,
    pub value: u32,
}

#[derive(CubeType, CubeLaunch)]
struct PatchInput {
    patches: Words,
    target: Words,
    count: u32,
}

#[system(threads)]
fn write_patches(input: Config<PatchInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.count {
        let patch = 2 * members.item;
        input
            .target
            .set(input.patches.get(patch), input.patches.get(patch + 1));
    }
}

pub fn patch_words(device: &Device, target: &CubeTensor, patches: &[WordPatch]) {
    match patches {
        [] => {}
        _ => dispatch(
            device,
            write_patches,
            Tiling::items(patches.len()),
            PatchInputLaunch {
                patches: device.record_tensor(patches).buffer_arg(),
                target: target.buffer_arg(),
                count: patches.len() as u32,
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    const RUNS: [ColumnRun; 3] = [
        ColumnRun {
            source: 0,
            target: 1,
            held: 1,
            width: 1,
            columns: 2,
        },
        ColumnRun {
            source: 3,
            target: 3,
            held: 2,
            width: 2,
            columns: 3,
        },
        ColumnRun {
            source: 9,
            target: 9,
            held: 1,
            width: 2,
            columns: 2,
        },
    ];
    const SOURCE_WORDS: usize = 11;
    const TARGET_WORDS: usize = 14;

    #[derive(Clone, Copy)]
    struct Shape {
        base: usize,
        stride: usize,
    }

    struct Moved {
        read: Option<usize>,
        written: usize,
    }

    fn cells(source: Shape, target: Shape, [from, to]: [usize; 2]) -> Vec<Moved> {
        RUNS.iter()
            .flat_map(|run| {
                let [held, width] = [run.held, run.width].map(|words| words as usize);
                (0..run.columns as usize * width).map(move |word| {
                    let [column, word] = [word / width, word % width];
                    let place = |shape: Shape, start: u32, width: usize, row: usize| {
                        shape.base
                            + (start as usize + column * width) * shape.stride
                            + row * width
                            + word
                    };
                    Moved {
                        read: (word < held).then(|| place(source, run.source, held, from)),
                        written: place(target, run.target, width, to),
                    }
                })
            })
            .collect()
    }

    #[test]
    fn columns_move_between_strides_and_places_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        let source = Shape {
            base: 5,
            stride: 100,
        };
        let target = Shape {
            base: 3,
            stride: 140,
        };
        let held = (0..source.base + SOURCE_WORDS * source.stride)
            .map(|word| word as u32 * 7 + 1)
            .collect::<Vec<_>>();
        let opening = vec![u32::MAX; target.base + TARGET_WORDS * target.stride];
        let places = (0..33).map(|row| row * 37 % 100).collect::<Vec<u32>>();
        let listed = device.tensor(&places);
        let cases = [
            (Places::Padded { held: 90 }, 140),
            (Places::After(60), 70),
            (Places::From(&listed), places.len()),
            (Places::To(&listed), places.len()),
        ];
        cases.into_iter().try_for_each(|(placing, rows)| {
            let from = device.tensor(&held);
            let to = device.tensor(&opening);
            ColumnCopy {
                source: Columns {
                    words: &from,
                    base: source.base,
                    stride: source.stride,
                },
                target: Columns {
                    words: &to,
                    base: target.base,
                    stride: target.stride,
                },
                runs: RUNS.into(),
                rows,
                places: placing,
            }
            .run(&device);
            let expected = (0..rows).fold(opening.clone(), |mut expected, row| {
                let pair = match placing {
                    Places::Padded { .. } => [row, row],
                    Places::After(first) => [row, first + row],
                    Places::From(_) => [places[row] as usize, row],
                    Places::To(_) => [row, places[row] as usize],
                };
                let padded = matches!(placing, Places::Padded { held } if row >= held);
                cells(source, target, pair).into_iter().for_each(|moved| {
                    expected[moved.written] = match (padded, moved.read) {
                        (false, Some(read)) => held[read],
                        _ => 0,
                    };
                });
                expected
            });
            assert_eq!(device.read(&to)?, expected);
            Ok(())
        })
    }

    #[test]
    fn patches_write_only_their_own_words_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        let target = device.tensor(&[9; 300]);
        let patches = (0..100)
            .map(|at| WordPatch {
                at: at * 37 % 300,
                value: at,
            })
            .collect::<Vec<_>>();
        patch_words(&device, &target, &[]);
        patch_words(&device, &target, &patches);
        let mut expected = vec![9; 300];
        patches
            .iter()
            .for_each(|patch| expected[patch.at as usize] = patch.value);
        assert_eq!(device.read(&target)?, expected);
        Ok(())
    }

    #[test]
    fn rows_that_a_copy_does_not_hold_are_never_read_on_gpu() -> Result<()> {
        const ROWS: usize = 256;
        const COLUMNS: usize = 17;
        let device = crate::testing::device(64)?;
        let run = |place, width, columns| ColumnRun {
            source: place,
            target: place,
            held: width,
            width,
            columns,
        };
        let source = device.tensor(&[5, 6, 7]);
        let target = device.tensor(&[u32::MAX; COLUMNS * ROWS]);
        ColumnCopy {
            source: Columns {
                words: &source,
                base: 0,
                stride: 100_000_000,
            },
            target: Columns {
                words: &target,
                base: 0,
                stride: ROWS,
            },
            runs: Arc::new([run(0, 1, 4), run(4, 2, 5), run(14, 1, 3)]),
            rows: ROWS,
            places: Places::Padded { held: 0 },
        }
        .run(&device);
        assert_eq!(device.read(&target)?, [0; COLUMNS * ROWS]);
        assert_eq!(device.read(&source)?, [5, 6, 7]);
        Ok(())
    }
}
