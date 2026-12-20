use super::TableStore;
use crate::{
    system::{ConfigId, StandIn, StandIns, SystemParam, Unit},
    table::{ColumnId, ColumnMarker, TableLayout},
};
use bad_econ_compute::{
    gpu::snapshot::SNAPSHOT_BLOCK_WORDS,
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, ResourceId, ResourceTouch, Sharing},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{
    any::type_name,
    marker::PhantomData,
    ops::Range,
    sync::{Arc, Mutex, MutexGuard},
};

pub trait Region: 'static {
    const COLUMNS: &'static [ColumnId];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Following {
    Blocks,
    Nothing,
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct FootprintInput {
    blocks: Words,
    base: u32,
    stride: u32,
    #[cube(comptime)]
    layout: TableLayout,
    #[cube(comptime)]
    following: Following,
}

struct Marks {
    blocks: CubeTensor,
    base: usize,
    stride: usize,
    layout: TableLayout,
    region: Range<usize>,
}

#[derive(Clone, Default)]
pub(super) struct Trail {
    marks: Arc<Mutex<Option<Marks>>>,
}

fn region(table: &TableStore, layout: &TableLayout) -> Range<usize> {
    let cells = layout.spans().iter().map(|span| table.cells(span));
    cells
        .reduce(|region, cells| {
            assert!(
                region.end == cells.start,
                "{} does not hold the columns of a footprint side by side",
                table.schema.name
            );
            region.start..cells.end
        })
        .unwrap_or_default()
}

impl Trail {
    fn marks(&self) -> MutexGuard<'_, Option<Marks>> {
        self.marks.lock().expect("footprint marks")
    }

    pub fn lose(&self) {
        *self.marks() = None;
    }

    pub fn follow(&self, table: &TableStore, columns: &[ColumnId], blocks: CubeTensor) {
        let layout = table.layout.retain(|column| columns.contains(&column));
        *self.marks() = Some(Marks {
            blocks,
            base: table.base,
            stride: table.stride,
            region: region(table, &layout),
            layout,
        });
    }

    pub fn region(&self) -> Range<usize> {
        let marks = self.marks();
        marks.as_ref().map_or(0..0, |marks| marks.region.clone())
    }

    pub fn argument<R: Region>(&self, blank: &CubeTensor) -> BoundArgument {
        BoundArgument::new::<FootprintInput>(
            type_name::<R>(),
            match self.marks().as_ref() {
                Some(marks) => FootprintInputLaunch {
                    blocks: marks.blocks.buffer_arg(),
                    base: marks.base as u32,
                    stride: marks.stride as u32,
                    layout: marks.layout.clone(),
                    following: Following::Blocks,
                },
                None => FootprintInputLaunch {
                    blocks: blank.buffer_arg(),
                    base: 0,
                    stride: 0,
                    layout: TableLayout::assumed(),
                    following: Following::Nothing,
                },
            },
        )
    }
}

#[derive(CubeType)]
pub struct Footprint<R: 'static> {
    input: FootprintInput,
    #[cube(comptime)]
    region: PhantomData<R>,
}

#[cube]
impl<R: Region> Footprint<R> {
    #[allow(dead_code)]
    fn over(input: &FootprintInput) -> Footprint<R> {
        Footprint::<R> {
            input: input.clone(),
            region: comptime!(PhantomData),
        }
    }

    pub fn mark<C: ColumnMarker>(&mut self, row: u32, key: u32, holds: bool) {
        if comptime!(self.input.following == Following::Blocks) && holds {
            let span = comptime!(self.input.layout.span(C::ID));
            let first = self.input.base
                + (comptime!(span.start) + key * comptime!(span.words)) * self.input.stride
                + row * comptime!(span.words);
            let last = first + comptime!(span.words) - 1;
            let width = comptime!(SNAPSHOT_BLOCK_WORDS as u32);
            self.input.blocks.set(first / width, 1u32);
            if last / width != first / width {
                self.input.blocks.set(last / width, 1u32);
            }
        }
    }
}

impl<R: Region> SystemParam for Footprint<R> {
    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch {
            id: ResourceId {
                name: type_name::<R>(),
            },
            source: Some(ConfigId::of::<R>()),
            sharing: Sharing::Commute,
            bindings: 1,
            columns: &[],
        }]
    }

    fn stand_ins() -> StandIns {
        StandIns::Known(vec![StandIn::new::<FootprintInput>(
            type_name::<R>(),
            FootprintInputCompilationArg {
                blocks: Words::standing(),
                base: Default::default(),
                stride: Default::default(),
                layout: TableLayout::assumed(),
                following: Following::Nothing,
            },
        )])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let input = unit.arguments.read::<FootprintInput>(type_name::<R>());
        Footprint::<R>::__expand_over(unit.scope, &input)
    }
}
