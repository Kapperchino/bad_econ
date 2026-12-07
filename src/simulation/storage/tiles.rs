use super::layout::{HIGH_WORD, LOW_WORD};
use super::words::{Ticks, ticks};
use cubecl::prelude::*;
use cubecl::tile::procedural::MemoryValues;
use cubecl::tile::{Dimension, Tile};

#[cube]
pub fn coordinate(first: u32) -> Sequence<u32> {
    let mut coordinates = Sequence::<u32>::new();
    coordinates.push(first);
    coordinates
}

#[cube]
pub fn coordinates(first: u32, second: u32) -> Sequence<u32> {
    let mut coordinates = Sequence::<u32>::new();
    coordinates.push(first);
    coordinates.push(second);
    coordinates
}

#[cube]
pub fn coordinates3(first: u32, second: u32, third: u32) -> Sequence<u32> {
    let mut coordinates = Sequence::<u32>::new();
    coordinates.push(first);
    coordinates.push(second);
    coordinates.push(third);
    coordinates
}

#[cube]
pub fn put(tile: &mut Tile, at: Sequence<u32>, value: u32) {
    let mut view = tile.view_mut::<u32, Const<1>>();
    view.write(at, Vector::<u32, Const<1>>::cast_from(value));
}

#[derive(CubeType, Clone)]
pub struct Row {
    values: MemoryValues,
    #[cube(comptime)]
    word: Dimension,
}

#[cube]
impl Row {
    pub fn of(window: &Tile, #[comptime] word: Dimension) -> Row {
        Row {
            values: window.values(),
            word,
        }
    }

    pub fn number(&self, #[comptime] field: usize) -> u32 {
        self.values
            .read::<u32>(comptime!(vec![self.word]), &coordinate(field as u32))
    }

    pub fn amount(&self, #[comptime] field: usize) -> Ticks {
        ticks(
            self.number(comptime!(field + LOW_WORD)),
            self.number(comptime!(field + HIGH_WORD)),
        )
    }
}

#[derive(CubeType)]
pub struct RowMut {
    window: Tile,
}

#[cube]
impl RowMut {
    pub fn of(window: Tile) -> RowMut {
        RowMut { window }
    }

    pub fn set_number(&mut self, #[comptime] field: usize, value: u32) {
        let mut view = self.window.view_mut::<u32, Const<1>>();
        view.write(
            coordinates(0u32, field as u32),
            Vector::<u32, Const<1>>::cast_from(value),
        );
    }

    pub fn set_amount(&mut self, #[comptime] field: usize, value: Ticks) {
        self.set_number(comptime!(field + LOW_WORD), value.extract(LOW_WORD));
        self.set_number(comptime!(field + HIGH_WORD), value.extract(HIGH_WORD));
    }
}

#[derive(CubeType)]
pub struct CellMut {
    window: Tile,
}

#[cube]
impl CellMut {
    pub fn of(window: Tile) -> CellMut {
        CellMut { window }
    }

    pub fn set(&mut self, value: u32) {
        let mut view = self.window.view_mut::<u32, Const<1>>();
        view.write(coordinate(0u32), Vector::<u32, Const<1>>::cast_from(value));
    }
}

impl<'a> From<&'a mut WordsExpand> for &'a WordsExpand {
    fn from(words: &'a mut WordsExpand) -> Self {
        words
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct TileWindow {
    tile: Tile,
    #[cube(comptime)]
    dimension: Dimension,
}

#[cube]
impl TileWindow {
    fn read(&self, at: u32) -> u32 {
        self.tile
            .values()
            .read::<u32>(comptime!(vec![self.dimension]), &coordinate(at))
    }

    fn write(&mut self, at: u32, value: u32) {
        let mut view = self.tile.view_mut::<u32, Const<1>>();
        view.write(coordinate(at), Vector::<u32, Const<1>>::cast_from(value));
    }
}

#[allow(dead_code, clippy::large_enum_variant)]
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
enum Backing {
    Buffer(Box<[u32]>),
    Tile(TileWindow),
}

#[cube]
impl Backing {
    fn read(&self, at: u32) -> u32 {
        match self {
            Backing::Buffer(buffer) => buffer[at as usize],
            Backing::Tile(window) => window.read(at),
        }
    }

    fn write(&mut self, at: u32, value: u32) {
        match self {
            Backing::Buffer(buffer) => {
                buffer[at as usize] = value;
            }
            Backing::Tile(window) => window.write(at, value),
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Words {
    backing: Backing,
    base: u32,
    len: u32,
}

#[cube]
impl Words {
    pub fn of(tile: &Tile, #[comptime] dimension: Dimension) -> Words {
        Words {
            backing: Backing::new_Tile(TileWindow {
                tile: tile.clone(),
                dimension,
            }),
            base: 0u32,
            len: u32::MAX,
        }
    }

    #[allow(dead_code)]
    fn buffer(buffer: Box<[u32]>) -> Words {
        let len = buffer.len() as u32;
        Words {
            backing: Backing::new_Buffer(buffer),
            base: 0u32,
            len,
        }
    }

    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn window(&self, start: u32) -> Words {
        Words {
            backing: self.backing.clone(),
            base: self.base + start,
            len: self.len - min(self.len, start),
        }
    }

    pub fn rebase(&mut self, start: u32, len: u32) {
        self.base += start;
        self.len = len;
    }

    pub fn get(&self, index: u32) -> u32 {
        let value = self.backing.read(self.base + index);
        select(index < self.len, value, 0u32)
    }

    pub fn wide(&self, index: u32) -> u64 {
        u64::cast_from(self.get(index)) | (u64::cast_from(self.get(index + 1)) << 32)
    }

    pub fn amount(&self, index: u32) -> Ticks {
        ticks(
            self.get(index + LOW_WORD as u32),
            self.get(index + HIGH_WORD as u32),
        )
    }

    pub fn set(&mut self, index: u32, value: u32) {
        if index < self.len {
            self.backing.write(self.base + index, value);
        }
    }

    pub fn set_amount(&mut self, index: u32, value: Ticks) {
        self.set(index + LOW_WORD as u32, value.extract(LOW_WORD));
        self.set(index + HIGH_WORD as u32, value.extract(HIGH_WORD));
    }
}

impl LaunchArg for Words {
    type RuntimeArg = <Box<[u32]> as LaunchArg>::RuntimeArg;
    type CompilationArg = <Box<[u32]> as LaunchArg>::CompilationArg;

    fn register(arg: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg {
        <Box<[u32]> as LaunchArg>::register(arg, launcher)
    }

    fn expand(arg: &Self::CompilationArg, builder: &mut KernelBuilder) -> WordsExpand {
        let buffer = <Box<[u32]> as LaunchArg>::expand(arg, builder);
        Words::__expand_buffer(&builder.scope, buffer)
    }
}

#[cube]
pub trait WordStore: CubeType {
    fn word(&self, index: u32) -> u32;
    fn put(&mut self, index: u32, value: u32);
}

#[cube]
impl WordStore for Words {
    fn word(&self, index: u32) -> u32 {
        self.get(index)
    }

    fn put(&mut self, index: u32, value: u32) {
        self.set(index, value);
    }
}

#[derive(CubeType)]
pub struct LocalWords {
    words: Array<u32>,
}

#[cube]
impl LocalWords {
    pub fn new(#[comptime] length: usize) -> LocalWords {
        LocalWords {
            words: Array::<u32>::new(length),
        }
    }
}

#[cube]
impl WordStore for LocalWords {
    fn word(&self, index: u32) -> u32 {
        self.words[index as usize]
    }

    fn put(&mut self, index: u32, value: u32) {
        self.words[index as usize] = value;
    }
}
