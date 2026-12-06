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

#[allow(dead_code)]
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

    pub fn buffer(buffer: &Box<[u32]>) -> Words {
        Words {
            backing: Backing::new_Buffer(buffer.clone()),
            base: 0u32,
            len: buffer.len() as u32,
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

    pub fn set_wide(&mut self, index: u32, value: u64) {
        self.set(index, u32::cast_from(value));
        self.set(index + 1, u32::cast_from(value >> 32));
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

pub trait SharedWords {
    fn store_word(&self, index: usize, value: u32);
}

impl SharedWords for [u32] {
    fn store_word(&self, _index: usize, _value: u32) {
        cubecl::unexpanded!()
    }
}

pub trait SharedWordsExpand {
    fn __expand_store_word_method(
        &self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: NativeExpand<u32>,
    );
}

impl SharedWordsExpand for SliceExpand<u32> {
    fn __expand_store_word_method(
        &self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: NativeExpand<u32>,
    ) {
        let mut target = self.__expand_index_owned_method(scope, index);
        __expand_assign(scope, &mut target, value);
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

#[cfg(test)]
mod access_benchmark {
    use super::*;
    use crate::simulation::{
        Device,
        system::{AsBufferArg, ITEMS, Kernel, Members, System, Tiling, WORD},
    };
    use anyhow::Result;
    use cubecl::tile::{Partitioning, TileTensor};
    use std::time::Instant;

    const ITEMS_LAUNCHED: usize = 1 << 18;
    const TABLE_WORDS: usize = 1 << 20;
    const ROUNDS: u32 = 256;
    const REPEATS: usize = 20;

    #[derive(CubeType, CubeLaunch)]
    struct TiledTables {
        a: TileTensor<'static>,
        b: TileTensor<'static>,
        c: TileTensor<'static>,
        d: TileTensor<'static>,
        e: TileTensor<'static>,
        f: TileTensor<'static>,
        g: TileTensor<'static>,
        h: TileTensor<'static>,
        out: Box<[u32]>,
    }

    #[derive(CubeType, CubeLaunch)]
    struct RawTables {
        a: Box<[u32]>,
        b: Box<[u32]>,
        c: Box<[u32]>,
        d: Box<[u32]>,
        e: Box<[u32]>,
        f: Box<[u32]>,
        g: Box<[u32]>,
        h: Box<[u32]>,
        out: Box<[u32]>,
    }

    #[derive(CubeType, Clone)]
    struct LineWords {
        lines: Box<[Vector<u32, Const<1>>]>,
    }

    #[cube]
    impl LineWords {
        fn of(tensor: &TileTensor<'static>) -> LineWords {
            let lines = tensor.lines::<u32, Const<1>>();
            LineWords {
                lines: unsafe { lines.as_slice().slice(0, lines.len()).as_boxed_unchecked() },
            }
        }

        fn get(&self, index: u32) -> u32 {
            u32::cast_from(self.lines[index as usize])
        }
    }

    #[derive(CubeType, Clone)]
    struct ViewWords {
        tile: Tile,
    }

    #[cube]
    impl ViewWords {
        fn get(&self, index: u32) -> u32 {
            u32::cast_from(self.tile.view::<u32, Const<1>>().read(coordinate(index)))
        }
    }

    struct ValuesChase;
    struct LinesChase;
    struct ViewChase;
    struct RawChase;

    #[cube]
    impl Kernel for ValuesChase {
        type Input = RawTables;

        fn execute(input: RawTables, space: &Partitioning) {
            let a = Words::buffer(&input.a);
            let b = Words::buffer(&input.b);
            let c = Words::buffer(&input.c);
            let d = Words::buffer(&input.d);
            let e = Words::buffer(&input.e);
            let f = Words::buffer(&input.f);
            let g = Words::buffer(&input.g);
            let h = Words::buffer(&input.h);
            let mut out = Words::buffer(&input.out);
            for group in space {
                for unit in &group {
                    let item = Members::of(space, &unit).item;
                    let mut index = item;
                    for _ in 0..ROUNDS {
                        index = a.get(index);
                        index = b.get(index);
                        index = c.get(index);
                        index = d.get(index);
                        index = e.get(index);
                        index = f.get(index);
                        index = g.get(index);
                        index = h.get(index);
                    }
                    out.set(item, index);
                }
            }
        }
    }

    #[cube]
    impl Kernel for LinesChase {
        type Input = TiledTables;

        fn execute(input: TiledTables, space: &Partitioning) {
            let a = LineWords::of(&input.a);
            let b = LineWords::of(&input.b);
            let c = LineWords::of(&input.c);
            let d = LineWords::of(&input.d);
            let e = LineWords::of(&input.e);
            let f = LineWords::of(&input.f);
            let g = LineWords::of(&input.g);
            let h = LineWords::of(&input.h);
            let mut out = Words::buffer(&input.out);
            for group in space {
                for unit in &group {
                    let item = Members::of(space, &unit).item;
                    let mut index = item;
                    for _ in 0..ROUNDS {
                        index = a.get(index);
                        index = b.get(index);
                        index = c.get(index);
                        index = d.get(index);
                        index = e.get(index);
                        index = f.get(index);
                        index = g.get(index);
                        index = h.get(index);
                    }
                    out.set(item, index);
                }
            }
        }
    }

    #[cube]
    impl Kernel for ViewChase {
        type Input = TiledTables;

        fn execute(input: TiledTables, space: &Partitioning) {
            let a = ViewWords {
                tile: input.a.tile(space),
            };
            let b = ViewWords {
                tile: input.b.tile(space),
            };
            let c = ViewWords {
                tile: input.c.tile(space),
            };
            let d = ViewWords {
                tile: input.d.tile(space),
            };
            let e = ViewWords {
                tile: input.e.tile(space),
            };
            let f = ViewWords {
                tile: input.f.tile(space),
            };
            let g = ViewWords {
                tile: input.g.tile(space),
            };
            let h = ViewWords {
                tile: input.h.tile(space),
            };
            let mut out = Words::buffer(&input.out);
            for group in space {
                for unit in &group {
                    let item = Members::of(space, &unit).item;
                    let mut index = item;
                    for _ in 0..ROUNDS {
                        index = a.get(index);
                        index = b.get(index);
                        index = c.get(index);
                        index = d.get(index);
                        index = e.get(index);
                        index = f.get(index);
                        index = g.get(index);
                        index = h.get(index);
                    }
                    out.set(item, index);
                }
            }
        }
    }

    #[cube]
    impl Kernel for RawChase {
        type Input = RawTables;

        fn execute(mut input: RawTables, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let item = Members::of(space, &unit).item;
                    let mut index = item;
                    for _ in 0..ROUNDS {
                        index = input.a[index as usize];
                        index = input.b[index as usize];
                        index = input.c[index as usize];
                        index = input.d[index as usize];
                        index = input.e[index as usize];
                        index = input.f[index as usize];
                        index = input.g[index as usize];
                        index = input.h[index as usize];
                    }
                    input.out[item as usize] = index;
                }
            }
        }
    }

    enum Pattern {
        Sequential,
        Shuffled,
    }

    impl Pattern {
        fn table(&self, seed: u64) -> Vec<u32> {
            match self {
                Pattern::Sequential => (0..TABLE_WORDS as u32)
                    .map(|word| (word + 1) % TABLE_WORDS as u32)
                    .collect(),
                Pattern::Shuffled => {
                    let mut state = seed | 1;
                    let mut order = (0..TABLE_WORDS as u32).collect::<Vec<_>>();
                    (1..TABLE_WORDS).rev().for_each(|slot| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        order.swap(slot, (state % (slot as u64 + 1)) as usize);
                    });
                    order
                }
            }
        }
    }

    fn timed(device: &Device, launch: impl Fn()) -> Result<f64> {
        launch();
        device.sync()?;
        let started = Instant::now();
        (0..REPEATS).for_each(|_| launch());
        device.sync()?;
        Ok(started.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64)
    }

    #[test]
    #[ignore = "release benchmark of tile operand access"]
    fn benchmark_tile_operand_access_on_gpu() -> Result<()> {
        let device = crate::simulation::tests::device(64)?;
        [Pattern::Sequential, Pattern::Shuffled]
            .into_iter()
            .enumerate()
            .try_for_each(|(index, pattern)| -> Result<()> {
                let tables = (0..8u64)
                    .map(|seed| device.tensor(&pattern.table(seed * 7919 + 17)))
                    .collect::<Vec<_>>();
                let outputs = [
                    device.empty(ITEMS_LAUNCHED),
                    device.empty(ITEMS_LAUNCHED),
                    device.empty(ITEMS_LAUNCHED),
                    device.empty(ITEMS_LAUNCHED),
                ];
                let tiling = || Tiling::whole(ITEMS, ITEMS_LAUNCHED, 64).axis(WORD, 1);
                let values = timed(&device, || {
                    ValuesChase::launch_tiled(&device, tiling(), |_| RawTablesLaunch {
                        a: tables[0].buffer_arg(),
                        b: tables[1].buffer_arg(),
                        c: tables[2].buffer_arg(),
                        d: tables[3].buffer_arg(),
                        e: tables[4].buffer_arg(),
                        f: tables[5].buffer_arg(),
                        g: tables[6].buffer_arg(),
                        h: tables[7].buffer_arg(),
                        out: outputs[0].buffer_arg(),
                    })
                })?;
                let view = timed(&device, || {
                    ViewChase::launch_tiled(&device, tiling(), |binder| TiledTablesLaunch {
                        a: binder.bind(&tables[0], &[WORD], &[TABLE_WORDS]),
                        b: binder.bind(&tables[1], &[WORD], &[TABLE_WORDS]),
                        c: binder.bind(&tables[2], &[WORD], &[TABLE_WORDS]),
                        d: binder.bind(&tables[3], &[WORD], &[TABLE_WORDS]),
                        e: binder.bind(&tables[4], &[WORD], &[TABLE_WORDS]),
                        f: binder.bind(&tables[5], &[WORD], &[TABLE_WORDS]),
                        g: binder.bind(&tables[6], &[WORD], &[TABLE_WORDS]),
                        h: binder.bind(&tables[7], &[WORD], &[TABLE_WORDS]),
                        out: outputs[1].buffer_arg(),
                    })
                })?;
                let lines = timed(&device, || {
                    LinesChase::launch_tiled(&device, tiling(), |binder| TiledTablesLaunch {
                        a: binder.bind(&tables[0], &[WORD], &[TABLE_WORDS]),
                        b: binder.bind(&tables[1], &[WORD], &[TABLE_WORDS]),
                        c: binder.bind(&tables[2], &[WORD], &[TABLE_WORDS]),
                        d: binder.bind(&tables[3], &[WORD], &[TABLE_WORDS]),
                        e: binder.bind(&tables[4], &[WORD], &[TABLE_WORDS]),
                        f: binder.bind(&tables[5], &[WORD], &[TABLE_WORDS]),
                        g: binder.bind(&tables[6], &[WORD], &[TABLE_WORDS]),
                        h: binder.bind(&tables[7], &[WORD], &[TABLE_WORDS]),
                        out: outputs[3].buffer_arg(),
                    })
                })?;
                let raw = timed(&device, || {
                    RawChase::launch_tiled(&device, tiling(), |_| RawTablesLaunch {
                        a: tables[0].buffer_arg(),
                        b: tables[1].buffer_arg(),
                        c: tables[2].buffer_arg(),
                        d: tables[3].buffer_arg(),
                        e: tables[4].buffer_arg(),
                        f: tables[5].buffer_arg(),
                        g: tables[6].buffer_arg(),
                        h: tables[7].buffer_arg(),
                        out: outputs[2].buffer_arg(),
                    })
                })?;
                let results = outputs
                    .iter()
                    .map(|output| device.read(output))
                    .collect::<Result<Vec<_>>>()?;
                assert_eq!(results[0], results[2]);
                assert_eq!(results[1], results[2]);
                assert_eq!(results[3], results[2]);
                eprintln!(
                    "ACCESS pattern={index} values={values:.3}ms view={view:.3}ms lines={lines:.3}ms raw={raw:.3}ms"
                );
                Ok(())
            })
    }
}
