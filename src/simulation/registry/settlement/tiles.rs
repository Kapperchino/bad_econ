use super::super::views::SelectedWords;
use super::super::{Device, Ticks, Words, zero};
use crate::simulation::capabilities::PlaneWidth;
use crate::simulation::parallel::{self, ScanHierarchy, ScanMode};
use crate::simulation::storage::layout::TICK_WORDS;
#[cfg(test)]
use crate::simulation::storage::layout::decode;
use crate::simulation::storage::layout::encode;
use crate::simulation::system::{ITEM, Kernel, Members, Partitioning, System, Tiling, WORD};
use anyhow::Result;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::{Tile, TileTensor};

const WIDTH: usize = 32;
const RECORD: usize = WIDTH + 1;
const GATHER_MIN_ELEMENTS: usize = 131_072;

pub(super) struct GatheredTiles {
    records: Vec<u64>,
    slots: Vec<u32>,
}

impl GatheredTiles {
    pub fn supported(device: &Device, elements: usize) -> bool {
        elements >= GATHER_MIN_ELEMENTS
            && ScanMode::new(device) == ScanMode::Plane
            && device.capabilities.plane_width() == PlaneWidth::Fixed(WIDTH as u32)
    }

    pub fn read(
        device: &Device,
        state: &CubeTensor,
        indices: &CubeTensor,
        stride: usize,
        elements: usize,
    ) -> Result<Self> {
        let tiles = elements.div_ceil(WIDTH);
        let written = device.empty(1);
        let packed = device.empty(tiles * RECORD * 2);
        let halves = tiles * 2;
        let flags = device.empty(ScanHierarchy::new(0, halves, device.workgroup(), 1).end);
        let [state_words, rows, packed_words, flag_words] =
            [state, indices, &packed, &flags].map(|tensor| tensor.meta.num_elements());
        let tiling = || {
            Tiling::over(ITEM, elements, WIDTH as u32).axis(
                WORD,
                state_words.max(rows).max(packed_words).max(flag_words),
            )
        };
        let selection = || GatheredRowsLaunch {
            rows: rows as u32,
            stride: stride as u32,
            elements: elements as u32,
            halves: halves as u32,
        };
        TileFlagging::launch_tiled(device, tiling(), |binder| FlagInputLaunch {
            state: binder.bind(state, &[WORD], &[state_words]),
            indices: binder.bind(indices, &[WORD], &[rows]),
            flags: binder.bind(&flags, &[WORD], &[flag_words]),
            selection: selection(),
            scan: ScanMode::new(device),
        });
        parallel::scan(device, &flags, 0, halves);
        TileGather::launch_tiled(device, tiling(), |binder| GatherInputLaunch {
            state: binder.bind(state, &[WORD], &[state_words]),
            indices: binder.bind(indices, &[WORD], &[rows]),
            flags: binder.bind(&flags, &[WORD], &[flag_words]),
            packed: binder.bind(&packed, &[WORD], &[packed_words]),
            written: binder.bind(&written, &[WORD], &[1]),
            selection: selection(),
        });
        let count = device.read(&written)?[0] as usize;
        let words = device.read_range(&packed, 0, count * RECORD)?;
        let mut records = Vec::new();
        let mut slots = vec![u32::MAX; tiles];
        for plane in words.chunks_exact(RECORD) {
            let tile = plane[0] / 2;
            let shift = (plane[0] % 2) * 32;
            let slot = &mut slots[tile as usize];
            if *slot == u32::MAX {
                *slot = (records.len() / RECORD) as u32;
                records.push(u64::from(tile));
                records.resize(records.len() + WIDTH, 0);
            }
            let start = *slot as usize * RECORD + 1;
            for (value, &word) in records[start..start + WIDTH].iter_mut().zip(&plane[1..]) {
                *value |= u64::from(word) << shift;
            }
        }
        Ok(Self { records, slots })
    }

    pub fn unpack(&self, elements: usize) -> Vec<u64> {
        let mut values = vec![0; elements];
        for record in self.records.chunks_exact(RECORD) {
            let start = record[0] as usize * WIDTH;
            let len = WIDTH.min(elements - start);
            values[start..start + len].copy_from_slice(&record[1..1 + len]);
        }
        values
    }

    pub fn changes(&self, device: &Device, values: &[u64]) -> TileChanges {
        let mut records = Vec::new();
        for (tile, chunk) in values.chunks(WIDTH).enumerate() {
            let before = match self.slots[tile] {
                u32::MAX => &[0; WIDTH][..chunk.len()],
                slot => {
                    let start = slot as usize * RECORD + 1;
                    &self.records[start..start + chunk.len()]
                }
            };
            if chunk != before {
                records.push(tile as u64);
                records.extend_from_slice(chunk);
                records.resize(records.len() + WIDTH - chunk.len(), 0);
            }
        }
        let tiles = records.len() / RECORD;
        TileChanges {
            records: (tiles > 0).then(|| device.tensor(bytemuck::cast_slice(&encode(&records)))),
            tiles,
            elements: values.len(),
        }
    }
}

pub(super) struct TileChanges {
    records: Option<CubeTensor>,
    tiles: usize,
    elements: usize,
}

impl TileChanges {
    pub fn apply(&self, device: &Device, state: &CubeTensor, indices: &CubeTensor, stride: usize) {
        if let Some(records) = &self.records {
            let [packed_words, state_words, rows] =
                [records, state, indices].map(|tensor| tensor.meta.num_elements());
            TileScatter::launch_tiled(
                device,
                Tiling::over(ITEM, self.tiles * WIDTH, WIDTH as u32)
                    .axis(WORD, packed_words.max(state_words).max(rows)),
                |binder| ScatterInputLaunch {
                    packed: binder.bind(records, &[WORD], &[packed_words]),
                    state: binder.bind(state, &[WORD], &[state_words]),
                    indices: binder.bind(indices, &[WORD], &[rows]),
                    rows: rows as u32,
                    stride: stride as u32,
                    elements: self.elements as u32,
                    tiles: self.tiles as u32,
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct GatheredRows {
    rows: u32,
    stride: u32,
    elements: u32,
    halves: u32,
}

#[cube]
impl GatheredRows {
    fn value(&self, state: &Tile, indices: &Tile, id: u32) -> Ticks {
        let selected = SelectedWords::new(Words::of(indices, WORD), self.rows, self.stride);
        let value =
            Words::of(state, WORD).amount(selected.coordinate(id) * comptime!(TICK_WORDS as u32));
        select(id < self.elements, value, zero())
    }
}

#[derive(CubeType, CubeLaunch)]
struct FlagInput {
    state: TileTensor<'static>,
    indices: TileTensor<'static>,
    flags: TileTensor<'static>,
    selection: GatheredRows,
    #[cube(comptime)]
    scan: ScanMode,
}

struct TileFlagging;

#[cube]
impl Kernel for TileFlagging {
    type Input = FlagInput;

    fn execute(mut input: FlagInput, space: &Partitioning) {
        let state = input.state.tile(space);
        let indices = input.indices.tile(space);
        let mut flags = Words::of(&input.flags.tile_mut(space), WORD);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let tile = group.coord(ITEM) as u32;
                let value = input
                    .selection
                    .value(&state, &indices, unit.origin(ITEM) as u32);
                #[unroll]
                for half in 0..2usize {
                    let nonzero = u32::cast_from(value.extract(half) != 0);
                    let present = parallel::scan_prefix(nonzero, comptime!(input.scan), &members);
                    if members.unit == 0 {
                        flags.set(2 * tile + half as u32, u32::cast_from(present.total > 0));
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct GatherInput {
    state: TileTensor<'static>,
    indices: TileTensor<'static>,
    flags: TileTensor<'static>,
    packed: TileTensor<'static>,
    written: TileTensor<'static>,
    selection: GatheredRows,
}

struct TileGather;

#[cube]
impl Kernel for TileGather {
    type Input = GatherInput;

    fn execute(mut input: GatherInput, space: &Partitioning) {
        let state = input.state.tile(space);
        let indices = input.indices.tile(space);
        let flags = Words::of(&input.flags.tile(space), WORD);
        let mut packed = Words::of(&input.packed.tile_mut(space), WORD);
        let mut written = Words::of(&input.written.tile_mut(space), WORD);
        let halves = input.selection.halves;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let tile = group.coord(ITEM) as u32;
                let id = unit.origin(ITEM) as u32;
                if id == 0 {
                    written.set(0, flags.get(halves - 1));
                }
                let value = input.selection.value(&state, &indices, id);
                #[unroll]
                for half in 0..2usize {
                    let index = 2 * tile + half as u32;
                    let inclusive = flags.get(index);
                    let preceding = select(index > 0, flags.get(index - 1), 0u32);
                    let flagged = index < halves && inclusive > preceding;
                    let leading = flagged && members.unit == 0;
                    let offset = (inclusive - 1) * RECORD as u32;
                    if leading {
                        packed.set(offset, index);
                    }
                    if flagged {
                        packed.set(offset + 1 + members.unit, value.extract(half));
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ScatterInput {
    packed: TileTensor<'static>,
    state: TileTensor<'static>,
    indices: TileTensor<'static>,
    rows: u32,
    stride: u32,
    elements: u32,
    tiles: u32,
}

struct TileScatter;

#[cube]
impl Kernel for TileScatter {
    type Input = ScatterInput;

    fn execute(mut input: ScatterInput, space: &Partitioning) {
        let packed = Words::of(&input.packed.tile(space), WORD);
        let mut state = Words::of(&input.state.tile_mut(space), WORD);
        let selected = SelectedWords::new(
            Words::of(&input.indices.tile(space), WORD),
            input.rows,
            input.stride,
        );
        let tick = comptime!(TICK_WORDS as u32);
        for group in space {
            for unit in &group {
                let record = group.coord(ITEM) as u32;
                let lane = unit.coord(ITEM) as u32;
                let offset = record * RECORD as u32;
                let id = packed.get(offset * tick) * WIDTH as u32 + lane;
                let present = record < input.tiles && id < input.elements;
                if present {
                    state.set_amount(
                        selected.coordinate(id) * tick,
                        packed.amount((offset + 1 + lane) * tick),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_settlement_tiles_preserve_field_boundaries_and_zeroed_rows_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(64)?.metered();
        let stride = 80;
        let fields = 3;
        let rows = (1..stride).step_by(2).collect::<Vec<_>>();
        let indices = device.tensor(&rows.iter().map(|&row| row as u32).collect::<Vec<_>>());
        let positions = (0..fields)
            .flat_map(|field| rows.iter().map(move |row| field * stride + row))
            .collect::<Vec<_>>();
        let mut expected = vec![u64::MAX; stride * fields];
        for &position in &positions {
            expected[position] = 0;
        }
        expected[positions[33]] = (1u64 << 40) + 11;
        expected[*positions.last().unwrap()] = 9;
        let state = device.tensor(bytemuck::cast_slice(&encode(&expected)));
        let before = device.readbacks.bytes();
        let tiles = GatheredTiles::read(&device, &state, &indices, stride, positions.len())?;
        let mut selected = tiles.unpack(positions.len());
        assert_eq!(
            selected,
            positions.iter().map(|&i| expected[i]).collect::<Vec<_>>()
        );
        assert_eq!(device.readbacks.bytes() - before, 4 + 3 * RECORD as u64 * 4);
        selected[33] = 0;
        selected[5] = u64::MAX;
        let changes = tiles.changes(&device, &selected);
        assert_eq!(changes.tiles, 2);
        changes.apply(&device, &state, &indices, stride);
        for (&position, &value) in positions.iter().zip(&selected) {
            expected[position] = value;
        }
        assert_eq!(decode(&device.read(&state)?), expected);
        Ok(())
    }
}
