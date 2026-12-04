use super::super::{AsBufferArg, Device, Ticks, zero};
#[cfg(test)]
use crate::simulation::decode;
use crate::simulation::encode;
use crate::simulation::storage::rows::SelectedRows;
use crate::simulation::system::{Kernel, LaunchShape, System};
use anyhow::Result;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const WIDTH: usize = 32;
const RECORD: usize = WIDTH + 1;

pub(super) struct GatheredTiles {
    records: Vec<u64>,
    slots: Vec<u32>,
}

impl GatheredTiles {
    pub fn supported(device: &Device, elements: usize) -> bool {
        elements >= 131_072
            && super::super::super::parallel::ScanMode::new(device)
                == super::super::super::parallel::ScanMode::Plane
            && device.capabilities.fixed_planes(WIDTH as u32)
    }

    pub fn read(
        device: &Device,
        state: &CubeTensor,
        indices: &CubeTensor,
        stride: usize,
        elements: usize,
    ) -> Result<Self> {
        let tiles = elements.div_ceil(WIDTH);
        let written = device.tensor(&[0]);
        let packed = device.empty(tiles * RECORD * 2);
        let dim = CubeDim::new_1d(WIDTH as u32);
        TileGather::launch(
            device,
            LaunchShape::new(
                cubecl::calculate_cube_count_elemwise(&device.client, elements, dim),
                dim,
            ),
            GatherInputLaunch {
                state: state.buffer_arg(),
                indices: indices.buffer_arg(),
                packed: packed.buffer_arg(),
                written: written.buffer_arg(),
                stride: stride as u32,
                elements: elements as u32,
            },
        );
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
            let dim = CubeDim::new_1d(WIDTH as u32);
            TileScatter::launch(
                device,
                LaunchShape::new(
                    cubecl::calculate_cube_count_elemwise(&device.client, self.tiles * WIDTH, dim),
                    dim,
                ),
                ScatterInputLaunch {
                    packed: records.buffer_arg(),
                    state: state.buffer_arg(),
                    indices: indices.buffer_arg(),
                    stride: stride as u32,
                    elements: self.elements as u32,
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct GatherInput {
    state: Box<[Ticks]>,
    indices: Box<[u32]>,
    packed: Box<[u32]>,
    written: Box<[Atomic<u32>]>,
    stride: u32,
    elements: u32,
}

struct TileGather;

#[cube]
impl Kernel for TileGather {
    type Input = GatherInput;

    fn execute(mut input: GatherInput) {
        let id = ABSOLUTE_POS as u32;
        let mut value = zero();
        if id < input.elements {
            value = input.state
                [SelectedRows::new(&input.indices, input.stride).coordinate(id) as usize];
        }
        #[unroll]
        for half in 0..2usize {
            let word = value.extract(half);
            if plane_any(word != 0) {
                let mut slot = 0u32;
                if UNIT_POS == 0 {
                    slot = input.written[0usize].fetch_add(1);
                    input.packed[slot as usize * RECORD] = 2 * CUBE_POS as u32 + half as u32;
                }
                let offset = plane_broadcast(slot, 0u32) as usize * RECORD;
                input.packed[offset + 1 + UNIT_POS as usize] = word;
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ScatterInput {
    packed: Box<[Ticks]>,
    state: Box<[Ticks]>,
    indices: Box<[u32]>,
    stride: u32,
    elements: u32,
}

struct TileScatter;

#[cube]
impl Kernel for TileScatter {
    type Input = ScatterInput;

    fn execute(mut input: ScatterInput) {
        let offset = CUBE_POS * RECORD;
        if offset < input.packed.len() {
            let id = input.packed[offset].extract(0usize) * WIDTH as u32 + UNIT_POS;
            if id < input.elements {
                let coordinate = SelectedRows::new(&input.indices, input.stride).coordinate(id);
                input.state[coordinate as usize] = input.packed[offset + 1 + UNIT_POS as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_settlement_tiles_preserve_field_boundaries_and_zeroed_rows_on_gpu() -> Result<()> {
        let device = crate::simulation::tests::device(64)?.metered();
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
