use super::super::{Device, Ticks, Words, zero};
use super::super::{
    staging::Selection,
    views::{SelectedWords, SelectionShape},
};
use anyhow::Result;
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::parallel::{self, ScanHierarchy, ScanMode};
use bad_econ_compute::storage::layout::{TICK_WORDS, encode};
use bad_econ_compute::system::AsBufferArg;
use bad_econ_compute::system::{Members, Tiling};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use bad_econ_economy::shape::LedgerShape;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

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
        selected: &Selection,
        shape: LedgerShape,
        elements: usize,
    ) -> Result<Self> {
        let tiles = elements.div_ceil(WIDTH);
        let written = device.empty(1);
        let packed = device.empty(tiles * RECORD * 2);
        let halves = tiles * 2;
        let flags = device.empty(ScanHierarchy::new(0, halves, device.workgroup(), 1).end);
        let tiling = || Tiling::over(elements, WIDTH as u32);
        let indices = &selected.indices;
        let selection = || GatheredRowsLaunch {
            selected: selected.launch(shape),
            elements: elements as u32,
            halves: halves as u32,
        };
        dispatch(
            device,
            flag_tiles,
            tiling(),
            FlagInputLaunch {
                state: state.buffer_arg(),
                indices: indices.buffer_arg(),
                flags: flags.buffer_arg(),
                selection: selection(),
                scan: ScanMode::new(device),
            },
        );
        parallel::scan(device, &flags, 0, halves);
        dispatch(
            device,
            gather_tiles,
            tiling(),
            GatherInputLaunch {
                state: state.buffer_arg(),
                indices: indices.buffer_arg(),
                flags: flags.buffer_arg(),
                packed: packed.buffer_arg(),
                written: written.buffer_arg(),
                selection: selection(),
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

    pub fn unpack(&self, values: &mut [u64]) {
        for record in self.records.chunks_exact(RECORD) {
            let start = record[0] as usize * WIDTH;
            let len = WIDTH.min(values.len() - start);
            values[start..start + len].copy_from_slice(&record[1..1 + len]);
        }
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
    pub fn apply(
        &self,
        device: &Device,
        state: &CubeTensor,
        selection: &Selection,
        shape: LedgerShape,
    ) {
        if let Some(records) = &self.records {
            dispatch(
                device,
                scatter_tiles,
                Tiling::over(self.tiles * WIDTH, WIDTH as u32),
                ScatterInputLaunch {
                    packed: records.buffer_arg(),
                    state: state.buffer_arg(),
                    indices: selection.indices.buffer_arg(),
                    selection: selection.launch(shape),
                    elements: self.elements as u32,
                    tiles: self.tiles as u32,
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct GatheredRows {
    selected: SelectionShape,
    elements: u32,
    halves: u32,
}

#[cube]
impl GatheredRows {
    fn value(&self, state: &Words, indices: &Words, id: u32) -> Ticks {
        let selected = SelectedWords::new(indices.clone(), self.selected);
        let value = selected.load(&state.clone(), min(id, self.elements - 1));
        select(id < self.elements, value, zero())
    }
}

#[derive(CubeType, CubeLaunch)]
struct FlagInput {
    state: Words,
    indices: Words,
    flags: Words,
    selection: GatheredRows,
    #[cube(comptime)]
    scan: ScanMode,
}

#[system(threads)]
fn flag_tiles(input: Config<FlagInput>, members: Members) {
    let mut input = input.value;
    let state = input.state;
    let indices = input.indices;
    let mut flags = input.flags;

    let tile = members.group;
    let value = input.selection.value(&state, &indices, members.item);
    #[unroll]
    for half in 0..2usize {
        let nonzero = u32::cast_from(value.extract(half) != 0);
        let present = parallel::scan_prefix(nonzero, comptime!(input.scan), &members);
        if members.unit == 0 {
            flags.set(2 * tile + half as u32, u32::cast_from(present.total > 0));
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct GatherInput {
    state: Words,
    indices: Words,
    flags: Words,
    packed: Words,
    written: Words,
    selection: GatheredRows,
}

#[system(threads)]
fn gather_tiles(input: Config<GatherInput>, members: Members) {
    let mut input = input.value;
    let state = input.state;
    let indices = input.indices;
    let flags = input.flags;
    let mut packed = input.packed;
    let mut written = input.written;
    let halves = input.selection.halves;

    let tile = members.group;
    let id = members.item;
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

#[derive(CubeType, CubeLaunch)]
struct ScatterInput {
    packed: Words,
    state: Words,
    indices: Words,
    selection: SelectionShape,
    elements: u32,
    tiles: u32,
}

#[system(threads)]
fn scatter_tiles(input: Config<ScatterInput>, members: Members) {
    let mut input = input.value;
    let packed = input.packed;
    let mut state = input.state;
    let selected = SelectedWords::new(input.indices, input.selection);
    let tick = comptime!(TICK_WORDS as u32);
    let record = members.group;
    let lane = members.unit;
    let offset = record * RECORD as u32;
    let id = packed.get(offset * tick) * WIDTH as u32 + lane;
    let present = record < input.tiles && id < input.elements;
    if present {
        selected.store(&mut state, id, packed.amount((offset + 1 + lane) * tick));
    }
}

#[cfg(test)]
mod tests {
    use super::super::{DeliveryColumns, StagedRows};
    use super::*;
    use bad_econ_compute::storage::layout::decode;
    use bad_econ_domain::{BASE_FIELDS, Good, StateLayout};

    #[test]
    fn sparse_settlement_tiles_preserve_field_boundaries_and_zeroed_rows_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?.metered();
        let stride = 80;
        let fields = 3;
        let shape = LedgerShape {
            stride,
            first_firm: 0,
            ring: 1,
            fields: 400,
            firm_tail: 350,
            final_sales: 360,
        };
        let rows = (1..stride).step_by(2).collect::<Vec<_>>();
        let selection = Selection::new(
            &device,
            &rows.iter().map(|&row| row as u32).collect::<Vec<_>>(),
            &[],
        );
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
        let tiles = GatheredTiles::read(&device, &state, &selection, shape, positions.len())?;
        let mut selected = vec![0; positions.len()];
        tiles.unpack(&mut selected);
        assert_eq!(
            selected,
            positions.iter().map(|&i| expected[i]).collect::<Vec<_>>()
        );
        assert_eq!(device.readbacks.bytes() - before, 4 + 3 * RECORD as u64 * 4);
        selected[33] = 0;
        selected[5] = u64::MAX;
        let changes = tiles.changes(&device, &selected);
        assert_eq!(changes.tiles, 2);
        changes.apply(&device, &state, &selection, shape);
        for (&position, &value) in positions.iter().zip(&selected) {
            expected[position] = value;
        }
        assert_eq!(decode(&device.read(&state)?), expected);
        Ok(())
    }

    #[test]
    fn delivery_columns_are_staged_only_for_delivering_rows_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let ring = 2;
        let columns = StateLayout::ring_end_for(ring);
        let stride = 7;
        let shape = LedgerShape {
            stride,
            first_firm: 0,
            ring,
            fields: columns + 2 * Good::COUNT,
            firm_tail: columns,
            final_sales: columns + Good::COUNT,
        };
        let rows = [1, 2, 5, 6];
        let delivering = [2, 6];
        let mut ledger = (0..(stride * shape.fields) as u64)
            .map(|word| match word % 5 {
                0 => 0,
                _ => word << (word % 40),
            })
            .collect::<Vec<_>>();
        let state = device.tensor(bytemuck::cast_slice(&encode(&ledger)));
        let cells = (0..BASE_FIELDS)
            .flat_map(|field| rows.map(|row| field * stride + row))
            .chain(
                (BASE_FIELDS..columns).flat_map(|field| delivering.map(|row| field * stride + row)),
            )
            .collect::<Vec<_>>();
        let staged = StagedRows::new(&device, shape, &rows, &delivering, "delivery staging")?;
        assert_eq!(staged.elements, cells.len());
        let expected = cells.iter().map(|&cell| ledger[cell]).collect::<Vec<_>>();
        let tiles =
            GatheredTiles::read(&device, &state, &staged.selection, shape, staged.elements)?;
        let deliveries = DeliveryColumns {
            rows: rows.len(),
            delivering: vec![1, 3],
            fields: columns,
        };
        let mut values = vec![0; rows.len() * columns];
        tiles.unpack(&mut values[..staged.elements]);
        assert_eq!(values[..staged.elements], expected);
        assert_eq!(staged.read(&device, &state)?, expected);
        deliveries.spread(&mut values, staged.elements);
        for (column, field) in (BASE_FIELDS..columns).enumerate() {
            assert_eq!(
                values[field * rows.len()..(field + 1) * rows.len()],
                [0, ledger[field * stride + 2], 0, ledger[field * stride + 6]],
                "delivery column {column}"
            );
        }
        values[3] = 77;
        values[(columns - 1) * rows.len() + 3] = 99;
        let values = deliveries.staged(values);
        tiles
            .changes(&device, &values)
            .apply(&device, &state, &staged.selection, shape);
        ledger[6] = 77;
        ledger[(columns - 1) * stride + 6] = 99;
        assert_eq!(decode(&device.read(&state)?), ledger);
        Ok(())
    }
}
