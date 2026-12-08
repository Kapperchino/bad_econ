use super::views::SelectedWords;
use super::*;
use bad_econ_compute::capabilities::Backend;
use bad_econ_compute::gpu::device::WordRange;
use bad_econ_compute::system::{ITEM, Kernel, Members, Partitioning, WORD};
use bad_econ_compute::{
    parallel,
    storage::{
        layout::{TICK_WORDS, decode},
        rows::word_layout,
        tiles::CellMut,
    },
};
use cubecl::tile::{Tile, TileTensor};

#[derive(Default)]
pub(super) struct LivingRows {
    words: Vec<u32>,
}

impl LivingRows {
    pub(super) fn read(
        device: &Device,
        state: &CubeTensor,
        fields: usize,
        actors: usize,
    ) -> Result<Self> {
        let stride = state.meta.num_elements() / (fields * TICK_WORDS);
        let words = actors.div_ceil(u32::BITS as usize);
        let packed = device.empty(words);
        let state_words = state.meta.num_elements();
        LivingRowPacking::launch_tiled(
            device,
            Tiling::over(ITEM, words, device.workgroup()).axis(WORD, state_words),
            |binder| LivingRowsInputLaunch {
                state: binder.bind(state, &[WORD], &[state_words]),
                packed: binder.bind(&packed, &[ITEM], &[words]),
                offset: (Field::LivingMembers as usize * stride) as u32,
                actors: actors as u32,
                words: words as u32,
            },
        );
        Ok(Self {
            words: device.read(&packed)?,
        })
    }

    pub(super) fn contains(&self, row: usize) -> bool {
        self.words[row / u32::BITS as usize] & (1 << (row % u32::BITS as usize)) != 0
    }
}

#[derive(CubeType, CubeLaunch)]
struct LivingRowsInput {
    state: TileTensor<'static>,
    packed: TileTensor<'static>,
    offset: u32,
    actors: u32,
    words: u32,
}

struct LivingRowPacking;

#[cube]
impl Kernel for LivingRowPacking {
    type Input = LivingRowsInput;

    fn execute(mut input: LivingRowsInput, space: &Partitioning) {
        let state = Words::of(&input.state.tile(space), WORD);
        let packed = input.packed.tile_mut(space);
        for group in space {
            for unit in &group {
                let word = unit.origin(ITEM) as u32;
                if word < input.words {
                    let first = word * comptime!(u32::BITS);
                    let start = input.offset + first;
                    let mut mask = 0u32;
                    for bit in 0..min(input.actors - first, comptime!(u32::BITS)) {
                        let living = state.amount((start + bit) * comptime!(TICK_WORDS as u32));
                        mask |= u32::cast_from(!equal(living, zero())) << bit;
                    }
                    CellMut::of(packed.at(&unit)).set(mask);
                }
            }
        }
    }
}

pub(super) enum Staging {
    Entry,
    Settlement { fields: usize },
}

pub(super) struct StagedRows {
    pub(super) indices: CubeTensor,
    pub(super) stride: usize,
    pub(super) elements: usize,
}

const STAGED_ELEMENT_BYTES: u64 = 16;
const PACKED_MIN_ELEMENTS: usize = 16_384;
const PACKED_MAX_ELEMENTS: usize = 4_194_304;

impl StagedRows {
    pub(super) fn new(
        device: &Device,
        state: &CubeTensor,
        source_fields: usize,
        selected: &[usize],
        staging: Staging,
    ) -> Result<Self> {
        let fields = match staging {
            Staging::Entry => bad_econ_domain::BASE_FIELDS,
            Staging::Settlement { fields } => fields,
        };
        let elements = selected.len() * fields;
        device.admit(
            match staging {
                Staging::Entry => "entry staging",
                Staging::Settlement { .. } => "settlement staging",
            },
            elements as u64 * STAGED_ELEMENT_BYTES,
        )?;
        Ok(Self {
            indices: device.tensor(
                &selected
                    .iter()
                    .map(|&actor| actor as u32)
                    .collect::<Vec<_>>(),
            ),
            stride: state.meta.num_elements() / (source_fields * TICK_WORDS),
            elements,
        })
    }

    pub(super) fn read_entry(&self, device: &Device, state: &CubeTensor) -> Result<Vec<u64>> {
        match (device.capabilities.backend, self.elements) {
            (Backend::Metal, PACKED_MIN_ELEMENTS..=PACKED_MAX_ELEMENTS) => {
                self.read_packed(device, state)
            }
            _ => self.read(device, state),
        }
    }

    fn read_packed(&self, device: &Device, state: &CubeTensor) -> Result<Vec<u64>> {
        let pairs = self.elements.div_ceil(2);
        let wide_capacity = self.elements.div_ceil(32);
        let packed = device.empty(pairs + wide_capacity * WideEntry::WORDS);
        let written = device.empty(1);
        device.clear(&packed);
        let blocks = pairs.div_ceil(device.workgroup() as usize);
        let slots =
            device.empty(parallel::ScanHierarchy::new(pairs, blocks, device.workgroup(), 1).end);
        let state_words = state.meta.num_elements();
        let rows = self.indices.meta.num_elements();
        let packed_words = packed.meta.num_elements();
        let slot_words = slots.meta.num_elements();
        let tiling = || {
            Tiling::over(ITEM, pairs, device.workgroup()).axis(
                WORD,
                state_words.max(rows).max(packed_words).max(slot_words),
            )
        };
        let pair_rows = || EntryPairRowsLaunch {
            rows: rows as u32,
            stride: self.stride as u32,
            elements: self.elements as u32,
            pairs: pairs as u32,
        };
        EntryPairCounting::launch_tiled(device, tiling(), |binder| EntryPairCountInputLaunch {
            state: binder.bind(state, &[WORD], &[state_words]),
            indices: binder.bind(&self.indices, &[WORD], &[rows]),
            slots: binder.bind(&slots, &[WORD], &[slot_words]),
            pairs: pair_rows(),
            scan: parallel::ScanMode::new(device),
        });
        parallel::scan(device, &slots, pairs, blocks);
        EntryPairGather::launch_tiled(device, tiling(), |binder| EntryPairInputLaunch {
            state: binder.bind(state, &[WORD], &[state_words]),
            indices: binder.bind(&self.indices, &[WORD], &[rows]),
            slots: binder.bind(&slots, &[WORD], &[slot_words]),
            packed: binder.bind(&packed, &[WORD], &[packed_words]),
            written: binder.bind(&written, &[WORD], &[1]),
            pairs: pair_rows(),
        });
        let [count, words] = device.read_ranges([
            WordRange::prefix(&written, 1),
            WordRange::prefix(&packed, packed.meta.num_elements()),
        ])?;
        match count[0] as usize {
            count if count <= wide_capacity => {
                let mut values = words[..pairs]
                    .iter()
                    .flat_map(|&word| [u64::from(word & 0xffff), u64::from(word >> 16)])
                    .take(self.elements)
                    .collect::<Vec<_>>();
                bytemuck::cast_slice::<u32, WideEntry>(
                    &words[pairs..pairs + count * WideEntry::WORDS],
                )
                .iter()
                .for_each(|entry| {
                    values[entry.id as usize] = u64::from(entry.low) | (u64::from(entry.high) << 32)
                });
                Ok(values)
            }
            _ => self.read(device, state),
        }
    }

    pub(super) fn read(&self, device: &Device, state: &CubeTensor) -> Result<Vec<u64>> {
        let values = device.empty(self.elements * TICK_WORDS);
        transfer(
            device,
            state,
            &values,
            &self.indices,
            self.stride,
            Transfer::Gather,
        );
        Ok(decode(&device.read(&values)?))
    }
}

#[derive(CubeType, CubeLaunch)]
struct EntryPairRows {
    rows: u32,
    stride: u32,
    elements: u32,
    pairs: u32,
}

#[derive(CubeType, Clone, Copy)]
struct EntryPart {
    low: u32,
    high: u32,
    wide: bool,
}

#[cube]
impl EntryPairRows {
    fn part(&self, state: &Words, selected: &SelectedWords, id: u32) -> EntryPart {
        let present = id < self.elements;
        let value = state.amount(selected.coordinate(id) * comptime!(TICK_WORDS as u32));
        let low = select(present, value.extract(0usize), 0u32);
        let high = select(present, value.extract(1usize), 0u32);
        EntryPart {
            low,
            high,
            wide: low > 0xffff || high != 0,
        }
    }

    fn selected(&self, indices: &Tile) -> SelectedWords {
        SelectedWords::new(Words::of(indices, WORD), self.rows, self.stride)
    }

    fn store(&self, packed: &mut Words, entry: &EntryPart, id: u32, slot: u32) {
        let stored = entry.wide && slot < ceildiv(self.elements, 32);
        if stored {
            let offset = self.pairs + slot * comptime!(WideEntry::WORDS as u32);
            packed.set(offset + comptime!(WideEntry::ID as u32), id);
            packed.set(offset + comptime!(WideEntry::LOW as u32), entry.low);
            packed.set(offset + comptime!(WideEntry::HIGH as u32), entry.high);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct EntryPairCountInput {
    state: TileTensor<'static>,
    indices: TileTensor<'static>,
    slots: TileTensor<'static>,
    pairs: EntryPairRows,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

struct EntryPairCounting;

#[cube]
impl Kernel for EntryPairCounting {
    type Input = EntryPairCountInput;

    fn execute(mut input: EntryPairCountInput, space: &Partitioning) {
        let state = Words::of(&input.state.tile(space), WORD);
        let selected = input.pairs.selected(&input.indices.tile(space));
        let mut slots = Words::of(&input.slots.tile_mut(space), WORD);
        let pairs = input.pairs.pairs;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let pair = unit.origin(ITEM) as u32;
                let first = input.pairs.part(&state, &selected, 2 * pair);
                let second = input.pairs.part(&state, &selected, 2 * pair + 1);
                let wide = u32::cast_from(first.wide) + u32::cast_from(second.wide);
                let prefix = parallel::scan_prefix(wide, comptime!(input.scan), &members);
                if pair < pairs {
                    slots.set(pair, prefix.inclusive);
                }
                if members.unit == 0 {
                    slots.set(pairs + group.coord(ITEM) as u32, prefix.total);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct EntryPairInput {
    state: TileTensor<'static>,
    indices: TileTensor<'static>,
    slots: TileTensor<'static>,
    packed: TileTensor<'static>,
    written: TileTensor<'static>,
    pairs: EntryPairRows,
}

struct EntryPairGather;

#[cube]
impl Kernel for EntryPairGather {
    type Input = EntryPairInput;

    fn execute(mut input: EntryPairInput, space: &Partitioning) {
        let state = Words::of(&input.state.tile(space), WORD);
        let selected = input.pairs.selected(&input.indices.tile(space));
        let slots = Words::of(&input.slots.tile(space), WORD);
        let mut packed = Words::of(&input.packed.tile_mut(space), WORD);
        let mut written = Words::of(&input.written.tile_mut(space), WORD);
        let pairs = input.pairs.pairs;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let pair = unit.origin(ITEM) as u32;
                let block = group.coord(ITEM) as u32;
                if pair == 0 {
                    written.set(0, slots.get(pairs + ceildiv(pairs, members.width) - 1));
                }
                if pair < pairs {
                    let first = input.pairs.part(&state, &selected, 2 * pair);
                    let second = input.pairs.part(&state, &selected, 2 * pair + 1);
                    let wide = u32::cast_from(first.wide) + u32::cast_from(second.wide);
                    let slot = slots.get(pair) - wide
                        + select(block > 0, slots.get(pairs + block - 1), 0u32);
                    input.pairs.store(&mut packed, &first, 2 * pair, slot);
                    input.pairs.store(
                        &mut packed,
                        &second,
                        2 * pair + 1,
                        slot + u32::cast_from(first.wide),
                    );
                    packed.set(pair, (first.low & 0xffff) | ((second.low & 0xffff) << 16));
                }
            }
        }
    }
}

word_layout!(
    struct WideEntry {
        id: u32 => ID,
        low: u32 => LOW,
        high: u32 => HIGH,
    }
);

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum Transfer {
    Gather,
    Scatter,
}

#[derive(CubeType, CubeLaunch)]
struct TransferInput {
    source: TileTensor<'static>,
    target: TileTensor<'static>,
    indices: TileTensor<'static>,
    rows: u32,
    actors: u32,
    count: u32,
    #[cube(comptime)]
    stage: Transfer,
}

struct RegistryTransfers;

#[cube]
impl Kernel for RegistryTransfers {
    type Input = TransferInput;

    fn execute(mut input: TransferInput, space: &Partitioning) {
        let source = Words::of(&input.source.tile(space), WORD);
        let mut target = Words::of(&input.target.tile_mut(space), WORD);
        let selected = SelectedWords::new(
            Words::of(&input.indices.tile(space), WORD),
            input.rows,
            input.actors,
        );
        let tick = comptime!(TICK_WORDS as u32);
        for group in space {
            for unit in &group {
                let id = unit.origin(ITEM) as u32;
                if id < input.count {
                    let coordinate = selected.coordinate(id);
                    match comptime!(input.stage) {
                        Transfer::Gather => {
                            target.set_amount(id * tick, source.amount(coordinate * tick));
                        }
                        Transfer::Scatter => {
                            target.set_amount(coordinate * tick, source.amount(id * tick));
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn transfer(
    device: &Device,
    source: &CubeTensor,
    target: &CubeTensor,
    indices: &CubeTensor,
    actors: usize,
    stage: Transfer,
) {
    let count = match stage {
        Transfer::Scatter => source.meta.shape()[0],
        _ => target.meta.shape()[0],
    } / TICK_WORDS;
    let source_words = source.meta.num_elements();
    let target_words = target.meta.num_elements();
    let rows = indices.meta.num_elements();
    RegistryTransfers::launch_tiled(
        device,
        Tiling::over(ITEM, count, device.workgroup())
            .axis(WORD, source_words.max(target_words).max(rows)),
        |binder| TransferInputLaunch {
            source: binder.bind(source, &[WORD], &[source_words]),
            target: binder.bind(target, &[WORD], &[target_words]),
            indices: binder.bind(indices, &[WORD], &[rows]),
            rows: rows as u32,
            actors: actors as u32,
            count: count as u32,
            stage,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_entry_read_preserves_sparse_and_dense_wide_values_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?.metered();
        let selected = [5u32, 2, 0];
        let rows = StagedRows {
            indices: device.tensor(&selected),
            stride: 7,
            elements: 33,
        };
        let mut mixed = (0..77).map(|i| 65_535 - i).collect::<Vec<_>>();
        mixed[5] = u64::MAX;
        mixed[70] = 65_536;
        for values in [mixed, vec![1u64 << 48; 77]] {
            let state = device.tensor(bytemuck::cast_slice(
                &bad_econ_compute::storage::layout::encode(&values),
            ));
            let expected = values
                .chunks_exact(7)
                .flat_map(|row| selected.map(|id| row[id as usize]))
                .collect::<Vec<_>>();
            let before = device.readbacks.bytes();
            let packed = rows.read_packed(&device, &state)?;
            assert_eq!(packed, expected);
            let first_read = (1 + 17 + 2 * 3) * size_of::<u32>() as u64;
            let dense = expected.iter().filter(|&&v| v > u16::MAX as u64).count() > 2;
            assert_eq!(
                device.readbacks.bytes() - before,
                first_read + u64::from(dense) * (rows.elements * size_of::<u64>()) as u64
            );
        }
        Ok(())
    }
}
