use super::views::{SelectedWords, SelectionShape, SelectionShapeLaunch};
use super::*;
use bad_econ_compute::capabilities::Backend;
use bad_econ_compute::gpu::device::WordRange;
use bad_econ_compute::system::Members;
use bad_econ_compute::{
    parallel,
    storage::{
        layout::{TICK_WORDS, decode},
        rows::word_layout,
    },
};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};

use bad_econ_domain::{BASE_FIELDS, StateLayout};

#[derive(Default)]
pub(crate) struct LivingRows {
    words: Vec<u32>,
}

impl LivingRows {
    pub(super) fn requested(
        source: RegistrySource<'_>,
        requests: &[PendingRecord],
    ) -> Result<Self> {
        match requests
            .iter()
            .any(|record| record.request.is(RequestKind::Estate))
        {
            true => Self::read(
                source.device,
                source.state,
                source.shape,
                source.metadata.actors.len(),
            ),
            false => Ok(Self::default()),
        }
    }

    fn read(
        device: &Device,
        state: &CubeTensor,
        shape: LedgerShape,
        actors: usize,
    ) -> Result<Self> {
        let words = actors.div_ceil(u32::BITS as usize);
        let packed = device.empty(words);
        dispatch::<_, LivingRowsInput>(
            device,
            pack_living_rows,
            Tiling::over(words, device.workgroup()),
            || LivingRowsInputLaunch {
                state: state.buffer_arg(),
                packed: packed.buffer_arg(),
                offset: (Field::LivingMembers as usize * shape.stride) as u32,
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
    state: Words,
    packed: Words,
    offset: u32,
    actors: u32,
    words: u32,
}

#[system(threads)]
fn pack_living_rows(input: Config<LivingRowsInput>, members: Members) {
    let mut input = input.value;
    let state = input.state;
    let mut packed = input.packed;
    let word = members.item;
    if word < input.words {
        let first = word * comptime!(u32::BITS);
        let start = input.offset + first;
        let mut mask = 0u32;
        for bit in 0..min(input.actors - first, comptime!(u32::BITS)) {
            let living = state.amount((start + bit) * comptime!(TICK_WORDS as u32));
            mask |= u32::cast_from(!equal(living, zero())) << bit;
        }
        packed.set(word, mask);
    }
}

pub(crate) struct Selection {
    pub(super) rows: CubeTensor,
    pub(super) indices: CubeTensor,
    delivering: usize,
}

impl Selection {
    pub(super) fn new(device: &Device, rows: &[u32], delivering: &[u32]) -> Self {
        let selected = device.tensor(rows);
        Self {
            indices: match delivering {
                [] => selected.clone(),
                _ => device.tensor(&[rows, delivering].concat()),
            },
            rows: selected,
            delivering: delivering.len(),
        }
    }

    pub(super) fn launch(&self, shape: LedgerShape) -> SelectionShapeLaunch {
        SelectionShapeLaunch {
            rows: self.rows.meta.num_elements() as u32,
            delivering: self.delivering as u32,
            ledger: shape.launch(),
        }
    }
}

pub(super) struct StagedRows {
    pub(super) selection: Selection,
    pub(super) shape: LedgerShape,
    pub(super) elements: usize,
}

const STAGED_ELEMENT_BYTES: u64 = 16;
const PACKED_MIN_ELEMENTS: usize = 16_384;
const PACKED_MAX_ELEMENTS: usize = 4_194_304;

impl StagedRows {
    pub(super) fn new(
        device: &Device,
        shape: LedgerShape,
        rows: &[usize],
        delivering: &[usize],
        purpose: &str,
    ) -> Result<Self> {
        let words = |rows: &[usize]| rows.iter().map(|&row| row as u32).collect::<Vec<_>>();
        let deliveries = StateLayout::ring_end_for(shape.ring) - BASE_FIELDS;
        let elements = rows.len() * BASE_FIELDS + delivering.len() * deliveries;
        device.admit(purpose, elements as u64 * STAGED_ELEMENT_BYTES)?;
        Ok(Self {
            selection: Selection::new(device, &words(rows), &words(delivering)),
            shape,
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
        let tiling = || Tiling::over(pairs, device.workgroup());
        let pair_rows = || EntryPairRowsLaunch {
            selection: self.selection.launch(self.shape),
            elements: self.elements as u32,
            pairs: pairs as u32,
        };
        dispatch::<_, EntryPairCountInput>(device, count_wide_entries, tiling(), || {
            EntryPairCountInputLaunch {
                state: state.buffer_arg(),
                indices: self.selection.indices.buffer_arg(),
                slots: slots.buffer_arg(),
                pairs: pair_rows(),
                scan: parallel::ScanMode::new(device),
            }
        });
        parallel::scan(device, &slots, pairs, blocks);
        dispatch::<_, EntryPairInput>(device, gather_entry_pairs, tiling(), || {
            EntryPairInputLaunch {
                state: state.buffer_arg(),
                indices: self.selection.indices.buffer_arg(),
                slots: slots.buffer_arg(),
                packed: packed.buffer_arg(),
                written: written.buffer_arg(),
                pairs: pair_rows(),
            }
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
            &self.selection,
            self.shape,
            Transfer::Gather,
        );
        Ok(decode(&device.read(&values)?))
    }
}

#[derive(CubeType, CubeLaunch)]
struct EntryPairRows {
    selection: SelectionShape,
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
        let value = selected.load(state, id);
        let low = select(present, value.extract(0usize), 0u32);
        let high = select(present, value.extract(1usize), 0u32);
        EntryPart {
            low,
            high,
            wide: low > 0xffff || high != 0,
        }
    }

    fn selected(&self, indices: &Words) -> SelectedWords {
        SelectedWords::new(indices.clone(), self.selection)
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
    state: Words,
    indices: Words,
    slots: Words,
    pairs: EntryPairRows,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[system(threads)]
fn count_wide_entries(input: Config<EntryPairCountInput>, members: Members) {
    let mut input = input.value;
    let state = input.state;
    let selected = input.pairs.selected(&input.indices);
    let mut slots = input.slots;
    let pairs = input.pairs.pairs;

    let pair = members.item;
    let first = input.pairs.part(&state, &selected, 2 * pair);
    let second = input.pairs.part(&state, &selected, 2 * pair + 1);
    let wide = u32::cast_from(first.wide) + u32::cast_from(second.wide);
    let prefix = parallel::scan_prefix(wide, comptime!(input.scan), &members);
    if pair < pairs {
        slots.set(pair, prefix.inclusive);
    }
    if members.unit == 0 {
        slots.set(pairs + members.group, prefix.total);
    }
}

#[derive(CubeType, CubeLaunch)]
struct EntryPairInput {
    state: Words,
    indices: Words,
    slots: Words,
    packed: Words,
    written: Words,
    pairs: EntryPairRows,
}

#[system(threads)]
fn gather_entry_pairs(input: Config<EntryPairInput>, members: Members) {
    let mut input = input.value;
    let state = input.state;
    let selected = input.pairs.selected(&input.indices);
    let slots = input.slots;
    let mut packed = input.packed;
    let mut written = input.written;
    let pairs = input.pairs.pairs;

    let pair = members.item;
    let block = members.group;
    if pair == 0 {
        written.set(0, slots.get(pairs + ceildiv(pairs, members.width) - 1));
    }
    if pair < pairs {
        let first = input.pairs.part(&state, &selected, 2 * pair);
        let second = input.pairs.part(&state, &selected, 2 * pair + 1);
        let wide = u32::cast_from(first.wide) + u32::cast_from(second.wide);
        let slot = slots.get(pair) - wide + select(block > 0, slots.get(pairs + block - 1), 0u32);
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
    source: Words,
    target: Words,
    indices: Words,
    selection: SelectionShape,
    count: u32,
    #[cube(comptime)]
    stage: Transfer,
}

#[system(threads)]
fn transfer_registry_rows(input: Config<TransferInput>, members: Members) {
    let mut input = input.value;
    let source = input.source;
    let mut target = input.target;
    let selected = SelectedWords::new(input.indices, input.selection);
    let tick = comptime!(TICK_WORDS as u32);
    let id = members.item;
    if id < input.count {
        match comptime!(input.stage) {
            Transfer::Gather => {
                target.set_amount(id * tick, selected.load(&source, id));
            }
            Transfer::Scatter => {
                selected.store(&mut target, id, source.amount(id * tick));
            }
        }
    }
}

pub(super) fn transfer(
    device: &Device,
    source: &CubeTensor,
    target: &CubeTensor,
    selection: &Selection,
    shape: LedgerShape,
    stage: Transfer,
) {
    let count = match stage {
        Transfer::Scatter => source.meta.shape()[0],
        _ => target.meta.shape()[0],
    } / TICK_WORDS;
    dispatch::<_, TransferInput>(
        device,
        transfer_registry_rows,
        Tiling::over(count, device.workgroup()),
        || TransferInputLaunch {
            source: source.buffer_arg(),
            target: target.buffer_arg(),
            indices: selection.indices.buffer_arg(),
            selection: selection.launch(shape),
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
            selection: Selection::new(&device, &selected, &[]),
            shape: LedgerShape {
                stride: 7,
                first_firm: 0,
                ring: 1,
                fields: 400,
                firm_tail: 350,
                final_sales: 360,
            },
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
