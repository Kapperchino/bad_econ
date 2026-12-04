use super::*;
use crate::simulation::capabilities::Backend;
use crate::simulation::system::Kernel;
use crate::simulation::{
    decode,
    storage::{
        layout::TICK_WORDS,
        rows::{RecordViewMut, SelectedRows, WordOffset, word_layout},
    },
};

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
        LivingRowPacking::launch_elements(
            device,
            words,
            LivingRowsInputLaunch {
                state: state.buffer_arg(),
                packed: packed.buffer_arg(),
                offset: (Field::LivingMembers as usize * stride) as u32,
                actors: actors as u32,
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
    state: Box<[Ticks]>,
    packed: Box<[u32]>,
    offset: u32,
    actors: u32,
}

struct LivingRowPacking;

#[cube]
impl Kernel for LivingRowPacking {
    type Input = LivingRowsInput;

    fn execute(mut input: LivingRowsInput) {
        let word = ABSOLUTE_POS;
        if word < input.packed.len() {
            let first = word as u32 * comptime!(u32::BITS);
            let rows = WordOffset::new(input.offset + first);
            let mut mask = 0u32;
            for bit in 0..min(input.actors - first, comptime!(u32::BITS)) {
                let living = input.state[rows.word(bit)];
                mask |= u32::cast_from(!equal(living, zero())) << bit;
            }
            input.packed[word] = mask;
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

impl StagedRows {
    pub(super) fn new(
        device: &Device,
        state: &CubeTensor,
        source_fields: usize,
        selected: &[usize],
        staging: Staging,
    ) -> Result<Self> {
        let fields = match staging {
            Staging::Entry => crate::domain::BASE_FIELDS,
            Staging::Settlement { fields } => fields,
        };
        let elements = selected.len() * fields;
        device.admit(
            match staging {
                Staging::Entry => "entry staging",
                Staging::Settlement { .. } => "settlement staging",
            },
            elements as u64 * 16,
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
            (Backend::Metal, 16_384..=4_194_304) => self.read_packed(device, state),
            _ => self.read(device, state),
        }
    }

    fn read_packed(&self, device: &Device, state: &CubeTensor) -> Result<Vec<u64>> {
        let pairs = self.elements.div_ceil(2);
        let wide_capacity = self.elements.div_ceil(32);
        let packed = device.empty(pairs + wide_capacity * WideEntry::WORDS);
        let written = device.empty(1);
        device.clear(&written);
        device.clear(&packed);
        EntryPairGather::launch_elements(
            device,
            pairs,
            EntryPairInputLaunch {
                state: state.buffer_arg(),
                indices: self.indices.buffer_arg(),
                packed: packed.buffer_arg(),
                written: written.buffer_arg(),
                stride: self.stride as u32,
                elements: self.elements as u32,
            },
        );
        let [count, words] =
            device.read_prefixes([(&written, 1), (&packed, packed.meta.num_elements())])?;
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
struct EntryPairInput {
    state: Box<[Ticks]>,
    indices: Box<[u32]>,
    packed: Box<[u32]>,
    written: Box<[Atomic<u32>]>,
    stride: u32,
    elements: u32,
}

struct EntryPairGather;

#[cube]
impl Kernel for EntryPairGather {
    type Input = EntryPairInput;

    fn execute(mut input: EntryPairInput) {
        let pair = ABSOLUTE_POS as u32;
        let elements = input.elements;
        let pairs = ceildiv(elements, 2);
        if pair < pairs {
            let selected = SelectedRows::new(&input.indices, input.stride);
            let mut narrow = 0u32;
            #[unroll]
            for part in 0..2u32 {
                let id = 2 * pair + part;
                if id < elements {
                    let value = input.state[selected.coordinate(id) as usize];
                    let low = value.extract(0usize);
                    let high = value.extract(1usize);
                    narrow |= (low & 0xffff) << (part * 16);
                    if low > 0xffff || high != 0 {
                        let slot = input.written[0usize].fetch_add(1);
                        let offset = pairs + slot * comptime!(WideEntry::WORDS as u32);
                        if slot < ceildiv(elements, 32) {
                            let mut entry = RecordViewMut::at(&mut input.packed, offset as usize);
                            entry.set_number(WideEntry::ID, id);
                            entry.set_number(WideEntry::LOW, low);
                            entry.set_number(WideEntry::HIGH, high);
                        }
                    }
                }
            }
            input.packed[pair as usize] = narrow;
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
    source: Box<[Ticks]>,
    target: Box<[Ticks]>,
    indices: Box<[u32]>,
    actors: u32,
    #[cube(comptime)]
    stage: Transfer,
}

struct RegistryTransfers;

#[cube]
impl Kernel for RegistryTransfers {
    type Input = TransferInput;

    fn execute(mut input: TransferInput) {
        transfer_rows(
            &input.source,
            &mut input.target,
            &input.indices,
            input.actors,
            comptime!(input.stage),
        );
    }
}

#[cube]
fn transfer_rows(
    source: &[Ticks],
    target: &mut [Ticks],
    indices: &[u32],
    actors: u32,
    #[comptime] stage: Transfer,
) {
    let id = ABSOLUTE_POS;
    match stage {
        Transfer::Gather => {
            if id < target.len() {
                let field = id / indices.len();
                let actor = indices[id % indices.len()] as usize;
                target[id] = source[field * actors as usize + actor];
            }
        }
        Transfer::Scatter => {
            if id < source.len() {
                let field = id / indices.len();
                let actor = indices[id % indices.len()] as usize;
                target[field * actors as usize + actor] = source[id];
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
    };
    RegistryTransfers::launch_elements(
        device,
        count / TICK_WORDS,
        TransferInputLaunch {
            source: source.buffer_arg(),
            target: target.buffer_arg(),
            indices: indices.buffer_arg(),
            actors: actors as u32,
            stage,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_entry_read_preserves_sparse_and_dense_wide_values_on_gpu() -> Result<()> {
        let device = crate::simulation::tests::device(64)?.metered();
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
            let state = device.tensor(bytemuck::cast_slice(&crate::simulation::encode(&values)));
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
