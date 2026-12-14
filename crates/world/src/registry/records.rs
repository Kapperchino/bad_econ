use super::request::RequestWord;
use super::*;
#[cfg(any(test, feature = "testing"))]
use anyhow::Context;
use bad_econ_compute::capabilities::Backend;
use bad_econ_compute::system::{AsBufferArg, ITEM, ITEM_WORD, Members, Partitioning};
use bad_econ_compute::{
    parallel,
    storage::{rows::word_layout, tiles::Row},
};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use bad_econ_domain::demography::Sex;
use cubecl::tile::TileTensor;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BirthCode(u32);

impl BirthCode {
    #[cfg(any(test, feature = "testing"))]
    pub const NONE: Self = Self(0);

    #[cfg(any(test, feature = "testing"))]
    pub const fn new(word: u32) -> Self {
        Self(word)
    }

    pub fn sex(self) -> Option<Sex> {
        match self.0 {
            0 => None,
            1 => Some(Sex::Female),
            _ => Some(Sex::Male),
        }
    }
}

word_layout!(
    #[derive(Debug, PartialEq, Eq)]
    pub struct PendingRecord {
        actor: u32 => ACTOR,
        request: RequestWord => REQUEST,
        birth: BirthCode => BIRTH,
    }
);

const COUNT_WORDS: usize = 1;
const PREFIX_MIN_ACTORS: usize = 4096;
const PREFIX_ACTORS_PER_RECORD: usize = 64;
const PREFIX_MAX_RECORDS: usize = 16_384;

#[derive(Clone, Copy)]
pub struct RecordBuffers<'a> {
    pub requests: &'a CubeTensor,
    pub births: &'a CubeTensor,
    pub scratch: &'a CubeTensor,
    pub records: &'a CubeTensor,
}

#[cfg(any(test, feature = "testing"))]
pub fn from_dense(requests: &[RequestWord], births: &[u32]) -> Result<Vec<PendingRecord>> {
    (requests.len() == births.len())
        .then(|| {
            requests
                .iter()
                .zip(births)
                .enumerate()
                .filter(|(_, (request, birth))| request.is_some() || **birth != 0)
                .map(|(actor, (&request, &birth))| PendingRecord {
                    actor: actor as u32,
                    request,
                    birth: BirthCode::new(birth),
                })
                .collect()
        })
        .context("registry request and birth counts differ")
}

impl RecordBuffers<'_> {
    pub fn record_words(actors: usize) -> usize {
        COUNT_WORDS + actors * PendingRecord::WORDS
    }

    pub fn read(self, device: &Device) -> Result<Vec<PendingRecord>> {
        let Self {
            requests,
            births,
            scratch,
            records: output,
        } = self;
        let actors = requests.meta.num_elements();
        parallel::scan(
            device,
            scratch,
            actors,
            actors.div_ceil(device.workgroup() as usize),
        );
        let birth_words = births.meta.num_elements();
        dispatch::<_, RecordCompactionInput>(
            device,
            compact_records,
            Tiling::over(ITEM, actors, device.workgroup()),
            |binder| RecordCompactionInputLaunch {
                requests: binder.bind(requests, &[ITEM], &[actors]),
                births: binder.bind(births, &[ITEM], &[birth_words]),
                scratch: scratch.buffer_arg(),
                output: output.buffer_arg(),
                count: actors as u32,
            },
        );
        let prefix = match (device.capabilities.backend, actors) {
            (Backend::Metal, PREFIX_MIN_ACTORS..) => {
                (actors / PREFIX_ACTORS_PER_RECORD).min(PREFIX_MAX_RECORDS)
            }
            _ => 0,
        };
        let initial = device.read_range(output, 0, COUNT_WORDS + prefix * PendingRecord::WORDS)?;
        let count = initial[0] as usize;
        let mut records = bytemuck::cast_slice::<u32, PendingRecord>(
            &initial[COUNT_WORDS..COUNT_WORDS + count.min(prefix) * PendingRecord::WORDS],
        )
        .to_vec();
        if count > prefix {
            let remainder = device.read_range(
                output,
                initial.len(),
                (count - prefix) * PendingRecord::WORDS,
            )?;
            records.extend_from_slice(bytemuck::cast_slice(&remainder));
        }
        Ok(records)
    }
}

pub fn upload_requests(device: &Device, records: &[PendingRecord], actors: usize) -> CubeTensor {
    let input = device.tensor(bytemuck::cast_slice(records));
    let requests = device.empty(actors);
    device.clear(&requests);
    dispatch::<_, RequestInput>(
        device,
        expand_requests,
        Tiling::over(ITEM, records.len(), device.workgroup()).axis(ITEM_WORD, PendingRecord::WORDS),
        |binder| RequestInputLaunch {
            records: binder.bind(
                &input,
                &[ITEM, ITEM_WORD],
                &[records.len(), PendingRecord::WORDS],
            ),
            requests: requests.buffer_arg(),
            count: records.len() as u32,
        },
    );
    requests
}

#[derive(CubeType, CubeLaunch)]
struct RequestInput {
    records: TileTensor<'static>,
    requests: Words,
    count: u32,
}

#[system(raw)]
fn expand_requests(input: Config<RequestInput>, space: &Partitioning) {
    let input = input.value;
    let records = input.records.tile(space);
    let mut requests = input.requests;
    for group in space {
        for unit in &group {
            if (unit.origin(ITEM) as u32) < input.count {
                let record = Row::of(&records.at(&unit), ITEM_WORD);
                requests.set(
                    record.number(PendingRecord::ACTOR),
                    record.number(PendingRecord::REQUEST),
                );
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct RecordCountBuffers {
    pub births: Words,
    pub scratch: Words,
    pub actors: u32,
    #[cube(comptime)]
    pub scan: parallel::ScanMode,
}

#[derive(CubeType)]
pub struct ProposedRecord {
    pub buffers: RecordCountBuffers,
    pub request: u32,
}

#[derive(CubeType, CubeLaunch)]
struct RecordCompactionInput {
    requests: TileTensor<'static>,
    births: TileTensor<'static>,
    scratch: Words,
    output: Words,
    count: u32,
}

#[cube]
pub fn count_records(mut input: ProposedRecord, space: &Partitioning) {
    let count = input.buffers.actors;
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            let actor = members.item;
            let mut present = 0u32;
            if actor < count {
                present = u32::cast_from(input.request > 0 || input.buffers.births.get(actor) > 0);
            }
            let prefix = parallel::scan_prefix(present, comptime!(input.buffers.scan), &members);
            if actor < count {
                input.buffers.scratch.set(actor, prefix.inclusive);
            }
            if members.unit == 0 {
                input
                    .buffers
                    .scratch
                    .set(count + members.group, prefix.total);
            }
        }
    }
}

#[system(raw)]
fn compact_records(input: Config<RecordCompactionInput>, space: &Partitioning) {
    let input = input.value;
    let requests = Words::of(&input.requests.tile(space), ITEM);
    let births = Words::of(&input.births.tile(space), ITEM);
    let scratch = input.scratch;
    let mut output = input.output;
    let count = input.count;
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            let actor = unit.origin(ITEM) as u32;
            let block = group.coord(ITEM) as u32;
            if actor == 0 {
                output.set(0, scratch.get(count + ceildiv(count, members.width) - 1));
            }
            let request = requests.get(actor);
            let birth = births.get(actor);
            let present = actor < count && (request > 0 || birth > 0);
            if present {
                let slot = scratch.get(actor) - 1
                    + select(block > 0, scratch.get(count + block - 1), 0u32);
                let base =
                    slot * comptime!(PendingRecord::WORDS as u32) + comptime!(COUNT_WORDS as u32);
                output.set(base + comptime!(PendingRecord::ACTOR as u32), actor);
                output.set(base + comptime!(PendingRecord::REQUEST as u32), request);
                output.set(base + comptime!(PendingRecord::BIRTH as u32), birth);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_compute::system::{Config, dispatch};

    #[derive(CubeType, CubeLaunch)]
    struct RequestsInput {
        requests: TileTensor<'static>,
        records: RecordCountBuffers,
    }

    #[system(raw)]
    fn pending_counting(input: Config<RequestsInput>, space: &Partitioning) {
        let input = input.value;
        count_records(load_request(input, space), space);
    }

    #[cube]
    fn load_request(input: RequestsInput, space: &Partitioning) -> ProposedRecord {
        let requests = Words::of(&input.requests.tile(space), ITEM);
        let mut request = 0u32;
        for group in space {
            for unit in &group {
                request = requests.get(unit.origin(ITEM) as u32);
            }
        }
        ProposedRecord {
            buffers: input.records,
            request,
        }
    }

    #[test]
    fn pending_records_preserve_sparse_actor_order_and_partial_workgroups_on_gpu() -> Result<()> {
        let workgroup = 64;
        let device = bad_econ_compute::testing::device(workgroup)?.metered();
        for scan in [parallel::ScanMode::Shared, parallel::ScanMode::new(&device)] {
            for (count, period) in [
                (1, 7),
                (31, 7),
                (32, 7),
                (33, 7),
                (65, 7),
                (257, 7),
                (4097, 7),
                (4097, 257),
            ] {
                let requests = (0..count)
                    .map(|actor| match actor % period {
                        1 | 3 => actor as u32 + 1,
                        _ => 0,
                    })
                    .collect::<Vec<_>>();
                let births = (0..count)
                    .map(|actor| match actor % period {
                        2 | 3 => actor as u32 % 2 + 1,
                        _ => 0,
                    })
                    .collect::<Vec<_>>();
                let expected = (0..count)
                    .filter(|&actor| requests[actor] > 0 || births[actor] > 0)
                    .map(|actor| PendingRecord {
                        actor: actor as u32,
                        request: RequestWord::from_bits(requests[actor]),
                        birth: BirthCode::new(births[actor]),
                    })
                    .collect::<Vec<_>>();
                let mut expected_requests = requests.clone();
                expected_requests.resize(count + 3, 0);
                let requests = device.tensor(&requests);
                let births = device.tensor(&births);
                let scratch = device.tensor(&vec![u32::MAX; count * 2 + 256]);
                let output = device.tensor(&vec![u32::MAX; RecordBuffers::record_words(count)]);
                dispatch::<_, RequestsInput>(
                    &device,
                    pending_counting,
                    Tiling::over(ITEM, count, workgroup),
                    |binder| RequestsInputLaunch {
                        requests: binder.bind(&requests, &[ITEM], &[count]),
                        records: RecordCountBuffersLaunch {
                            births: births.buffer_arg(),
                            scratch: scratch.buffer_arg(),
                            actors: bad_econ_compute::system::word_count(&births) as u32,
                            scan,
                        },
                    },
                );
                let before = device.readbacks.bytes();
                let actual = RecordBuffers {
                    requests: &requests,
                    births: &births,
                    scratch: &scratch,
                    records: &output,
                }
                .read(&device)?;
                assert_eq!(actual, expected, "{workgroup} {scan:?} {count}");
                let minimum = match (device.capabilities.backend, count) {
                    (Backend::Metal, PREFIX_MIN_ACTORS..) => count / PREFIX_ACTORS_PER_RECORD,
                    _ => 0,
                };
                assert_eq!(
                    device.readbacks.bytes() - before,
                    (1 + expected.len().max(minimum) * 3) as u64 * 4
                );
                let expanded = upload_requests(&device, &actual, count + 3);
                assert_eq!(
                    device.read(&expanded)?,
                    expected_requests,
                    "request expansion {workgroup} {scan:?} {count}"
                );
            }
        }
        Ok(())
    }
}
