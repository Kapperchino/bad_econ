use super::request::RequestWord;
use super::views::{ITEM, ITEM_WORD};
use super::*;
use crate::domain::demography::Sex;
use crate::simulation::capabilities::Backend;
use crate::simulation::system::{AsBufferArg, Kernel, Members, Partitioning};
use crate::simulation::{
    parallel,
    storage::{rows::word_layout, tiles::Row},
};
use cubecl::tile::TileTensor;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(in crate::simulation) struct BirthCode(u32);

impl BirthCode {
    #[cfg(test)]
    pub const NONE: Self = Self(0);

    #[cfg(test)]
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
    pub(in crate::simulation) struct PendingRecord {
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
pub(in crate::simulation) struct RecordBuffers<'a> {
    pub requests: &'a CubeTensor,
    pub births: &'a CubeTensor,
    pub scratch: &'a CubeTensor,
}

#[cfg(test)]
pub(in crate::simulation) fn from_dense(
    requests: &[RequestWord],
    births: &[u32],
) -> Result<Vec<PendingRecord>> {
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
    pub fn read(self, device: &Device, output: &CubeTensor) -> Result<Vec<PendingRecord>> {
        let Self {
            requests,
            births,
            scratch,
        } = self;
        let actors = requests.meta.num_elements();
        parallel::scan(
            device,
            scratch,
            actors,
            actors.div_ceil(device.workgroup as usize),
        );
        let birth_words = births.meta.num_elements();
        RecordCompaction::launch_tiled(
            device,
            Tiling::over(ITEM, actors, device.workgroup),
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

pub(in crate::simulation) fn upload_requests(
    device: &Device,
    records: &[PendingRecord],
    actors: usize,
) -> CubeTensor {
    let input = device.tensor(bytemuck::cast_slice(records));
    let requests = device.empty(actors);
    device.clear(&requests);
    RequestExpansion::launch_tiled(
        device,
        Tiling::over(ITEM, records.len(), device.workgroup).axis(ITEM_WORD, PendingRecord::WORDS),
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
    requests: Box<[u32]>,
    count: u32,
}

struct RequestExpansion;

#[cube]
impl Kernel for RequestExpansion {
    type Input = RequestInput;

    fn execute(input: RequestInput, space: &Partitioning) {
        let records = input.records.tile(space);
        let mut requests = Words::buffer(&input.requests);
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
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct RecordCountBuffers {
    pub births: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub actors: u32,
    #[cube(comptime)]
    pub scan: parallel::ScanMode,
}

#[derive(CubeType)]
pub(in crate::simulation) struct RecordCountTiles {
    pub births: Words,
    pub scratch: Words,
    pub actors: u32,
    #[cube(comptime)]
    pub scan: parallel::ScanMode,
}

#[cube]
impl RecordCountTiles {
    pub(in crate::simulation) fn of(input: RecordCountBuffers) -> RecordCountTiles {
        RecordCountTiles {
            births: Words::buffer(&input.births),
            scratch: Words::buffer(&input.scratch),
            actors: input.actors,
            scan: comptime!(input.scan),
        }
    }
}

#[derive(CubeType)]
pub(in crate::simulation) struct ProposedRecord {
    pub buffers: RecordCountTiles,
    pub request: u32,
}

#[derive(CubeType, CubeLaunch)]
struct RecordCompactionInput {
    requests: TileTensor<'static>,
    births: TileTensor<'static>,
    scratch: Box<[u32]>,
    output: Box<[u32]>,
    count: u32,
}

struct RecordCompaction;
pub(in crate::simulation) struct CountRecords;

#[cube]
impl GpuPass<ProposedRecord> for CountRecords {
    type Output = ();

    fn execute(mut input: ProposedRecord, space: &Partitioning) {
        let count = input.buffers.actors;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let actor = members.item;
                let mut present = 0u32;
                if actor < count {
                    present =
                        u32::cast_from(input.request > 0 || input.buffers.births.get(actor) > 0);
                }
                let prefix =
                    parallel::scan_prefix(present, comptime!(input.buffers.scan), &members);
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
}

#[cube]
impl Kernel for RecordCompaction {
    type Input = RecordCompactionInput;

    fn execute(input: RecordCompactionInput, space: &Partitioning) {
        let requests = Words::of(&input.requests.tile(space), ITEM);
        let births = Words::of(&input.births.tile(space), ITEM);
        let scratch = Words::buffer(&input.scratch);
        let mut output = Words::buffer(&input.output);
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
                    let base = slot * comptime!(PendingRecord::WORDS as u32)
                        + comptime!(COUNT_WORDS as u32);
                    output.set(base + comptime!(PendingRecord::ACTOR as u32), actor);
                    output.set(base + comptime!(PendingRecord::REQUEST as u32), request);
                    output.set(base + comptime!(PendingRecord::BIRTH as u32), birth);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::system::{Pipeline, gpu_passes};

    #[derive(CubeType, CubeLaunch)]
    struct RequestsInput {
        requests: TileTensor<'static>,
        records: RecordCountBuffers,
    }

    struct LoadRequest;

    type PendingCounting = Pipeline<RequestsInput, gpu_passes![LoadRequest, CountRecords]>;

    #[cube]
    impl GpuPass<RequestsInput> for LoadRequest {
        type Output = ProposedRecord;

        fn execute(input: RequestsInput, space: &Partitioning) -> ProposedRecord {
            let requests = Words::of(&input.requests.tile(space), ITEM);
            let mut request = 0u32;
            for group in space {
                for unit in &group {
                    request = requests.get(unit.origin(ITEM) as u32);
                }
            }
            ProposedRecord {
                buffers: RecordCountTiles::of(input.records),
                request,
            }
        }
    }

    #[test]
    fn pending_records_preserve_sparse_actor_order_and_partial_workgroups_on_gpu() -> Result<()> {
        let workgroup = 64;
        let device = crate::simulation::tests::device(workgroup)?.metered();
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
                let output = device.tensor(&vec![u32::MAX; count * 3 + 1]);
                PendingCounting::launch_tiled(
                    &device,
                    Tiling::over(ITEM, count, workgroup),
                    |binder| RequestsInputLaunch {
                        requests: binder.bind(&requests, &[ITEM], &[count]),
                        records: RecordCountBuffersLaunch {
                            births: births.buffer_arg(),
                            scratch: scratch.buffer_arg(),
                            actors: crate::simulation::system::word_count(&births) as u32,
                            scan,
                        },
                    },
                );
                let before = device.readbacks.bytes();
                let actual = RecordBuffers {
                    requests: &requests,
                    births: &births,
                    scratch: &scratch,
                }
                .read(&device, &output)?;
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
