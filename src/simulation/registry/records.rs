use super::request::RequestWord;
use super::*;
use crate::simulation::{
    parallel,
    storage::rows::{RecordView, RecordViewMut, word_layout},
};

word_layout!(
    #[derive(Debug, PartialEq, Eq)]
    pub(in crate::simulation) struct PendingRecord {
        actor: u32 => ACTOR,
        request: RequestWord => REQUEST,
        birth: u32 => BIRTH,
    }
);

const COUNT_WORDS: usize = 1;

pub(in crate::simulation) struct PendingRecords {
    pub records: Vec<PendingRecord>,
    pub readback_bytes: u64,
}

#[derive(Clone, Copy)]
pub(in crate::simulation) struct RecordBuffers<'a> {
    pub requests: &'a CubeTensor,
    pub births: &'a CubeTensor,
    pub scratch: &'a CubeTensor,
}

impl PendingRecords {
    #[cfg(test)]
    pub fn from_dense(requests: &[RequestWord], births: &[u32]) -> Result<Self> {
        match requests.len() == births.len() {
            true => Ok(Self {
                records: requests
                    .iter()
                    .zip(births)
                    .enumerate()
                    .filter(|(_, (request, birth))| request.is_some() || **birth != 0)
                    .map(|(actor, (&request, &birth))| PendingRecord {
                        actor: actor as u32,
                        request,
                        birth,
                    })
                    .collect(),
                readback_bytes: 0,
            }),
            false => Err(anyhow::anyhow!("registry request and birth counts differ")),
        }
    }

    pub fn read(device: &Device, buffers: RecordBuffers<'_>, output: &CubeTensor) -> Result<Self> {
        let RecordBuffers {
            requests,
            births,
            scratch,
        } = buffers;
        let actors = requests.meta.num_elements();
        parallel::scan(
            device,
            scratch,
            actors,
            actors.div_ceil(device.workgroup as usize),
        );
        RecordCompaction::launch_elements(
            device,
            actors,
            RecordCompactionInputLaunch {
                requests: requests.buffer_arg(),
                births: births.buffer_arg(),
                scratch: scratch.buffer_arg(),
                output: output.buffer_arg(),
            },
        );
        let prefix = match (&device.cube, actors) {
            (cubecl::Device::Metal(_), 4096..) => (actors / 64).min(16_384),
            _ => 0,
        };
        let initial = device.read_range(output, 0, COUNT_WORDS + prefix * PendingRecord::WORDS)?;
        let count = initial[0] as usize;
        let mut records = bytemuck::cast_slice::<u32, PendingRecord>(
            &initial[COUNT_WORDS..COUNT_WORDS + count.min(prefix) * PendingRecord::WORDS],
        )
        .to_vec();
        let mut read_words = initial.len();
        if count > prefix {
            let remainder = device.read_range(
                output,
                initial.len(),
                (count - prefix) * PendingRecord::WORDS,
            )?;
            read_words += remainder.len();
            records.extend_from_slice(bytemuck::cast_slice(&remainder));
        }
        Ok(Self {
            records,
            readback_bytes: (read_words * size_of::<u32>()) as u64,
        })
    }
}

pub(in crate::simulation) fn upload_requests(
    device: &Device,
    records: &[PendingRecord],
    actors: usize,
) -> CubeTensor {
    let input = device.tensor(bytemuck::cast_slice(records));
    let requests = device.empty(actors);
    for stage in [RequestStage::Clear, RequestStage::Scatter] {
        let count = match stage {
            RequestStage::Clear => actors,
            RequestStage::Scatter => records.len(),
        };
        RequestExpansion::launch_elements(
            device,
            count,
            RequestInputLaunch {
                records: input.buffer_arg(),
                requests: requests.buffer_arg(),
                stage,
            },
        );
    }
    requests
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum RequestStage {
    Clear,
    Scatter,
}

#[derive(CubeType, CubeLaunch)]
struct RequestInput {
    records: Box<[u32]>,
    requests: Box<[u32]>,
    #[cube(comptime)]
    stage: RequestStage,
}

struct RequestExpansion;
struct ExpandRequests;

impl System for RequestExpansion {
    type Input = RequestInput;
    type Passes = gpu_passes![ExpandRequests];
}

#[cube]
impl GpuPass<RequestInput> for ExpandRequests {
    type Output = ();

    fn execute(mut input: RequestInput) {
        let id = ABSOLUTE_POS;
        match comptime!(input.stage) {
            RequestStage::Clear => {
                if id < input.requests.len() {
                    input.requests[id] = 0;
                }
            }
            RequestStage::Scatter => {
                if id < input.records.len() / PendingRecord::WORDS {
                    let record = RecordView::at(&input.records, id * PendingRecord::WORDS);
                    let actor = record.number(PendingRecord::ACTOR) as usize;
                    input.requests[actor] = record.number(PendingRecord::REQUEST);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct RecordCountBuffers {
    pub births: Box<[u32]>,
    pub scratch: Box<[u32]>,
    #[cube(comptime)]
    pub scan: parallel::ScanMode,
}

#[derive(CubeType)]
pub(in crate::simulation) struct ProposedRecord {
    pub buffers: RecordCountBuffers,
    pub request: u32,
}

#[derive(CubeType, CubeLaunch)]
struct RecordCompactionInput {
    requests: Box<[u32]>,
    births: Box<[u32]>,
    scratch: Box<[u32]>,
    output: Box<[u32]>,
}

struct RecordCompaction;
pub(in crate::simulation) struct CountRecords;
struct WriteRecords;

impl System for RecordCompaction {
    type Input = RecordCompactionInput;
    type Passes = gpu_passes![WriteRecords];
}

#[cube]
impl GpuPass<ProposedRecord> for CountRecords {
    type Output = ();

    fn execute(mut input: ProposedRecord) {
        let actor = ABSOLUTE_POS;
        let count = input.buffers.births.len();
        let mut present = 0u32;
        if actor < count {
            present = u32::cast_from(input.request > 0 || input.buffers.births[actor] > 0);
        }
        let prefix = parallel::scan_prefix(present, comptime!(input.buffers.scan));
        if actor < count {
            input.buffers.scratch[actor] = prefix.inclusive;
        }
        if UNIT_POS == 0 {
            input.buffers.scratch[count + CUBE_POS] = prefix.total;
        }
    }
}

#[cube]
impl GpuPass<RecordCompactionInput> for WriteRecords {
    type Output = ();

    fn execute(mut input: RecordCompactionInput) {
        write_records(
            &input.requests,
            &input.births,
            &mut input.scratch,
            &mut input.output,
        );
    }
}

#[cube]
fn write_records(requests: &[u32], births: &[u32], scratch: &mut [u32], output: &mut [u32]) {
    let actor = ABSOLUTE_POS;
    let count = requests.len();
    if actor == 0 {
        output[0usize] = scratch[count + ceildiv(count as u32, CUBE_DIM) as usize - 1];
    }
    if actor < count && (requests[actor] > 0 || births[actor] > 0) {
        let mut slot = scratch[actor] - 1;
        if CUBE_POS > 0 {
            slot += scratch[count + CUBE_POS - 1];
        }
        let mut record =
            RecordViewMut::at(output, slot as usize * PendingRecord::WORDS + COUNT_WORDS);
        record.set_number(PendingRecord::ACTOR, actor as u32);
        record.set_number(PendingRecord::REQUEST, requests[actor]);
        record.set_number(PendingRecord::BIRTH, births[actor]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(CubeType, CubeLaunch)]
    struct RequestsInput {
        requests: Box<[u32]>,
        records: RecordCountBuffers,
    }

    struct PendingCounting;
    struct LoadRequest;

    impl System for PendingCounting {
        type Input = RequestsInput;
        type Passes = gpu_passes![LoadRequest, CountRecords];
    }

    #[cube]
    impl GpuPass<RequestsInput> for LoadRequest {
        type Output = ProposedRecord;

        fn execute(input: RequestsInput) -> ProposedRecord {
            let mut request = 0u32;
            if ABSOLUTE_POS < input.requests.len() {
                request = input.requests[ABSOLUTE_POS];
            }
            ProposedRecord {
                buffers: input.records,
                request,
            }
        }
    }

    #[test]
    fn pending_records_preserve_sparse_actor_order_and_partial_workgroups_on_gpu() -> Result<()> {
        let workgroup = 64;
        let device = crate::simulation::tests::device(workgroup)?;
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
                        birth: births[actor],
                    })
                    .collect::<Vec<_>>();
                let mut expected_requests = requests.clone();
                expected_requests.resize(count + 3, 0);
                let requests = device.tensor(&requests);
                let births = device.tensor(&births);
                let scratch = device.tensor(&vec![u32::MAX; count * 2 + 256]);
                let output = device.tensor(&vec![u32::MAX; count * 3 + 1]);
                PendingCounting::launch(
                    &device,
                    device.count(count),
                    CubeDim::new_1d(workgroup),
                    RequestsInputLaunch {
                        requests: requests.buffer_arg(),
                        records: RecordCountBuffersLaunch {
                            births: births.buffer_arg(),
                            scratch: scratch.buffer_arg(),
                            scan,
                        },
                    },
                );
                let actual = PendingRecords::read(
                    &device,
                    RecordBuffers {
                        requests: &requests,
                        births: &births,
                        scratch: &scratch,
                    },
                    &output,
                )?;
                assert_eq!(actual.records, expected, "{workgroup} {scan:?} {count}");
                let minimum = match (&device.cube, count) {
                    (cubecl::Device::Metal(_), 4096..) => count / 64,
                    _ => 0,
                };
                assert_eq!(
                    actual.readback_bytes,
                    (1 + expected.len().max(minimum) * 3) as u64 * 4
                );
                let expanded = upload_requests(&device, &actual.records, count + 3);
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
