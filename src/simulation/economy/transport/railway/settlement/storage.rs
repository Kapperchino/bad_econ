use super::*;
use crate::domain::railway::{FREIGHT_CLAIM_SORT_WORDS, freight_share_chunks, freight_share_words};
use crate::simulation::gpu::tensor::word_slice;
use crate::simulation::storage::layout::TICK_WORDS;

const CLAIM_RECORD_WORDS: usize = FREIGHT_CLAIM_WORDS + FREIGHT_CLAIM_SORT_WORDS;

#[derive(Clone, Copy)]
pub enum ClaimStorage {
    Unallocated,
    Allocated,
}

impl ClaimStorage {
    pub fn new(config: &Configuration) -> Self {
        match config.railway.freight.claim_capacity {
            0 => Self::Unallocated,
            _ => Self::Allocated,
        }
    }

    pub fn executions(self) -> &'static [Execution] {
        match self {
            Self::Unallocated => &[Execution::Buffered(Wave::Initial)],
            Self::Allocated => &[
                Execution::Buffered(Wave::Initial),
                Execution::Buffered(Wave::Retry),
            ],
        }
    }

    pub fn stages(self, fusion: DispatchFusion) -> &'static [Stage] {
        match (self, fusion) {
            (Self::Unallocated, _) => &[Stage::AdmitClaims],
            (Self::Allocated, DispatchFusion::Deferred) => &[
                Stage::AdmitClaims,
                Stage::EmitClaims,
                Stage::SortClaims,
                Stage::Resolve,
            ],
            (Self::Allocated, DispatchFusion::Fused) => {
                &[Stage::EmitClaims, Stage::SortClaims, Stage::Resolve]
            }
        }
    }

    pub fn booking_stages(fusion: DispatchFusion) -> &'static [Stage] {
        match fusion {
            DispatchFusion::Deferred => &[
                Stage::Initialize,
                Stage::Queue,
                Stage::Propose,
                Stage::CountClaims,
            ],
            DispatchFusion::Fused => &[Stage::Initialize, Stage::Propose, Stage::CountClaims],
        }
    }

    pub fn retry_stages(fusion: DispatchFusion) -> &'static [Stage] {
        match fusion {
            DispatchFusion::Deferred => &[Stage::Queue, Stage::Propose, Stage::CountClaims],
            DispatchFusion::Fused => &[Stage::Propose, Stage::CountClaims],
        }
    }
}

pub struct Buffers {
    pub(super) sorting: claims::SortMethod,
    pub(super) resources: CubeTensor,
    pub(super) accounts: CubeTensor,
    pub(super) bookings: CubeTensor,
    pub(super) queue: CubeTensor,
    pub(super) claims: CubeTensor,
    pub(super) claim_capacity: usize,
    pub(super) progress: CubeTensor,
    pub(super) dispatches: CubeTensor,
    pub(super) ledger: CubeTensor,
    pub(super) share_chunks: usize,
}

impl Buffers {
    fn claim_words(capacity: usize, resources: usize) -> usize {
        capacity * CLAIM_RECORD_WORDS + resources + 1
    }

    fn queue_words(actors: usize, keys: usize) -> usize {
        actors * FREIGHT_QUEUE_WORDS + freight_share_words(keys)
    }

    fn ledger(device: &Device, actors: usize, regions: usize) -> CubeTensor {
        let sellers = actors;
        let carriers = actors;
        let claim_groups = (sellers + carriers + regions)
            .div_ceil(device.workgroup as usize)
            .max(1);
        device.tensor(&vec![0; LEDGER_CLAIM_TALLIES + claim_groups * TICK_WORDS])
    }

    pub(super) fn admission_terms(&self, device: &Device) -> AdmissionTermsLaunch {
        AdmissionTermsLaunch {
            capacity: self.claim_capacity as u32,
            tile: self.sorting.tile() as u32,
            workgroup: device.workgroup,
        }
    }

    pub(super) fn share_start(&self) -> usize {
        self.accounts.meta.num_elements() / ACCOUNT_WORDS * FREIGHT_QUEUE_WORDS
    }

    #[cfg(test)]
    pub(in crate::simulation) fn buffers(&self) -> [&CubeTensor; 7] {
        [
            &self.resources,
            &self.accounts,
            &self.bookings,
            &self.queue,
            &self.claims,
            &self.progress,
            &self.dispatches,
        ]
    }

    pub fn new(device: &Device, actors: usize, regions: usize, companies: usize) -> Self {
        let actors = match actors {
            0 => 0,
            _ => crate::simulation::registry::entries::state_capacity(actors),
        };
        let claim_capacity = 0;
        let ledger = Self::ledger(device, actors, regions);
        Self {
            sorting: claims::SortMethod::Block2048.for_device(device),
            resources: device.empty((actors + regions) * RESOURCE_WORDS),
            accounts: device.empty(actors * ACCOUNT_WORDS),
            bookings: device.empty(actors * FREIGHT_BOOKING_WORDS),
            queue: device.empty(Self::queue_words(actors, regions + companies)),
            claims: device.empty(Self::claim_words(claim_capacity, actors + regions)),
            claim_capacity,
            progress: word_slice(&ledger, 0, FREIGHT_PROGRESS_WORDS),
            dispatches: word_slice(&ledger, FREIGHT_PROGRESS_WORDS, FREIGHT_DISPATCH_WORDS),
            ledger,
            share_chunks: freight_share_chunks(regions + companies),
        }
    }

    fn capacity(&self, actors: usize, regions: usize) -> BufferCapacity {
        let capacity = self.accounts.meta.num_elements() / ACCOUNT_WORDS;
        let resources = (actors + regions) * RESOURCE_WORDS <= self.resources.meta.num_elements();
        match actors <= capacity && resources {
            true => BufferCapacity::Sufficient { actors: capacity },
            false => BufferCapacity::Exceeded,
        }
    }

    pub fn updated(
        &self,
        device: &Device,
        actors: usize,
        regions: usize,
        companies: usize,
    ) -> Self {
        match self.capacity(actors, regions) {
            BufferCapacity::Sufficient { actors: capacity } => {
                let required_claim_words = Self::claim_words(self.claim_capacity, actors + regions);
                let claims = retained(&self.claims, required_claim_words).unwrap_or_else(|| {
                    device.empty(Self::claim_words(self.claim_capacity, capacity + regions))
                });
                Self {
                    sorting: self.sorting,
                    resources: self.resources.clone(),
                    accounts: self.accounts.clone(),
                    bookings: self.bookings.clone(),
                    queue: retained(
                        &self.queue,
                        Self::queue_words(capacity, regions + companies),
                    )
                    .unwrap_or_else(|| {
                        device.empty(Self::queue_words(capacity, regions + companies))
                    }),
                    claims,
                    claim_capacity: self.claim_capacity,
                    progress: self.progress.clone(),
                    dispatches: self.dispatches.clone(),
                    ledger: self.ledger.clone(),
                    share_chunks: freight_share_chunks(regions + companies),
                }
            }
            BufferCapacity::Exceeded => {
                let mut updated = Self::new(device, actors, regions, companies);
                updated.sorting = self.sorting;
                if self.claim_capacity > updated.claim_capacity {
                    updated.claim_capacity = self.claim_capacity;
                    updated.claims =
                        device.empty(Self::claim_words(self.claim_capacity, actors + regions));
                }
                updated
            }
        }
    }
}

enum BufferCapacity {
    Sufficient { actors: usize },
    Exceeded,
}

#[derive(Clone, Copy)]
struct ClaimCount(u64);

impl ClaimCount {
    fn new(words: &[u32]) -> Self {
        Self(u64::from(words[0]) | (u64::from(words[1]) << 32))
    }

    fn replayable(self, faults: FaultFlags) -> Option<u64> {
        (self.0 > 0 && faults.is_empty()).then_some(self.0)
    }
}

enum ClaimReservation {
    Unneeded,
    Records(u64),
}

impl ClaimReservation {
    fn active_market(device: &Device, config: &Configuration) -> anyhow::Result<Self> {
        let records = u64::from(config.actors) / 8;
        let crowded = records > config.railway.freight.sorting.tile() as u64;
        match (crowded, ClaimStorage::new(config)) {
            (true, ClaimStorage::Unallocated) => {
                ClaimAllocation::new(records, config).map(|allocation| {
                    match device.has_room(allocation.bytes()) {
                        true => Self::Records(records),
                        false => Self::Unneeded,
                    }
                })
            }
            _ => Ok(Self::Unneeded),
        }
    }

    fn replay(device: &Device, config: &Configuration, count: u64) -> Self {
        let reserve = config.railway.freight.sorting.tile() as u64;
        Self::Records(match ClaimAllocation::new(reserve, config) {
            Ok(allocation)
                if (1..reserve).contains(&count) && device.has_room(allocation.bytes()) =>
            {
                reserve
            }
            _ => count,
        })
    }

    fn reserve(self, device: &Device, config: &mut Configuration) -> anyhow::Result<()> {
        match self {
            Self::Unneeded => Ok(()),
            Self::Records(records) => claim_work(device, config, records).map(|_| ()),
        }
    }
}

pub enum ClaimWork {
    Empty,
    Ready,
}

pub struct ClaimPreparation {
    pub claims: ClaimWork,
    pub searches: u32,
}

pub(super) struct ClaimAllocation {
    capacity: usize,
    words: usize,
}

impl ClaimAllocation {
    pub(super) fn new(count: u64, config: &Configuration) -> anyhow::Result<Self> {
        use anyhow::Context;
        let resources = (config.actors + config.railway.topology.region_count) as usize;
        let capacity = usize::try_from(count)?
            .checked_next_power_of_two()
            .context("too many freight claims")?;
        let words = capacity
            .checked_mul(CLAIM_RECORD_WORDS)
            .and_then(|words| words.checked_add(resources + 1))
            .context("freight claim storage overflow")?;
        u32::try_from(words).context("freight claims exceed GPU indexing capacity")?;
        Ok(Self { capacity, words })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.words as u64 * size_of::<u32>() as u64
    }
}

pub(super) fn claim_work(
    device: &Device,
    config: &mut Configuration,
    count: u64,
) -> anyhow::Result<ClaimWork> {
    if count > config.railway.freight.claim_capacity as u64 {
        let allocation = ClaimAllocation::new(count, config)?;
        device.admit("freight claims", allocation.bytes())?;
        let buffers = &mut config.railway.freight;
        buffers.claims = device.empty(allocation.words);
        buffers.claim_capacity = allocation.capacity;
    }
    Ok(match count {
        0 => ClaimWork::Empty,
        _ => ClaimWork::Ready,
    })
}

pub fn reserve_active_market(device: &Device, config: &mut Configuration) -> anyhow::Result<()> {
    ClaimReservation::active_market(device, config)?.reserve(device, config)
}

pub fn reserve_claims_for_replay(
    device: &Device,
    config: &mut Configuration,
    count: u64,
) -> anyhow::Result<()> {
    ClaimReservation::replay(device, config, count).reserve(device, config)
}

pub fn reserve_market_claims(
    device: &Device,
    config: &mut Configuration,
    control: &CubeTensor,
) -> anyhow::Result<()> {
    let [claims, faults] = device.read_ranges([
        (&config.railway.freight.progress, CLAIM_COUNT, 2),
        (
            control,
            crate::simulation::storage::flags::FAULT_WORD,
            crate::simulation::storage::flags::FAULT_KINDS,
        ),
    ])?;
    ClaimCount::new(&claims)
        .replayable(FaultFlags::gather(&faults)?)
        .map_or(Ok(()), |count| {
            reserve_claims_for_replay(device, config, count)
        })
}

pub struct WaveBookings {
    pub initial: u32,
    pub retry: u32,
    pub faults: FaultFlags,
}

impl WaveBookings {
    pub fn read(
        device: &Device,
        config: &Configuration,
        control: &CubeTensor,
    ) -> anyhow::Result<Self> {
        let [bookings, faults] = device.read_ranges([
            (
                &config.railway.freight.progress,
                Wave::Initial.progress(),
                2,
            ),
            (
                control,
                crate::simulation::storage::flags::FAULT_WORD,
                crate::simulation::storage::flags::FAULT_KINDS,
            ),
        ])?;
        Ok(Self {
            initial: bookings[0],
            retry: bookings[1],
            faults: FaultFlags::gather(&faults)?,
        })
    }
}

pub fn prepare_market_claims(
    device: &Device,
    config: &mut Configuration,
    control: &CubeTensor,
) -> anyhow::Result<ClaimPreparation> {
    let [claims, faults, searches] = device.read_ranges([
        (&config.railway.freight.progress, CLAIM_COUNT, 2),
        (
            control,
            crate::simulation::storage::flags::FAULT_WORD,
            crate::simulation::storage::flags::FAULT_KINDS,
        ),
        (control, orders::SEARCHES_WORD, 1),
    ])?;
    let ClaimCount(count) = ClaimCount::new(&claims);
    FaultFlags::gather(&faults)?.into_result()?;
    Ok(ClaimPreparation {
        claims: claim_work(device, config, count)?,
        searches: searches[0],
    })
}

#[cfg(test)]
pub fn prepare_claims(device: &Device, config: &mut Configuration) -> anyhow::Result<ClaimWork> {
    let ClaimCount(count) =
        ClaimCount::new(&device.read_range(&config.railway.freight.progress, CLAIM_COUNT, 2)?);
    claim_work(device, config, count)
}
