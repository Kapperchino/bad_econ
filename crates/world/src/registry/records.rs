use super::request::{KernelRequest, RequestWord};
#[cfg(any(test, feature = "testing"))]
use anyhow::Context;
use anyhow::Result;
use bad_econ_core::Device;
use bad_econ_core::model::prelude::*;
use bad_econ_core::{
    list::{List, Listed},
    operator::harvest,
    record,
    stream::{Placed, StreamStore},
};
use bad_econ_domain::demography::Sex;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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

#[record]
pub struct Petition {
    request: u32,
    birth: u32,
}

pub struct Petitions;

impl List for Petitions {
    type Row = Petition;
}

#[calculation]
pub fn requested(petitions: &Listed<Petitions>, actor: u32) -> KernelRequest {
    let mut request = 0u32;
    if petitions.holds(actor) {
        request = petitions.at(actor).request;
    }
    KernelRequest::load(request)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingRecord {
    pub actor: u32,
    pub request: RequestWord,
    pub birth: BirthCode,
}

impl PendingRecord {
    pub fn read(device: &Device, petitions: &StreamStore) -> Result<Vec<Self>> {
        Ok(harvest::<Petition>(device, petitions)?
            .into_iter()
            .map(|Placed { row, record }| Self {
                actor: row,
                request: RequestWord::from_bits(record.request),
                birth: BirthCode(record.birth),
            })
            .collect())
    }

    pub fn listed(device: &Device, records: &[Self], actors: usize) -> StreamStore {
        let petitions = records
            .iter()
            .map(|record| Placed {
                row: record.actor,
                record: PetitionHost {
                    request: record.request.bits(),
                    birth: record.birth.0,
                },
            })
            .collect::<Vec<_>>();
        StreamStore::placed::<Petition>(device, actors, &petitions)
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_records_return_from_the_gpu_in_actor_order() -> Result<()> {
        let device = bad_econ_core::testing::device(64)?;
        for actors in [1usize, 65, 4097] {
            let word = |actor: usize, period: usize| match actor % period {
                1 => actor as u32 % 2 + 1,
                _ => 0,
            };
            let requests = (0..actors)
                .map(|actor| RequestWord::from_bits(word(actor, 3)))
                .collect::<Vec<_>>();
            let births = (0..actors).map(|actor| word(actor, 7)).collect::<Vec<_>>();
            let pending = from_dense(&requests, &births)?;
            let petitions = PendingRecord::listed(&device, &pending, actors);
            assert_eq!(PendingRecord::read(&device, &petitions)?, pending);
        }
        Ok(())
    }
}
