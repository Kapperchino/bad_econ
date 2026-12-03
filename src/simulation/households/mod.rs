mod kernels;
use super::{
    Device,
    storage::{flags::FaultFlags, rows::word_layout},
    system::{AsBufferArg, System},
};
use crate::domain::codes::{WordCode, word_codes};
use crate::ledger::TickLayout;
use anyhow::{Context, Result, anyhow};
pub use kernels::{KernelCapacity, KernelDeficit, KernelFatigue, KernelObservation};
use serde::{Deserialize, Serialize};

pub const HOUSEHOLD_SCALE: u32 = 1000;
pub const DAY_MINUTES: u32 = 1440;
pub const NORMAL_WORK_MINUTES: u32 = 480;

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Participation {
    Unavailable = 0,
    Available = 1,
}
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Observation {
    Missing,
    Observed(u64),
}

impl Observation {
    fn kind(self) -> ObservationKind {
        match self {
            Self::Missing => ObservationKind::Missing,
            Self::Observed(_) => ObservationKind::Observed,
        }
    }

    fn signal(self) -> u64 {
        match self {
            Self::Missing => 0,
            Self::Observed(signal) => signal,
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationKind {
    Missing = 0,
    Observed = 1,
}
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliveredService {
    pub need: u64,
    pub delivered: u64,
    pub weight: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HouseholdObservation {
    pub services: Vec<DeliveredService>,
    pub participation: Participation,
    pub capacity_minutes: u32,
    pub fatigue: u32,
    pub reserved_minutes: u32,
    pub fatigue_response: u32,
    pub exertion_minutes: u32,
    pub rest_minutes: u32,
    pub prior_forecast: u64,
    pub observation: Observation,
    pub observation_weight: u32,
}

word_layout!(
    struct RequestLayout {
        forecast: TickLayout => FORECAST,
        signal: TickLayout => SIGNAL,
        service_offset: u32 => SERVICE_OFFSET,
        service_count: u32 => SERVICE_COUNT,
        participation: u32 => PARTICIPATION,
        capacity: u32 => CAPACITY,
        fatigue: u32 => FATIGUE,
        reserved: u32 => RESERVED,
        fatigue_response: u32 => FATIGUE_RESPONSE,
        exertion: u32 => EXERTION,
        rest: u32 => REST,
        observation: u32 => OBSERVATION,
        weight: u32 => WEIGHT,
    }
);

impl RequestLayout {
    fn new(request: &HouseholdObservation, service_offset: u32) -> Result<Self> {
        let fractions = [
            request.fatigue,
            request.fatigue_response,
            request.observation_weight,
        ];
        let weights: u64 = request
            .services
            .iter()
            .filter(|service| service.need > 0)
            .map(|service| u64::from(service.weight))
            .sum();
        let admitted = fractions
            .into_iter()
            .all(|fraction| fraction <= HOUSEHOLD_SCALE)
            && request.services.len() <= u32::MAX as usize
            && weights <= u64::from(HOUSEHOLD_SCALE)
            && request.capacity_minutes <= DAY_MINUTES
            && request.exertion_minutes <= DAY_MINUTES
            && request.rest_minutes <= request.reserved_minutes.min(DAY_MINUTES);
        match admitted {
            false => Err(anyhow!(
                "household observations exceed time, fraction, or active service-weight bounds"
            )),
            true => Ok(Self {
                forecast: request.prior_forecast.into(),
                signal: request.observation.signal().into(),
                service_offset,
                service_count: request.services.len() as u32,
                participation: request.participation.word(),
                capacity: request.capacity_minutes,
                fatigue: request.fatigue,
                reserved: request.reserved_minutes,
                fatigue_response: request.fatigue_response,
                exertion: request.exertion_minutes,
                rest: request.rest_minutes,
                observation: request.observation.kind().word(),
                weight: request.observation_weight,
            }),
        }
    }
}

word_layout!(
    struct ServiceLayout {
        need: TickLayout => NEED,
        delivered: TickLayout => DELIVERED,
        weight: u32 => WEIGHT,
    }
);

impl From<&DeliveredService> for ServiceLayout {
    fn from(service: &DeliveredService) -> Self {
        Self {
            need: service.need.into(),
            delivered: service.delivered.into(),
            weight: service.weight,
        }
    }
}

word_layout!(
    struct ResultLayout {
        forecast: TickLayout => FORECAST,
        deficit_lower: u32 => DEFICIT_LOWER,
        deficit_upper: u32 => DEFICIT_UPPER,
        available: u32 => AVAILABLE,
        fatigue: u32 => FATIGUE,
    }
);

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HouseholdPolicyResult {
    pub deficit_lower: u32,
    pub deficit_upper: u32,
    pub available_minutes: u32,
    pub fatigue: u32,
    pub forecast: u64,
}

impl From<&ResultLayout> for HouseholdPolicyResult {
    fn from(result: &ResultLayout) -> Self {
        Self {
            deficit_lower: result.deficit_lower,
            deficit_upper: result.deficit_upper,
            available_minutes: result.available,
            fatigue: result.fatigue,
            forecast: result.forecast.into(),
        }
    }
}

struct EncodedObservations {
    requests: Vec<RequestLayout>,
    services: Vec<ServiceLayout>,
}

impl EncodedObservations {
    fn new(observations: &[HouseholdObservation]) -> Result<Self> {
        let encoded = observations.iter().try_fold(
            Self {
                requests: Vec::with_capacity(observations.len()),
                services: Vec::new(),
            },
            |mut encoded, observation| {
                let offset = u32::try_from(encoded.services.len())?;
                encoded
                    .requests
                    .push(RequestLayout::new(observation, offset)?);
                encoded
                    .services
                    .extend(observation.services.iter().map(ServiceLayout::from));
                anyhow::Ok(encoded)
            },
        )?;
        u32::try_from(encoded.services.len())
            .map(|_| encoded)
            .context("household services exceed the service index range")
    }
}

pub fn evaluate(
    device: &Device,
    requests: &[HouseholdObservation],
) -> Result<Vec<HouseholdPolicyResult>> {
    let encoded = EncodedObservations::new(requests)?;
    let count = u32::try_from(requests.len())?;
    let input = device.record_tensor(&encoded.requests);
    let services = device.record_tensor(&encoded.services);
    let output = device.empty(requests.len().max(1) * ResultLayout::WORDS);
    let control = device.tensor(&[0; 4]);
    kernels::HouseholdPolicy::launch_elements(
        device,
        count as usize,
        kernels::HouseholdInputLaunch {
            requests: input.buffer_arg(),
            services: services.buffer_arg(),
            output: output.buffer_arg(),
            control: control.buffer_arg(),
            count,
        },
    );
    FaultFlags::read(&device.read(&control)?)?.into_result()?;
    let output = device.read_range(&output, 0, requests.len() * ResultLayout::WORDS)?;
    Ok(bytemuck::cast_slice::<u32, ResultLayout>(&output)
        .iter()
        .map(HouseholdPolicyResult::from)
        .collect())
}
