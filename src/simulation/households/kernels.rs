use super::{
    DAY_MINUTES, HOUSEHOLD_SCALE, NORMAL_WORK_MINUTES, ObservationKind, Participation,
    RequestLayout, ResultLayout, ServiceLayout,
};
use crate::simulation::{
    pass::GpuPass,
    storage::{
        codes::{Code, code_word},
        layout::{HIGH_WORD, LOW_WORD},
        rows::{RecordView, RecordViewMut},
        words::*,
    },
    system::{Pipeline, gpu_passes},
};
use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
pub struct KernelDeficit {
    pub lower: u32,
    pub upper: u32,
}

#[derive(CubeType, Clone, Copy)]
struct Product96 {
    low: u32,
    middle: u32,
    high: u32,
}

#[cube]
impl Product96 {
    fn scale(value: Ticks, weight: u32) -> Product96 {
        let low = times32(value.extract(LOW_WORD), weight);
        let high = times32(value.extract(HIGH_WORD), weight);
        let middle = low.extract(HIGH_WORD) + high.extract(LOW_WORD);
        Product96 {
            low: low.extract(LOW_WORD),
            middle,
            high: high.extract(HIGH_WORD) + u32::cast_from(middle < low.extract(HIGH_WORD)),
        }
    }

    fn at_most(&self, right: &Product96) -> bool {
        self.high < right.high
            || (self.high == right.high && self.middle < right.middle)
            || (self.high == right.high && self.middle == right.middle && self.low <= right.low)
    }
}

#[cube]
impl KernelDeficit {
    pub fn measure(need: Ticks, delivered: Ticks, weight: u32) -> KernelDeficit {
        let mut lower = 0u32;
        let mut upper = 0u32;
        if !equal(need, zero()) {
            let numerator = Product96::scale(positive(need, delivered), weight);
            let mut high = weight + 1;
            for _ in 0..10u32 {
                let middle = (lower + high) / 2;
                let covered = Product96::scale(need, middle).at_most(&numerator);
                lower = select(covered, middle, lower);
                high = select(covered, high, middle);
            }
            let exact = numerator.at_most(&Product96::scale(need, lower));
            upper = lower + u32::cast_from(!exact);
        }
        KernelDeficit { lower, upper }
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct KernelCapacity {
    pub participation: Code<Participation>,
    pub capacity_minutes: u32,
    pub fatigue: u32,
    pub reserved_minutes: u32,
}

#[cube]
impl KernelCapacity {
    pub fn available_minutes(&self) -> u32 {
        let physical = self.capacity_minutes * (HOUSEHOLD_SCALE - self.fatigue) / HOUSEHOLD_SCALE;
        let clock = DAY_MINUTES - min(self.reserved_minutes, DAY_MINUTES);
        select(
            self.participation.is(Participation::Available),
            min(physical, clock),
            0,
        )
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct KernelFatigue {
    pub fatigue: u32,
    pub response: u32,
    pub exertion_minutes: u32,
    pub rest_minutes: u32,
}

#[cube]
impl KernelFatigue {
    pub fn next_fatigue(&self) -> u32 {
        let tired = self.fatigue * NORMAL_WORK_MINUTES + self.response * self.exertion_minutes;
        let rested = self.response * self.rest_minutes;
        min(
            (max(tired, rested) - rested) / NORMAL_WORK_MINUTES,
            HOUSEHOLD_SCALE,
        )
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct KernelObservation {
    pub kind: u32,
    pub value: Ticks,
}

#[cube]
impl KernelObservation {
    pub fn blend(&self, previous: Ticks, weight: u32, control: &[Atomic<u32>]) -> Ticks {
        if self.kind == code_word::<ObservationKind>(ObservationKind::Observed) {
            let baseline = minimum(previous, self.value);
            let difference = minus(maximum(previous, self.value), baseline);
            let selected_weight =
                select(lt(self.value, previous), HOUSEHOLD_SCALE - weight, weight);
            let delta = ratio(difference, selected_weight, HOUSEHOLD_SCALE);
            let increased = plus(baseline, delta.value);
            delta.faults.union(increased.faults).record(control);
            increased.value
        } else {
            previous
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct HouseholdInput {
    pub requests: Box<[u32]>,
    pub services: Box<[u32]>,
    pub output: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub count: u32,
}

pub(super) struct MeasureDeficits;
pub(super) struct EvaluateCapacity;
pub(super) struct UpdateFatigue;
pub(super) struct UpdateForecast;

pub(super) type HouseholdPolicy = Pipeline<
    HouseholdInput,
    gpu_passes![
        MeasureDeficits,
        EvaluateCapacity,
        UpdateFatigue,
        UpdateForecast,
    ],
>;

#[cube]
impl GpuPass<HouseholdInput> for MeasureDeficits {
    type Output = HouseholdInput;

    fn execute(mut input: HouseholdInput) -> HouseholdInput {
        let index = ABSOLUTE_POS;
        if index < input.count as usize {
            let request = RecordView::at(&input.requests, index * RequestLayout::WORDS);
            let mut result = RecordViewMut::at(&mut input.output, index * ResultLayout::WORDS);
            let mut lower = 0u32;
            let mut upper = 0u32;
            let start = request.number(RequestLayout::SERVICE_OFFSET);
            let end = start + request.number(RequestLayout::SERVICE_COUNT);
            for service in start..end {
                let record =
                    RecordView::at(&input.services, service as usize * ServiceLayout::WORDS);
                let deficit = KernelDeficit::measure(
                    record.amount(ServiceLayout::NEED),
                    record.amount(ServiceLayout::DELIVERED),
                    record.number(ServiceLayout::WEIGHT),
                );
                lower += deficit.lower;
                upper += deficit.upper;
            }
            result.set_number(ResultLayout::DEFICIT_LOWER, lower);
            result.set_number(ResultLayout::DEFICIT_UPPER, upper);
        }
        input
    }
}

#[cube]
impl GpuPass<HouseholdInput> for EvaluateCapacity {
    type Output = HouseholdInput;

    fn execute(mut input: HouseholdInput) -> HouseholdInput {
        let index = ABSOLUTE_POS;
        if index < input.count as usize {
            let request = RecordView::at(&input.requests, index * RequestLayout::WORDS);
            let capacity = KernelCapacity {
                participation: Code::load(request.number(RequestLayout::PARTICIPATION)),
                capacity_minutes: request.number(RequestLayout::CAPACITY),
                fatigue: request.number(RequestLayout::FATIGUE),
                reserved_minutes: request.number(RequestLayout::RESERVED),
            };
            RecordViewMut::at(&mut input.output, index * ResultLayout::WORDS)
                .set_number(ResultLayout::AVAILABLE, capacity.available_minutes());
        }
        input
    }
}

#[cube]
impl GpuPass<HouseholdInput> for UpdateFatigue {
    type Output = HouseholdInput;

    fn execute(mut input: HouseholdInput) -> HouseholdInput {
        let index = ABSOLUTE_POS;
        if index < input.count as usize {
            let request = RecordView::at(&input.requests, index * RequestLayout::WORDS);
            let fatigue = KernelFatigue {
                fatigue: request.number(RequestLayout::FATIGUE),
                response: request.number(RequestLayout::FATIGUE_RESPONSE),
                exertion_minutes: request.number(RequestLayout::EXERTION),
                rest_minutes: request.number(RequestLayout::REST),
            };
            RecordViewMut::at(&mut input.output, index * ResultLayout::WORDS)
                .set_number(ResultLayout::FATIGUE, fatigue.next_fatigue());
        }
        input
    }
}

#[cube]
impl GpuPass<HouseholdInput> for UpdateForecast {
    type Output = ();

    fn execute(mut input: HouseholdInput) {
        let index = ABSOLUTE_POS;
        if index < input.count as usize {
            let request = RecordView::at(&input.requests, index * RequestLayout::WORDS);
            let observation = KernelObservation {
                kind: request.number(RequestLayout::OBSERVATION),
                value: request.amount(RequestLayout::SIGNAL),
            };
            let forecast = observation.blend(
                request.amount(RequestLayout::FORECAST),
                request.number(RequestLayout::WEIGHT),
                &input.control,
            );
            RecordViewMut::at(&mut input.output, index * ResultLayout::WORDS)
                .set_amount(ResultLayout::FORECAST, forecast);
        }
    }
}
