use super::layout::SummaryLayout;
use super::rows::word_layout;
use super::words::{Ticks, equal, lt};
use crate::domain::{Good, Market};
use crate::ledger::{AuthorizationFlags, Decision, TickLayout};
use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use enumflags2::BitFlags;
use std::mem::offset_of;

pub const CONTROL_WORDS: usize = size_of::<ControlLayout>() / size_of::<u32>();
pub const PROGRESS_WORD: usize = offset_of!(ControlLayout, progress) / size_of::<u32>();
pub const FAULT_WORD: usize = offset_of!(ControlLayout, faults) / size_of::<u32>();
pub const COMPLETED_WORD: usize = offset_of!(ControlLayout, completed) / size_of::<u32>();
pub const PHASE_DATA_WORD: usize = offset_of!(ControlLayout, phase_data) / size_of::<u32>();
pub const DEPENDENCY_FLAGS_WORD: usize = PHASE_DATA_WORD;
pub const CONSTRUCTED_EVENTS_WORD: usize = PHASE_DATA_WORD;

word_layout!(
    pub(in crate::simulation) struct MarketControlLayout {
        scheduler: ControlLayout => SCHEDULER,
        latch: u32 => LATCH,
        range_slots: u32 => RANGE_SLOTS,
        searches: u32 => SEARCHES,
        preparation_actors: u32 => PREPARATION_ACTORS,
        wide_orders: u32 => WIDE_ORDERS,
        claim_capacity: TickLayout => CLAIM_CAPACITY,
        minimum_quote: u32 => MINIMUM_QUOTE,
        grain_firms: u32 => GRAIN_FIRMS,
        unmatched: u32 => UNMATCHED,
        bread_filled: u32 => BREAD_FILLED,
    }
);
pub(in crate::simulation) const LATCH_WORD: usize = MarketControlLayout::LATCH;
pub(in crate::simulation) const RANGE_SLOTS_WORD: usize = MarketControlLayout::RANGE_SLOTS;
pub(in crate::simulation) const SEARCHES_WORD: usize = MarketControlLayout::SEARCHES;
pub(in crate::simulation) const PREPARATION_ACTORS_WORD: usize =
    MarketControlLayout::PREPARATION_ACTORS;
pub(in crate::simulation) const WIDE_ORDERS_WORD: usize = MarketControlLayout::WIDE_ORDERS;
pub(in crate::simulation) const INPUT_RAIL_WORD: usize = WIDE_ORDERS_WORD;
pub(in crate::simulation) const CLAIM_CAPACITY_LOW_WORD: usize =
    MarketControlLayout::CLAIM_CAPACITY + TickLayout::LOW;
pub(in crate::simulation) const CLAIM_CAPACITY_HIGH_WORD: usize =
    MarketControlLayout::CLAIM_CAPACITY + TickLayout::HIGH;
pub(in crate::simulation) const MINIMUM_QUOTE_WORD: usize = MarketControlLayout::MINIMUM_QUOTE;
pub(in crate::simulation) const GRAIN_FIRMS_WORD: usize = MarketControlLayout::GRAIN_FIRMS;
pub(in crate::simulation) const UNMATCHED_WORD: usize = MarketControlLayout::UNMATCHED;
pub(in crate::simulation) const BREAD_INDEX_WORD: usize = UNMATCHED_WORD;
pub(in crate::simulation) const BREAD_FILLED_WORD: usize = MarketControlLayout::BREAD_FILLED;
const _: () = assert!(
    MarketControlLayout::SCHEDULER == 0
        && LATCH_WORD == CONTROL_WORDS
        && MarketControlLayout::WORDS <= SummaryLayout::WEALTH_START + SummaryLayout::WEALTH_BINS
);

word_layout!(
    pub(in crate::simulation) struct FeedbackHeader {
        events: u32 => EVENTS,
        faults: u32 => FAULTS,
        source: u32 => SOURCE,
        latched_faults: u32 => LATCHED_FAULTS,
    }
);
pub(in crate::simulation) const FEEDBACK_EVENTS_WORD: usize = FeedbackHeader::EVENTS;
pub(in crate::simulation) const FEEDBACK_SOURCE_WORD: usize = FeedbackHeader::SOURCE;
pub(in crate::simulation) const FEEDBACK_LATCHED_FAULTS_WORD: usize =
    FeedbackHeader::LATCHED_FAULTS;
const _: () =
    assert!(FeedbackHeader::FAULTS == FAULT_WORD && FeedbackHeader::WORDS == CONTROL_WORDS);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct ControlLayout {
    pub progress: u32,
    pub faults: u32,
    pub completed: u32,
    pub phase_data: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputMarket {
    Grain,
    Flour,
    Construction,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConsumerMarket {
    Fuel,
    Luxury,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MarketFlag {
    Labor,
    Input(InputMarket),
    Consumer(ConsumerMarket),
    Household,
    Payroll,
    Distribution,
}
impl From<Market> for MarketFlag {
    fn from(market: Market) -> Self {
        match market {
            Market::Labor => Self::Labor,
            Market::Input(Good::Grain) => Self::Input(InputMarket::Grain),
            Market::Input(Good::Flour) => Self::Input(InputMarket::Flour),
            Market::Input(Good::Construction) => Self::Input(InputMarket::Construction),
            Market::Input(_) => Self::Input(InputMarket::Other),
            Market::Consumer(Good::Coal | Good::Wood) => Self::Consumer(ConsumerMarket::Fuel),
            Market::Consumer(Good::LuxuryClothes | Good::LuxuryFurniture) => {
                Self::Consumer(ConsumerMarket::Luxury)
            }
            Market::Consumer(_) => Self::Consumer(ConsumerMarket::Other),
            Market::Household => Self::Household,
            Market::Payroll => Self::Payroll,
            Market::Distribution => Self::Distribution,
        }
    }
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct FaultFlags: u32 {
        const ARITHMETIC_OVERFLOW = 1 << 0;
        const INVALID_COORDINATE = 1 << 1;
        const TRANSIT_UNDERFLOW = 1 << 2;
        const TRANSIT_MISMATCH = 1 << 3;
        const UNSETTLED_COMMITMENTS = 1 << 4;
        const DEMAND_OVERFLOW = 1 << 5;
        const PAYROLL_MISMATCH = 1 << 6;
        const RESEARCH_MISMATCH = 1 << 7;
        const PROPERTY_CAPACITY = 1 << 8;
        const CLAIM_CAPACITY = 1 << 9;
        const STAPLE_OBSERVATION_CAPACITY = 1 << 10;
    }
}
impl FaultFlags {
    pub fn new(bits: u32) -> Result<Self> {
        Self::from_bits(bits).with_context(|| format!("unknown compute fault bits: {bits:#x}"))
    }
    pub fn read(words: &[u32]) -> Result<Self> {
        Self::new(
            *words
                .get(FAULT_WORD)
                .context("missing compute fault word")?,
        )
    }
    pub fn into_result(self) -> Result<()> {
        match self.is_empty() {
            true => Ok(()),
            false => Err(anyhow!("compute fault: {self:?}")),
        }
    }
}

#[enumflags2::bitflags]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DependencyFlag {
    MultiplePredecessors,
    MultipleSuccessors,
}

#[derive(Debug, PartialEq, Eq)]
pub enum DependencyShape {
    Chains,
    Frontiers,
}

#[derive(Debug)]
pub struct SchedulerControl {
    pub progress: usize,
    pub faults: FaultFlags,
    pub completed: usize,
    pub dependencies: BitFlags<DependencyFlag>,
}
impl TryFrom<ControlLayout> for SchedulerControl {
    type Error = anyhow::Error;

    fn try_from(record: ControlLayout) -> Result<Self> {
        Ok(Self {
            progress: record.progress as usize,
            faults: FaultFlags::new(record.faults)?,
            completed: record.completed as usize,
            dependencies: BitFlags::from_bits(record.phase_data)
                .context("unknown dependency flags")?,
        })
    }
}

impl SchedulerControl {
    pub fn shape(&self) -> DependencyShape {
        match self.dependencies.is_empty() {
            true => DependencyShape::Chains,
            false => DependencyShape::Frontiers,
        }
    }
}

#[enumflags2::bitflags]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventStatus {
    Inactive,
    Pending,
    Accepted,
    Rejected,
    Faulted,
}
impl TryFrom<u32> for EventStatus {
    type Error = anyhow::Error;
    fn try_from(word: u32) -> Result<Self> {
        let flags = BitFlags::<Self>::from_bits(word).context("unknown event status bits")?;
        match flags.len() {
            1 => flags.iter().next().context("missing event status"),
            _ => Err(anyhow!("expected exactly one event status: {flags:?}")),
        }
    }
}
impl EventStatus {
    pub fn decision(self) -> Result<Option<Decision>> {
        match self {
            Self::Inactive => Ok(None),
            Self::Accepted => Ok(Some(Decision::Accepted)),
            Self::Rejected => Ok(Some(Decision::Rejected)),
            Self::Pending | Self::Faulted => Err(anyhow!("unfinished event: {self:?}")),
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct KernelEventStatus {
    bits: u32,
}
#[cube]
impl KernelEventStatus {
    pub fn new(#[comptime] status: EventStatus) -> KernelEventStatus {
        KernelEventStatus {
            bits: comptime!(BitFlags::from_flag(status).bits()),
        }
    }
    pub fn load(statuses: &mut [u32], index: u32) -> KernelEventStatus {
        KernelEventStatus {
            bits: statuses[index as usize],
        }
    }
    pub fn store(&self, statuses: &mut [u32], index: u32) {
        statuses[index as usize] = self.bits;
    }
    pub fn contains(&self, #[comptime] status: EventStatus) -> bool {
        self.bits & comptime!(BitFlags::from_flag(status).bits()) != 0
    }
    pub fn set(&mut self, #[comptime] status: EventStatus) {
        self.bits = comptime!(BitFlags::from_flag(status).bits());
    }
    pub fn replace(&mut self, status: KernelEventStatus) {
        self.bits = status.bits;
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct KernelFaults {
    bits: u32,
}
#[cube]
impl KernelFaults {
    pub fn none() -> KernelFaults {
        KernelFaults {
            bits: comptime!(FaultFlags::empty().bits()),
        }
    }
    pub fn new(#[comptime] flags: FaultFlags) -> KernelFaults {
        KernelFaults {
            bits: comptime!(flags.bits()),
        }
    }
    pub fn union(&self, other: KernelFaults) -> KernelFaults {
        KernelFaults {
            bits: self.bits | other.bits,
        }
    }
    pub fn insert(&mut self, other: KernelFaults) {
        self.bits |= other.bits;
    }
    pub fn is_empty(&self) -> bool {
        self.bits == 0
    }
    pub fn bits(&self) -> u32 {
        self.bits
    }
    pub fn record(&self, control: &[Atomic<u32>]) {
        if !self.is_empty() {
            control[FAULT_WORD].fetch_or(self.bits());
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct KernelAuthorization {
    bits: u32,
}
#[cube]
impl KernelAuthorization {
    pub fn new(#[comptime] flags: AuthorizationFlags) -> KernelAuthorization {
        KernelAuthorization {
            bits: comptime!(flags.bits()),
        }
    }
    pub fn load(bits: u32) -> KernelAuthorization {
        KernelAuthorization { bits }
    }
    pub fn bits(&self) -> u32 {
        self.bits
    }
    pub fn permits(&self, balance: Ticks, guard: Ticks) -> bool {
        let known = self.bits & comptime!(!AuthorizationFlags::all().bits()) == 0;
        let exact = self.bits & comptime!(AuthorizationFlags::EQUAL.bits()) != 0;
        let minimum = self.bits & comptime!(AuthorizationFlags::AT_LEAST.bits()) != 0;
        known && (!exact || equal(balance, guard)) && (!minimum || !lt(balance, guard))
    }
}

#[cube]
pub fn record_dependency(control: &[Atomic<u32>], #[comptime] flag: DependencyFlag) {
    control[DEPENDENCY_FLAGS_WORD].fetch_or(comptime!(BitFlags::from_flag(flag).bits()));
}

#[cube]
impl KernelEventStatus {
    pub fn decide(valid: bool, faults: KernelFaults, control: &[Atomic<u32>]) -> KernelEventStatus {
        let mut status = KernelEventStatus::new(comptime!(EventStatus::Rejected));
        if valid {
            status.set(comptime!(EventStatus::Accepted));
        }
        if !faults.is_empty() {
            faults.record(control);
            status.set(comptime!(EventStatus::Faulted));
        }
        status
    }

    pub fn decide_after(
        prior: &KernelEventStatus,
        valid: bool,
        faults: KernelFaults,
        control: &[Atomic<u32>],
    ) -> KernelEventStatus {
        let mut status = KernelEventStatus::new(comptime!(EventStatus::Rejected));
        if valid {
            status.set(comptime!(EventStatus::Accepted));
        }
        if !faults.is_empty() || prior.contains(comptime!(EventStatus::Faulted)) {
            faults.record(control);
            status.set(comptime!(EventStatus::Faulted));
        }
        status
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::{
        Device,
        gpu::{control::ControlBuffer, device::TEST_WORKGROUP},
        system::{AsBufferArg, Kernel, LaunchShape, System},
    };

    #[derive(CubeType, CubeLaunch)]
    struct FlagInput {
        control: Box<[Atomic<u32>]>,
    }

    struct ConcurrentFlags;

    #[cube]
    impl Kernel for ConcurrentFlags {
        type Input = FlagInput;

        fn execute(input: FlagInput) {
            let control: &[Atomic<u32>] = &input.control;
            let id = ABSOLUTE_POS as u32;
            match id % 10 {
                0 => KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control),
                1 => KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)).record(control),
                2 => KernelFaults::new(comptime!(FaultFlags::TRANSIT_UNDERFLOW)).record(control),
                3 => KernelFaults::new(comptime!(FaultFlags::TRANSIT_MISMATCH)).record(control),
                4 => {
                    KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control)
                }
                5 => KernelFaults::new(comptime!(FaultFlags::DEMAND_OVERFLOW)).record(control),
                6 => KernelFaults::new(comptime!(FaultFlags::PAYROLL_MISMATCH)).record(control),
                7 => KernelFaults::new(comptime!(FaultFlags::RESEARCH_MISMATCH)).record(control),
                8 => KernelFaults::new(comptime!(FaultFlags::PROPERTY_CAPACITY)).record(control),
                _ => KernelFaults::new(comptime!(FaultFlags::CLAIM_CAPACITY)).record(control),
            }
            match id % 2 {
                0 => {
                    record_dependency(control, comptime!(DependencyFlag::MultiplePredecessors));
                }
                _ => {
                    record_dependency(control, comptime!(DependencyFlag::MultipleSuccessors));
                }
            }
        }
    }

    fn check_atomic_flags(device: Device) -> Result<()> {
        let control = ControlBuffer::new(&device);
        ConcurrentFlags::launch(
            &device,
            LaunchShape::new(CubeCount::Static(8, 1, 1), CubeDim::new_1d(TEST_WORKGROUP)),
            FlagInputLaunch {
                control: control.tensor().buffer_arg(),
            },
        );
        let result = control.read(&device)?.scheduler()?;
        assert_eq!(result.faults, FaultFlags::all());
        assert_eq!(result.dependencies, BitFlags::all());
        assert_eq!(result.progress, 0);
        assert_eq!(result.completed, 0);
        Ok(())
    }

    #[test]
    fn concurrent_flag_sets_survive_gpu_readback() -> Result<()> {
        check_atomic_flags(crate::simulation::tests::device(TEST_WORKGROUP)?)
    }
}
