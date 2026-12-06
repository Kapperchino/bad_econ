use super::layout::SummaryLayout;
use super::rows::word_layout;
use super::tiles::Words;
use super::words::{Ticks, equal, lt};
use crate::domain::{Good, Market};
use crate::ledger::{AuthorizationFlags, Decision, TickLayout};
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use enumflags2::BitFlags;
use std::mem::offset_of;

pub const CONTROL_WORDS: usize = size_of::<ControlLayout>() / size_of::<u32>();
pub const FAULT_KINDS: usize = FaultFlags::all().bits().count_ones() as usize;
pub type FaultWords = [u32; FAULT_KINDS];
const _: () = assert!(FaultFlags::all().bits() == (1u32 << FAULT_KINDS) - 1);
pub const PROGRESS_WORD: usize = offset_of!(ControlLayout, progress) / size_of::<u32>();
pub const FAULT_WORD: usize = offset_of!(ControlLayout, faults) / size_of::<u32>();
pub const COMPLETED_WORD: usize = offset_of!(ControlLayout, completed) / size_of::<u32>();
pub const PHASE_DATA_WORD: usize = offset_of!(ControlLayout, phase_data) / size_of::<u32>();
pub const DEPENDENCY_FLAGS_WORD: usize = offset_of!(ControlLayout, dependencies) / size_of::<u32>();
pub const DEPENDENCY_KINDS: usize = 2;
pub type DependencyWords = [u32; DEPENDENCY_KINDS];
pub const CONSTRUCTED_EVENTS_WORD: usize = PHASE_DATA_WORD;

word_layout!(
    pub(in crate::simulation) struct MarketControlLayout {
        scheduler: ControlLayout => SCHEDULER,
        latch: u32 => LATCH,
        range_slots: u32 => RANGE_SLOTS,
        searches: u32 => SEARCHES,
        preparation_actors: u32 => PREPARATION_ACTORS,
        wide_orders: u32 => WIDE_ORDERS,
        empty_orders: u32 => EMPTY_ORDERS,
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
pub(in crate::simulation) const EMPTY_ORDERS_WORD: usize = MarketControlLayout::EMPTY_ORDERS;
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
        faults: FaultWords => FAULTS,
        source: u32 => SOURCE,
        latched_faults: u32 => LATCHED_FAULTS,
        reserved: DependencyWords => RESERVED,
    }
);
pub(in crate::simulation) const FEEDBACK_EVENTS_WORD: usize = FeedbackHeader::EVENTS;
pub(in crate::simulation) const FEEDBACK_SOURCE_WORD: usize = FeedbackHeader::SOURCE;
pub(in crate::simulation) const FEEDBACK_LATCHED_FAULTS_WORD: usize =
    FeedbackHeader::LATCHED_FAULTS;
const _: () = assert!(
    FeedbackHeader::FAULTS == FAULT_WORD
        && FeedbackHeader::RESERVED == DEPENDENCY_FLAGS_WORD
        && FeedbackHeader::WORDS == CONTROL_WORDS
);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct ControlLayout {
    pub progress: u32,
    pub faults: FaultWords,
    pub completed: u32,
    pub phase_data: u32,
    pub dependencies: DependencyWords,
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
    #[cfg(test)]
    pub fn words(self) -> FaultWords {
        std::array::from_fn(|kind| self.bits() & (1 << kind))
    }
    pub fn gather(words: &[u32]) -> Result<Self> {
        Self::new(words.iter().fold(0, |bits, word| bits | word))
    }
    pub fn read(words: &[u32]) -> Result<Self> {
        Self::gather(
            words
                .get(FAULT_WORD..FAULT_WORD + FAULT_KINDS)
                .context("missing compute fault words")?,
        )
    }
    pub fn into_result(self) -> Result<()> {
        self.is_empty()
            .then_some(())
            .ok_or_else(|| anyhow!("compute fault: {self:?}"))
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
            faults: FaultFlags::gather(&record.faults)?,
            completed: record.completed as usize,
            dependencies: BitFlags::from_bits(
                record.dependencies.iter().fold(0, |bits, word| bits | word),
            )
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
    pub fn load(statuses: &Words, index: u32) -> KernelEventStatus {
        KernelEventStatus {
            bits: statuses.get(index),
        }
    }
    pub fn store(&self, statuses: &mut Words, index: u32) {
        statuses.set(index, self.bits);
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
    pub fn when(condition: bool, faults: KernelFaults) -> KernelFaults {
        KernelFaults {
            bits: select(condition, faults.bits, 0u32),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.bits == 0
    }
    pub fn bits(&self) -> u32 {
        self.bits
    }
    pub fn record(&self, control: &[u32]) {
        if !self.is_empty() {
            self.store_kinds(control);
        }
    }
    fn store_kinds(&self, control: &[u32]) {
        for kind in 0..FAULT_KINDS as u32 {
            let bit = self.bits & (1u32 << kind);
            if bit != 0 {
                control.store_word((FAULT_WORD as u32 + kind) as usize, bit);
            }
        }
    }
    pub fn load(control: &[u32]) -> KernelFaults {
        let mut bits = 0u32;
        for kind in 0..FAULT_KINDS as u32 {
            bits |= control[(FAULT_WORD as u32 + kind) as usize];
        }
        KernelFaults { bits }
    }
    pub fn gather(words: &Words) -> KernelFaults {
        let mut bits = 0u32;
        for kind in 0..FAULT_KINDS as u32 {
            bits |= words.get(FAULT_WORD as u32 + kind);
        }
        KernelFaults { bits }
    }
    pub fn merge(target: &[u32], source: &[u32]) {
        for kind in 0..FAULT_KINDS as u32 {
            let word = (FAULT_WORD as u32 + kind) as usize;
            target.store_word(word, target[word] | source[word]);
        }
    }
    pub fn clear(control: &[u32]) {
        for kind in 0..FAULT_KINDS as u32 {
            control.store_word((FAULT_WORD as u32 + kind) as usize, 0);
        }
    }
    pub fn of_bits(bits: u32) -> KernelFaults {
        KernelFaults { bits }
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
pub fn record_dependency(control: &[u32], #[comptime] flag: DependencyFlag) {
    let bits = comptime!(BitFlags::from_flag(flag).bits());
    control.store_word(
        comptime!(DEPENDENCY_FLAGS_WORD + bits.trailing_zeros() as usize),
        bits,
    );
}

#[cube]
impl KernelEventStatus {
    pub fn decide(valid: bool, faults: KernelFaults, control: &[u32]) -> KernelEventStatus {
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
        control: &[u32],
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
    use crate::simulation::system::Partitioning;
    use crate::simulation::{
        Device,
        gpu::{control::ControlBuffer, device::TEST_WORKGROUP},
        system::{AsBufferArg, Kernel, System, Tiling},
    };
    use cubecl::tile::Dimension;

    const FLAG: Dimension = Dimension(2);

    #[derive(CubeType, CubeLaunch)]
    struct FlagInput {
        control: Box<[u32]>,
    }

    struct ConcurrentFlags;

    #[cube]
    impl Kernel for ConcurrentFlags {
        type Input = FlagInput;

        fn execute(input: FlagInput, space: &Partitioning) {
            let control: &[u32] = &input.control;
            for group in space {
                for unit in &group {
                    let id = unit.origin(FLAG) as u32;
                    let bit = 1u32 << (id % comptime!(u32::BITS));
                    let faults = KernelFaults {
                        bits: bit & comptime!(FaultFlags::all().bits()),
                    };
                    faults.record(control);
                    match id % 2 {
                        0 => {
                            record_dependency(
                                control,
                                comptime!(DependencyFlag::MultiplePredecessors),
                            );
                        }
                        _ => {
                            record_dependency(
                                control,
                                comptime!(DependencyFlag::MultipleSuccessors),
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_atomic_flags(device: Device) -> Result<()> {
        let control = ControlBuffer::new(&device);
        ConcurrentFlags::launch_tiled(
            &device,
            Tiling::over(FLAG, 8 * TEST_WORKGROUP as usize, TEST_WORKGROUP),
            |_| FlagInputLaunch {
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
