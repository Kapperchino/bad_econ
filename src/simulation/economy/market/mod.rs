pub(super) mod demand;
pub(in crate::simulation::economy) mod distribution;
pub(in crate::simulation) mod farm_offers;
pub(in crate::simulation::economy) mod feedback;
pub(in crate::simulation) mod indexing;
pub(in crate::simulation) mod orders;
pub(in crate::simulation::economy) mod pricing;
pub(in crate::simulation::economy) mod proposals;
pub(in crate::simulation) mod search;
pub(in crate::simulation) mod sorting;
pub(in crate::simulation) mod staple_feedback;
pub(in crate::simulation) mod staple_households;
mod staple_procurement;

use super::parameters::MarketClockLayout;
use crate::simulation::economy::{
    configuration::{CHECKOUT_BATCH_ROUNDS, CHECKOUT_CLOCK_START},
    *,
};
use crate::simulation::storage::rows::word_layout;
use crate::simulation::system::{Kernel, LaunchShape};

pub(in crate::simulation) const ROTATION_CLOCK_WORD: usize =
    MarketClockLayout::START + MarketClockLayout::SETTLEMENT_ROTATION;

word_layout!(
    pub(in crate::simulation) struct CheckoutClock {
        cursor: u32 => CURSOR,
        rotations: [u32; CHECKOUT_BATCH_ROUNDS] => ROTATIONS,
    }
);

const CHECKOUT_CURSOR_WORD: usize = CHECKOUT_CLOCK_START + CheckoutClock::CURSOR;

#[cube]
pub(in crate::simulation::economy) fn offset_word(base: u32, #[comptime] offset: usize) -> usize {
    match offset {
        0 => base as usize,
        _ => (base + comptime!(offset as u32)) as usize,
    }
}
const CHECKOUT_ROTATIONS_WORD: usize = CHECKOUT_CLOCK_START + CheckoutClock::ROTATIONS;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum MarketStart {
    Standard,
    PrepareCandidates,
    ContinueInput,
    ContinueCheckout,
    ResetCandidatesAndOrders,
    ResetOrders,
}

impl MarketStart {
    pub(in crate::simulation) fn launch(
        self,
        buffers: crate::simulation::storage::buffers::EconomyBuffers<'_>,
        parameters: &EconomyParameters,
    ) {
        let crate::simulation::DeviceEconomy { device, config, .. } = buffers.economy;
        let count = match self {
            Self::ResetCandidatesAndOrders | Self::ResetOrders => {
                device.count(parameters.count as usize)
            }
            Self::Standard
            | Self::PrepareCandidates
            | Self::ContinueInput
            | Self::ContinueCheckout => CubeCount::Static(1, 1, 1),
        };
        StartMarket::launch(
            device,
            LaunchShape::dispatched(device, count),
            MarketStartInputLaunch {
                control: buffers.control.buffer_arg(),
                outcomes: buffers.events.buffer_arg(),
                clock: config.market_table.buffer_arg(),
                parameters: parameters.launch(),
                heating: config.heating_per_person,
                start: self,
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct MarketStartInput {
    control: Box<[Atomic<u32>]>,
    outcomes: Box<[u32]>,
    clock: Box<[u32]>,
    parameters: EconomyParameters,
    heating: u32,
    #[cube(comptime)]
    start: MarketStart,
}

struct StartMarket;

#[cube]
impl Kernel for StartMarket {
    type Input = MarketStartInput;

    fn execute(mut input: MarketStartInput) {
        start_market(
            &input.control,
            &mut input.outcomes,
            &mut input.clock,
            &input.parameters,
            input.heating,
            comptime!(input.start),
        );
    }
}

#[cube]
fn start_market(
    control: &[Atomic<u32>],
    outcomes: &mut [u32],
    clock: &mut [u32],
    parameters: &EconomyParameters,
    heating: u32,
    #[comptime] start: MarketStart,
) {
    let id = grid_position() as u32;
    if id == 0 {
        if comptime!(start == MarketStart::ContinueCheckout) {
            let slot = clock[CHECKOUT_CURSOR_WORD] as usize;
            clock[ROTATION_CLOCK_WORD] = clock[CHECKOUT_ROTATIONS_WORD + slot];
            clock[CHECKOUT_CURSOR_WORD] = slot as u32 + 1;
        } else {
            parameters.write_clock(clock, heating);
        }
        control[LATCH_WORD].store(control[crate::simulation::storage::flags::FAULT_WORD].load());
        if comptime!(start == MarketStart::ContinueInput)
            && control[CONSTRUCTED_EVENTS_WORD].load() == 0
        {
            control[orders::PREPARATION_ACTORS_WORD].store(0);
        }
        if comptime!(start == MarketStart::ContinueCheckout)
            && control[orders::BREAD_FILLED_WORD].load() == 0
        {
            control[orders::PREPARATION_ACTORS_WORD].store(0);
        }
        control[CONSTRUCTED_EVENTS_WORD].store(0);
        control[RANGE_SLOTS_WORD].store(0);
        if comptime!(parameters.market == MarketFlag::Household) {
            control[orders::BREAD_FILLED_WORD].store(0);
        }
        control[orders::SEARCHES_WORD].store(0);
        if comptime!(parameters.market != MarketFlag::Input(InputMarket::Grain))
            || parameters.matching_round == 0
        {
            control[search::MINIMUM_QUOTE_WORD].store(u32::MAX);
        }
        if comptime!(matches!(parameters.market, MarketFlag::Input(_))) {
            control[search::INPUT_RAIL_WORD].store(0);
            if control.len() > search::UNMATCHED_WORD {
                control[search::UNMATCHED_WORD].store(0);
            }
        }
        if comptime!(parameters.market == MarketFlag::Input(InputMarket::Grain))
            && parameters.matching_round == 0
        {
            control[search::GRAIN_FIRMS_WORD].store(0);
        }
        if comptime!(
            parameters.empty_orders
                == crate::simulation::economy::parameters::EmptyOrderMode::FeedbackOnly
        ) {
            control[orders::WIDE_ORDERS_WORD].store(0);
        }
        if comptime!(matches!(
            start,
            MarketStart::ResetCandidatesAndOrders | MarketStart::PrepareCandidates
        )) {
            control[orders::PREPARATION_ACTORS_WORD].store(0);
        }
    }
    if comptime!(matches!(
        start,
        MarketStart::ResetCandidatesAndOrders | MarketStart::ResetOrders
    )) && id < parameters.count
        && control[crate::simulation::storage::flags::FAULT_WORD].load() == 0
    {
        KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
            outcomes,
            scratch_slot(ScratchRegion::Statuses, parameters.count, id),
        );
    }
}

#[derive(CubeType)]
pub(super) struct MarketControl<'a> {
    control: &'a [Atomic<u32>],
}

#[cube]
impl<'a> MarketControl<'a> {
    pub(super) fn new(control: &'a [Atomic<u32>]) -> Self {
        MarketControl::<'a> { control }
    }

    pub(super) fn is_open(&self) -> bool {
        self.control[LATCH_WORD].load() == 0
    }

    pub(super) fn record_activity(&self, proposals: &[u32], actors: u32, id: u32) {
        let mut active = 0u32;
        if id < actors {
            active = u32::cast_from(
                proposals[id as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR] != NO_ACTOR,
            );
        }
        let total = parallel::reduce::<u32>(active, comptime!(Reduction::Sum));
        if UNIT_POS == 0 && total != 0 {
            self.control[CONSTRUCTED_EVENTS_WORD].fetch_add(total);
        }
    }
}
