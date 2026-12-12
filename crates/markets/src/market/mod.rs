use crate::flags;
use bad_econ_compute::system::{Kernel, Partitioning, Tiling};
pub mod construction;
pub mod demand;
pub mod distribution;
pub mod earmarks;
pub mod eligibility;
pub mod feedback;
pub mod indexing;
pub mod orders;
pub mod positions;
pub mod pricing;
pub mod producer_bids;
pub mod proposals;
pub mod rivals;
pub mod search;
pub mod sorting;
pub mod work;

use super::parameters::{EmptyOrderMode, MarketClockLayout};
use crate::{
    configuration::{CHECKOUT_BATCH_ROUNDS, CHECKOUT_CLOCK_START},
    *,
};
use bad_econ_compute::storage::rows::word_layout;

pub(crate) const ROTATION_CLOCK_WORD: usize =
    MarketClockLayout::START + MarketClockLayout::SETTLEMENT_ROTATION;

word_layout!(
    pub struct CheckoutClock {
        cursor: u32 => CURSOR,
        rotations: [u32; CHECKOUT_BATCH_ROUNDS] => ROTATIONS,
    }
);

const CHECKOUT_CURSOR_WORD: usize = CHECKOUT_CLOCK_START + CheckoutClock::CURSOR;

const CHECKOUT_ROTATIONS_WORD: usize = CHECKOUT_CLOCK_START + CheckoutClock::ROTATIONS;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MarketStart {
    Standard,
    PrepareCandidates,
    ContinueInput,
    ContinueCheckout,
    ResetCandidatesAndOrders,
    ResetOrders,
}

impl MarketStart {
    pub fn launch(
        self,
        crate::buffers::DeviceEconomy { device, config, .. }: crate::buffers::DeviceEconomy<'_>,
        control: &burn_wgpu::CubeTensor,
        events: &burn_wgpu::CubeTensor,
        parameters: &EconomyParameters,
    ) {
        let count = match self {
            Self::ResetCandidatesAndOrders | Self::ResetOrders => {
                Tiling::whole(ITEMS, parameters.count as usize, device.workgroup())
            }
            Self::Standard
            | Self::PrepareCandidates
            | Self::ContinueInput
            | Self::ContinueCheckout => {
                Tiling::whole(ITEMS, device.workgroup() as usize, device.workgroup())
            }
        };
        StartMarket::launch_tiled(device, count, |_| MarketStartInputLaunch {
            control: control.buffer_arg(),
            outcomes: events.buffer_arg(),
            clock: config.market_table.buffer_arg(),
            parameters: parameters.launch(),
            heating: config.heating_per_person,
            start: self,
        });
    }
}

#[derive(CubeType, CubeLaunch)]
struct MarketStartInput {
    control: Box<[u32]>,
    outcomes: Words,
    clock: Words,
    parameters: EconomyParameters,
    heating: u32,
    #[cube(comptime)]
    start: MarketStart,
}

struct StartMarket;

#[cube]
impl Kernel for StartMarket {
    type Input = MarketStartInput;

    fn execute(mut input: MarketStartInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let control = &mut input.control;
                let clock = &mut input.clock;
                let parameters = &input.parameters;
                let start = comptime!(input.start);
                let id = members.item;
                if id == 0 {
                    if comptime!(start == MarketStart::ContinueCheckout) {
                        let slot = clock.get(comptime!(CHECKOUT_CURSOR_WORD as u32));
                        clock.set(
                            comptime!(ROTATION_CLOCK_WORD as u32),
                            clock.get(comptime!(CHECKOUT_ROTATIONS_WORD as u32) + slot),
                        );
                        clock.set(comptime!(CHECKOUT_CURSOR_WORD as u32), slot + 1);
                    } else {
                        parameters.write_clock(clock, input.heating);
                    }
                    control[LATCH_WORD] = KernelFaults::load(&*control).bits();
                    if comptime!(start == MarketStart::ContinueInput)
                        && control[CONSTRUCTED_EVENTS_WORD] == 0
                    {
                        control[flags::PREPARATION_ACTORS_WORD] = 0;
                    }
                    if comptime!(start == MarketStart::ContinueCheckout)
                        && control[flags::BREAD_FILLED_WORD] == 0
                    {
                        control[flags::PREPARATION_ACTORS_WORD] = 0;
                    }
                    control[CONSTRUCTED_EVENTS_WORD] = 0;
                    control[RANGE_SLOTS_WORD] = 0;
                    if comptime!(parameters.market == MarketFlag::Household) {
                        control[flags::BREAD_FILLED_WORD] = 0;
                    }
                    control[flags::SEARCHES_WORD] = 0;
                    if comptime!(parameters.market != MarketFlag::Input(InputMarket::Grain))
                        || parameters.matching_round == 0
                    {
                        control[flags::MINIMUM_QUOTE_WORD] = u32::MAX;
                    }
                    if comptime!(matches!(parameters.market, MarketFlag::Input(_))) {
                        control[flags::NETWORK_BOOKING_WORD] = 0;
                        control[flags::UNMATCHED_WORD] = 0;
                    }
                    if comptime!(parameters.market == MarketFlag::Input(InputMarket::Grain))
                        && parameters.matching_round == 0
                    {
                        control[flags::GRAIN_FIRMS_WORD] = 0;
                    }
                    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly) {
                        control[flags::WIDE_ORDERS_WORD] = 0;
                        control[flags::EMPTY_ORDERS_WORD] = 0;
                    }
                    if comptime!(matches!(
                        start,
                        MarketStart::ResetCandidatesAndOrders | MarketStart::PrepareCandidates
                    )) {
                        control[flags::PREPARATION_ACTORS_WORD] = 0;
                    }
                }
                if comptime!(matches!(
                    start,
                    MarketStart::ResetCandidatesAndOrders | MarketStart::ResetOrders
                )) && id < parameters.count
                    && KernelFaults::load(&*control).is_empty()
                {
                    KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                        &mut input.outcomes,
                        scratch_slot(ScratchRegion::Statuses, parameters.count, id),
                    );
                }
            }
        }
    }
}

#[cube]
pub fn is_open(control: &[u32]) -> bool {
    control[LATCH_WORD] == 0
}
