use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::system::{Kernel, Partitioning, Tiling};
pub(in crate::simulation) mod construction;
pub(super) mod demand;
pub(in crate::simulation::economy) mod distribution;
pub(in crate::simulation) mod farm_offers;
pub(in crate::simulation) mod feedback;
pub(in crate::simulation) mod indexing;
pub(in crate::simulation) mod orders;
pub(in crate::simulation::economy) mod pricing;
pub(in crate::simulation::economy) mod proposals;
pub(in crate::simulation) mod search;
pub(in crate::simulation) mod sorting;
pub(in crate::simulation) mod staple_feedback;
pub(in crate::simulation) mod staple_households;
mod staple_procurement;

use super::parameters::{EmptyOrderMode, MarketClockLayout};
use crate::simulation::economy::{
    configuration::{CHECKOUT_BATCH_ROUNDS, CHECKOUT_CLOCK_START},
    *,
};
use crate::simulation::storage::rows::word_layout;

pub(in crate::simulation) const ROTATION_CLOCK_WORD: usize =
    MarketClockLayout::START + MarketClockLayout::SETTLEMENT_ROTATION;

word_layout!(
    pub(in crate::simulation) struct CheckoutClock {
        cursor: u32 => CURSOR,
        rotations: [u32; CHECKOUT_BATCH_ROUNDS] => ROTATIONS,
    }
);

const CHECKOUT_CURSOR_WORD: usize = CHECKOUT_CLOCK_START + CheckoutClock::CURSOR;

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
                Tiling::whole(ITEMS, parameters.count as usize, device.workgroup)
            }
            Self::Standard
            | Self::PrepareCandidates
            | Self::ContinueInput
            | Self::ContinueCheckout => {
                Tiling::whole(ITEMS, device.workgroup as usize, device.workgroup)
            }
        };
        StartMarket::launch_tiled(device, count, |_| MarketStartInputLaunch {
            control: buffers.control.buffer_arg(),
            outcomes: buffers.events.buffer_arg(),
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
    outcomes: Box<[u32]>,
    clock: Box<[u32]>,
    parameters: EconomyParameters,
    heating: u32,
    #[cube(comptime)]
    start: MarketStart,
}

#[derive(CubeType)]
struct MarketStartTiles {
    control: Box<[u32]>,
    outcomes: Words,
    clock: Words,
    parameters: EconomyParameters,
    heating: u32,
    #[cube(comptime)]
    start: MarketStart,
}

#[cube]
impl MarketStartTiles {
    fn of(input: MarketStartInput) -> MarketStartTiles {
        MarketStartTiles {
            control: input.control,
            outcomes: Words::buffer(&input.outcomes),
            clock: Words::buffer(&input.clock),
            parameters: input.parameters,
            heating: input.heating,
            start: comptime!(input.start),
        }
    }
}

struct StartMarket;

#[cube]
impl Kernel for StartMarket {
    type Input = MarketStartInput;

    fn execute(input: MarketStartInput, space: &Partitioning) {
        let mut input = MarketStartTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let control = &input.control;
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
                    control.store_word(LATCH_WORD, KernelFaults::load(control).bits());
                    if comptime!(start == MarketStart::ContinueInput)
                        && control[CONSTRUCTED_EVENTS_WORD] == 0
                    {
                        control.store_word(orders::PREPARATION_ACTORS_WORD, 0);
                    }
                    if comptime!(start == MarketStart::ContinueCheckout)
                        && control[orders::BREAD_FILLED_WORD] == 0
                    {
                        control.store_word(orders::PREPARATION_ACTORS_WORD, 0);
                    }
                    control.store_word(CONSTRUCTED_EVENTS_WORD, 0);
                    control.store_word(RANGE_SLOTS_WORD, 0);
                    if comptime!(parameters.market == MarketFlag::Household) {
                        control.store_word(orders::BREAD_FILLED_WORD, 0);
                    }
                    control.store_word(orders::SEARCHES_WORD, 0);
                    if comptime!(parameters.market != MarketFlag::Input(InputMarket::Grain))
                        || parameters.matching_round == 0
                    {
                        control.store_word(search::MINIMUM_QUOTE_WORD, u32::MAX);
                    }
                    if comptime!(matches!(parameters.market, MarketFlag::Input(_))) {
                        control.store_word(search::INPUT_RAIL_WORD, 0);
                        if control.len() > search::UNMATCHED_WORD {
                            control.store_word(search::UNMATCHED_WORD, 0);
                        }
                    }
                    if comptime!(parameters.market == MarketFlag::Input(InputMarket::Grain))
                        && parameters.matching_round == 0
                    {
                        control.store_word(search::GRAIN_FIRMS_WORD, 0);
                    }
                    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly) {
                        control.store_word(orders::WIDE_ORDERS_WORD, 0);
                        control.store_word(orders::EMPTY_ORDERS_WORD, 0);
                    }
                    if comptime!(matches!(
                        start,
                        MarketStart::ResetCandidatesAndOrders | MarketStart::PrepareCandidates
                    )) {
                        control.store_word(orders::PREPARATION_ACTORS_WORD, 0);
                    }
                }
                if comptime!(matches!(
                    start,
                    MarketStart::ResetCandidatesAndOrders | MarketStart::ResetOrders
                )) && id < parameters.count
                    && KernelFaults::load(control).is_empty()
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

#[derive(CubeType)]
pub(super) struct MarketControl<'a> {
    control: &'a [u32],
}

#[cube]
impl<'a> MarketControl<'a> {
    pub(super) fn new(control: &'a [u32]) -> Self {
        MarketControl::<'a> { control }
    }

    pub(super) fn is_open(&self) -> bool {
        self.control[LATCH_WORD] == 0
    }

    pub(super) fn record_activity(
        &self,
        proposals: &Words,
        first: u32,
        end: u32,
        members: &Members,
    ) {
        let mut active = 0u32;
        let mut actor = first + members.unit;
        while actor < end {
            active += u32::cast_from(
                proposals.get(proposal_word(actor, ProposalLayout::ACTOR)) != NO_ACTOR,
            );
            actor += members.width;
        }
        let total = parallel::reduce::<u32>(active, comptime!(Reduction::Sum), members);
        if members.unit == 0 {
            self.control.store_word(
                CONSTRUCTED_EVENTS_WORD,
                self.control[CONSTRUCTED_EVENTS_WORD] + total,
            );
        }
    }
}
