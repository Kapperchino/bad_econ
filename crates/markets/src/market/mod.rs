use crate::flags;
use bad_econ_compute::system::Tiling;
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Books, Control, EconomyHost};
use burn_wgpu::CubeTensor;
pub mod assignment;
pub mod construction;
pub mod demand;
pub mod distribution;
pub mod earmarks;
pub mod eligibility;
pub mod feedback;
pub mod hiring;
pub mod indexing;
pub mod orders;
pub mod positions;
pub mod posting;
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
        host: &EconomyHost<'_>,
        events: &CubeTensor,
        parameters: &EconomyParameters,
    ) {
        let width = host.device().workgroup();
        let opening = || Tiling::whole(ITEMS, width as usize, width);
        let orders = || Tiling::whole(ITEMS, parameters.count as usize, width);
        let input = || MarketStartInputLaunch {
            outcomes: events.buffer_arg(),
            parameters: parameters.launch(),
        };
        match self {
            Self::Standard => {
                host.dispatch::<_, MarketStartInput>(start_market, opening(), |_| input())
            }
            Self::PrepareCandidates => {
                host.dispatch::<_, MarketStartInput>(prepare_market_candidates, opening(), |_| {
                    input()
                })
            }
            Self::ContinueInput => {
                host.dispatch::<_, MarketStartInput>(continue_input_round, opening(), |_| input())
            }
            Self::ContinueCheckout => {
                host.dispatch::<_, MarketStartInput>(continue_checkout_round, opening(), |_| {
                    input()
                })
            }
            Self::ResetCandidatesAndOrders => {
                host.dispatch::<_, MarketStartInput>(reset_candidates_and_orders, orders(), |_| {
                    input()
                })
            }
            Self::ResetOrders => {
                host.dispatch::<_, MarketStartInput>(reset_orders, orders(), |_| input())
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct MarketStartInput {
    outcomes: Words,
    parameters: EconomyParameters,
}

#[cube]
impl MarketStartInput {
    fn set_clock(&self, config: &mut EconomyConfig) {
        let heating = config.heating_per_person;
        self.parameters
            .write_clock(&mut config.market_table, heating);
    }

    fn clear_status(&mut self, control: &[u32], order: u32) {
        let count = self.parameters.count;
        if order < count && KernelFaults::load(control).is_empty() {
            KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                &mut self.outcomes,
                scratch_slot(ScratchRegion::Statuses, count, order),
            );
        }
    }
}

#[cube]
fn advance_checkout_rotation(clock: &mut Words) {
    let slot = clock.get(comptime!(CHECKOUT_CURSOR_WORD as u32));
    clock.set(
        comptime!(ROTATION_CLOCK_WORD as u32),
        clock.get(comptime!(CHECKOUT_ROTATIONS_WORD as u32) + slot),
    );
    clock.set(comptime!(CHECKOUT_CURSOR_WORD as u32), slot + 1);
}

#[cube]
fn stop_idle_preparation(control: &mut [u32], #[comptime] activity: usize) {
    if control[activity] == 0 {
        control[flags::PREPARATION_ACTORS_WORD] = 0;
    }
}

#[cube]
fn reset_round_counters(control: &mut [u32], parameters: &EconomyParameters) {
    control[LATCH_WORD] = KernelFaults::load(&*control).bits();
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
}

#[system(threads)]
fn start_market(
    mut books: Books,
    mut control: Control,
    input: Config<MarketStartInput>,
    members: Members,
) {
    if members.item == 0 {
        input.value.set_clock(&mut books.config);
        reset_round_counters(&mut control.words, &input.value.parameters);
    }
}

#[system(threads)]
fn prepare_market_candidates(
    mut books: Books,
    mut control: Control,
    input: Config<MarketStartInput>,
    members: Members,
) {
    if members.item == 0 {
        input.value.set_clock(&mut books.config);
        reset_round_counters(&mut control.words, &input.value.parameters);
        control.words[flags::PREPARATION_ACTORS_WORD] = 0;
    }
}

#[system(threads)]
fn continue_input_round(
    mut books: Books,
    mut control: Control,
    input: Config<MarketStartInput>,
    members: Members,
) {
    if members.item == 0 {
        input.value.set_clock(&mut books.config);
        stop_idle_preparation(&mut control.words, CONSTRUCTED_EVENTS_WORD);
        reset_round_counters(&mut control.words, &input.value.parameters);
    }
}

#[system(threads)]
fn continue_checkout_round(
    mut books: Books,
    mut control: Control,
    input: Config<MarketStartInput>,
    members: Members,
) {
    if members.item == 0 {
        advance_checkout_rotation(&mut books.config.market_table);
        stop_idle_preparation(&mut control.words, flags::BREAD_FILLED_WORD);
        reset_round_counters(&mut control.words, &input.value.parameters);
    }
}

#[system(threads)]
fn reset_candidates_and_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketStartInput>,
    members: Members,
) {
    if members.item == 0 {
        input.value.set_clock(&mut books.config);
        reset_round_counters(&mut control.words, &input.value.parameters);
        control.words[flags::PREPARATION_ACTORS_WORD] = 0;
    }
    input.value.clear_status(&control.words, members.item);
}

#[system(threads)]
fn reset_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketStartInput>,
    members: Members,
) {
    if members.item == 0 {
        input.value.set_clock(&mut books.config);
        reset_round_counters(&mut control.words, &input.value.parameters);
    }
    input.value.clear_status(&control.words, members.item);
}

#[cube]
pub fn is_open(control: &[u32]) -> bool {
    control[LATCH_WORD] == 0
}
