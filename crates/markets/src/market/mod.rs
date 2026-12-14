use crate::flags;
use bad_econ_compute::system::Tiling;
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Books, Control, EconomyHost};
use burn_wgpu::CubeTensor;
pub mod alarms;
pub mod assignment;
pub mod construction;
pub mod demand;
pub mod distribution;
pub mod earmarks;
pub mod eligibility;
pub mod exchange;
pub mod feedback;
pub mod handling;
pub mod hiring;
pub mod manifest;
pub mod orders;
pub mod positions;
pub mod posting;
pub mod pricing;
pub mod producer_bids;
pub mod proposals;
pub mod purses;
pub mod rivals;
pub mod search;
pub mod sorting;
pub mod work;

use crate::*;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MarketStart {
    Standard,
    PrepareCandidates,
    ResetCandidatesAndOrders,
    ResetOrders,
}

impl MarketStart {
    pub fn launch(
        self,
        host: &EconomyHost<'_>,
        outcomes: &CubeTensor,
        parameters: &EconomyParameters,
    ) {
        let width = host.device().workgroup();
        let items = match self.resets_orders() {
            true => parameters.count as usize,
            false => width as usize,
        };
        host.dispatch::<_, MarketStartInput>(
            start_market,
            Tiling::whole(ITEMS, items, width),
            |_| MarketStartInputLaunch {
                outcomes: outcomes.buffer_arg(),
                parameters: parameters.launch(),
                start: self,
            },
        );
    }

    const fn resets_candidates(self) -> bool {
        matches!(
            self,
            Self::PrepareCandidates | Self::ResetCandidatesAndOrders
        )
    }

    const fn resets_orders(self) -> bool {
        matches!(self, Self::ResetOrders | Self::ResetCandidatesAndOrders)
    }
}

#[derive(CubeType, CubeLaunch)]
struct MarketStartInput {
    outcomes: Words,
    parameters: EconomyParameters,
    #[cube(comptime)]
    start: MarketStart,
}

#[system(threads)]
fn start_market(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketStartInput>,
    members: Members,
) {
    let parameters = input.value.parameters;
    if members.item == 0 {
        let heating = books.config.heating_per_person;
        parameters.write_clock(&mut books.config.market_table, heating);
        control.words[LATCH_WORD] = KernelFaults::load(&control.words).bits();
        control.words[CONSTRUCTED_EVENTS_WORD] = 0;
        control.words[RANGE_SLOTS_WORD] = 0;
        control.words[flags::SEARCHES_WORD] = 0;
        if comptime!(input.value.start.resets_candidates()) {
            control.words[flags::PREPARATION_ACTORS_WORD] = 0;
        }
    }
    if comptime!(input.value.start.resets_orders())
        && members.item < parameters.count
        && KernelFaults::load(&control.words).is_empty()
    {
        KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
            &mut input.value.outcomes,
            scratch_slot(ScratchRegion::Statuses, parameters.count, members.item),
        );
    }
}

#[cube]
pub fn is_open(control: &[u32]) -> bool {
    control[LATCH_WORD] == 0
}

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
