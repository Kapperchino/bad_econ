pub(super) mod accounting;
pub(super) mod configuration;
pub(super) mod households;
pub(super) mod market;
pub(in crate::simulation) use market::pricing::{REPLACEMENT_QUOTES, SEARCH_PLANE};
pub(super) mod parameters;
pub(super) mod phases;
pub(super) mod policy;
pub(super) mod production;
pub(super) mod property;
pub(super) mod settlement;
mod systems;
pub(super) mod transport;
use accounting::observation;
use households::{consumption, employment, food, production as household_production};
use market::{feedback, indexing, orders, pricing, proposals, search, sorting};
use production::{enterprises, farming, milling};
use property::{landlords, rent};
use settlement::{batch, clearing, events, groups, scheduler};
use transport::{cartage, railway};

use super::gpu::lanes::{
    LaneMode, LaneSlot, grid_cube, grid_cubes, grid_position, rebase_lane_buffer,
};
use super::{
    households::{KernelFatigue, KernelObservation, ObservationKind},
    negotiation::{NegotiationRequest, NegotiationStatus, legal_grid_rate, negotiate},
    parallel::{
        self, Reduction,
        workgroup::{self, TickTree, WorkgroupTree},
    },
    pass::GpuPass,
    storage::{
        codes::{
            Code, KernelActorKind, assigned_row, code_word, field_word, good_word, max_word,
            no_actor,
        },
        flags::{
            COMPLETED_WORD, CONSTRUCTED_EVENTS_WORD, CONTROL_WORDS, ConsumerMarket, EventStatus,
            FAULT_WORD, FaultFlags, InputMarket, KernelAuthorization, KernelEventStatus,
            KernelFaults, MarketFlag, PROGRESS_WORD,
        },
        layout::*,
        movements::{fixed_good_column, indexed_good_column},
        rows::{WordWindow, offset_word},
        scratch::{ScratchRegion, SortedOrders, alternate_source, scratch_slot},
        spatial::{QueryTiles, SegmentCells, SpatialView},
        state::*,
        words::*,
    },
    system::{AsBufferArg, System, gpu_passes},
};
#[cfg(test)]
use crate::domain::USED_FIELDS;
use crate::{
    domain::{
        ActorKind, BASE_FIELDS, Field, Good, GoodAccount, PRODUCTION_FIELDS, Phase, TRANSIT_FIELDS,
        enterprise::EnterpriseState,
    },
    ledger::{AuthorizationFlags, EMPTY, LEG_WORDS, LegLayout, MAX_LEGS},
};
use clearing::{PeerBalances, PeerOffer, actor_settlement};
use configuration::{EconomyConfig, Feature};
use cubecl::prelude::*;
use events::{EventStorage, construct};
use market::demand::{PurchaseRequest, trial_packet};
use market::orders::{LATCH_WORD, RANGE_SLOTS_WORD};
use parameters::{Discovery, EconomyParameters};
use policy::*;
use proposals::MarketProposal;
use settlement::payroll::PayrollAccrual;
use settlement::scheduler::{Posting, apply};
pub(super) use systems::{
    BlockInputLaunch, EconomyInputLaunch, EconomySystem, FeedbackBlocks, SettleBlocks,
};

#[enumflags2::bitflags]
#[repr(u64)]
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum EconomyStage {
    ClearFeedback,
    RecordFeedback,
    ApplyFeedback,
    IndexCount,
    IndexOffsets,
    IndexFill,
    IndexPrices,
    Local,
    FirmRent,
    HouseholdRent,
    Propose,
    MarketActivity,
    Construct,
    Inspect,
    GroupInitialize,
    GroupSort,
    GroupMerge,
    GroupExecute,
    GroupRemainder,
    GroupPrepare,
    GroupFinalize,
    FinalizeFixedWages,
    SettleInputTile,
    MarketBoundary,
    GroupRanges,
    SupplierRanges,
    ProposeCompact,
    ProposeRetainedCompact,
    GroupCompactFill,
    GroupRadixLocal,
    GroupRadixScatter,
    InputQuotes,
    InputQuotePlanes,
    ApplyInputQuotes,
    IndexStores,
    RetailOrders,
    CapFuelOrders,
}

impl EconomyStage {
    fn requires_open_market(self) -> bool {
        matches!(
            self,
            EconomyStage::IndexCount
                | EconomyStage::IndexOffsets
                | EconomyStage::IndexFill
                | EconomyStage::IndexPrices
                | EconomyStage::Propose
                | EconomyStage::GroupInitialize
                | EconomyStage::GroupPrepare
                | EconomyStage::GroupSort
                | EconomyStage::GroupMerge
                | EconomyStage::SupplierRanges
                | EconomyStage::GroupRanges
                | EconomyStage::ProposeCompact
                | EconomyStage::ProposeRetainedCompact
                | EconomyStage::GroupCompactFill
                | EconomyStage::GroupRadixLocal
                | EconomyStage::GroupRadixScatter
                | EconomyStage::GroupExecute
                | EconomyStage::GroupRemainder
                | EconomyStage::GroupFinalize
                | EconomyStage::FinalizeFixedWages
        )
    }
}

#[cube]
fn market_is_purchase_for_household(
    actors: &ActorTable<'_>,
    buyer: u32,
    #[comptime] market: MarketFlag,
) -> bool {
    match comptime!(market) {
        MarketFlag::Consumer(_) | MarketFlag::Household => true,
        MarketFlag::Input(_) => actors.kind(buyer).is_household(),
        _ => false,
    }
}
