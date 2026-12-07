use super::market::orders::RANGE_JOIN_LIMIT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum StageGate {
    Always,
    OpenMarket,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum StageExtent {
    Invocations,
    Workgroup,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum EconomyStage {
    ClearFeedback,
    ApplyFeedback,
    IndexCount,
    Local,
    FirmRent,
    HouseholdRent,
    Inspect,
    GroupExecute,
    GroupRemainder,
    GroupPrepare,
    GroupFinalize,
    FinalizeFixedWages,
    SettleInputTile,
    GroupRanges,
    SupplierRanges,
    ProposeCompact,
    ProposeRetainedCompact,
    GroupCompactFill,
    InputQuotes,
    InputQuotePlanes,
    ApplyInputQuotes,
    IndexStores,
    RetailOrders,
    CapFuelOrders,
    ScanSupplierRanges,
    SupplierRangesFill,
    ScanOrderRanges,
    GroupRangesFill,
    QueueRanges,
    ScanQueueRanges,
    QueueRangesFill,
    SupplierRangesJoin,
    GroupRangesJoin,
    QueueRangesJoin,
}

impl EconomyStage {
    pub(in crate::simulation) fn followups(self, invocations: usize) -> &'static [EconomyStage] {
        let joined = invocations <= RANGE_JOIN_LIMIT;
        match (self, joined) {
            (EconomyStage::SupplierRanges, true) => &[EconomyStage::SupplierRangesJoin],
            (EconomyStage::SupplierRanges, false) => &[
                EconomyStage::ScanSupplierRanges,
                EconomyStage::SupplierRangesFill,
            ],
            (EconomyStage::GroupRanges, true) => &[EconomyStage::GroupRangesJoin],
            (EconomyStage::GroupRanges, false) => {
                &[EconomyStage::ScanOrderRanges, EconomyStage::GroupRangesFill]
            }
            (EconomyStage::QueueRanges, true) => &[EconomyStage::QueueRangesJoin],
            (EconomyStage::QueueRanges, false) => {
                &[EconomyStage::ScanQueueRanges, EconomyStage::QueueRangesFill]
            }
            _ => &[],
        }
    }

    pub(in crate::simulation) fn extent(self) -> StageExtent {
        match self {
            EconomyStage::ScanSupplierRanges
            | EconomyStage::ScanOrderRanges
            | EconomyStage::ScanQueueRanges => StageExtent::Workgroup,
            _ => StageExtent::Invocations,
        }
    }

    pub(in crate::simulation) fn gate(self) -> StageGate {
        match self {
            EconomyStage::IndexCount
            | EconomyStage::GroupPrepare
            | EconomyStage::SupplierRanges
            | EconomyStage::ScanSupplierRanges
            | EconomyStage::SupplierRangesFill
            | EconomyStage::GroupRanges
            | EconomyStage::ScanOrderRanges
            | EconomyStage::GroupRangesFill
            | EconomyStage::QueueRanges
            | EconomyStage::ScanQueueRanges
            | EconomyStage::QueueRangesFill
            | EconomyStage::SupplierRangesJoin
            | EconomyStage::GroupRangesJoin
            | EconomyStage::QueueRangesJoin
            | EconomyStage::ProposeCompact
            | EconomyStage::ProposeRetainedCompact
            | EconomyStage::GroupCompactFill
            | EconomyStage::GroupExecute
            | EconomyStage::GroupRemainder
            | EconomyStage::GroupFinalize
            | EconomyStage::FinalizeFixedWages => StageGate::OpenMarket,
            _ => StageGate::Always,
        }
    }
}
