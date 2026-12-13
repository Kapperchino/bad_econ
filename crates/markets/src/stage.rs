use super::market::orders::RANGE_JOIN_LIMIT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageExtent {
    Invocations,
    Workgroup,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum EconomyStage {
    ClearFeedback,
    ApplyFeedback,
    IndexCount,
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
    RetailOrders,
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
    pub fn followups(self, invocations: usize) -> &'static [EconomyStage] {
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

    pub fn extent(self) -> StageExtent {
        match self {
            EconomyStage::ScanSupplierRanges
            | EconomyStage::ScanOrderRanges
            | EconomyStage::ScanQueueRanges => StageExtent::Workgroup,
            _ => StageExtent::Invocations,
        }
    }
}
