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
    Inspect,
    GroupExecute,
    GroupRemainder,
    GroupPrepare,
    GroupFinalize,
    GroupRanges,
    InputQuotes,
    InputQuotePlanes,
    ApplyInputQuotes,
    RetailOrders,
    ScanOrderRanges,
    GroupRangesFill,
    GroupRangesJoin,
}

impl EconomyStage {
    pub fn followups(self, invocations: usize) -> &'static [EconomyStage] {
        let joined = invocations <= RANGE_JOIN_LIMIT;
        match (self, joined) {
            (EconomyStage::GroupRanges, true) => &[EconomyStage::GroupRangesJoin],
            (EconomyStage::GroupRanges, false) => {
                &[EconomyStage::ScanOrderRanges, EconomyStage::GroupRangesFill]
            }
            _ => &[],
        }
    }

    pub fn extent(self) -> StageExtent {
        match self {
            EconomyStage::ScanOrderRanges => StageExtent::Workgroup,
            _ => StageExtent::Invocations,
        }
    }
}
