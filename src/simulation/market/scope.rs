use crate::simulation::economy::policy::RETAINED_LABOR_ROUND;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SubmissionScope {
    SingleInput,
    SellerRecovery { capacity: usize },
    PrepareOrders,
    FullMarket,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Preparation {
    First,
    Repeat,
    RetainedLabor,
}

impl Preparation {
    pub(super) fn new(market: crate::domain::Market, round: usize) -> Self {
        match (market, round) {
            (crate::domain::Market::Labor, RETAINED_LABOR_ROUND) => Self::RetainedLabor,
            (_, 0) => Self::First,
            _ => Self::Repeat,
        }
    }
}
