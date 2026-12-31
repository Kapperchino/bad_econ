use bad_econ_core::model::prelude::*;
use bad_econ_core::{fault::CheckedAmounts, storage::words::*};
use bad_econ_domain::finance::FINANCE_SCALE;

#[value]
#[derive(Clone, Copy)]
pub(super) struct CreditTerms {
    pub requested: Ticks,
    pub term: u32,
    pub rate: u32,
    pub surplus: Ticks,
    pub debt_service: Ticks,
    pub service_fraction: u32,
    pub advance: u32,
    pub collateral: Ticks,
    pub secured: Ticks,
}

#[value]
#[derive(Clone, Copy)]
pub(super) struct CreditCapacity {
    pub equity: Ticks,
    pub minimum_capital: u32,
    pub risk_assets: Ticks,
    pub risk_weight: u32,
    pub liquidity: Ticks,
}

#[calculation]
impl CreditTerms {
    pub(super) fn limit(&self, capacity: &CreditCapacity, checks: &mut CheckedAmounts) -> Ticks {
        let service = positive(
            checks.take(times(self.surplus, self.service_fraction)),
            checks.take(times(self.debt_service, FINANCE_SCALE)),
        );
        let service_cap = checks.take(ratio(
            service,
            self.term,
            FINANCE_SCALE + self.rate * self.term,
        ));
        let collateral_cap = divide(
            positive(
                checks.take(times(self.collateral, self.advance)),
                checks.take(times(self.secured, FINANCE_SCALE)),
            ),
            FINANCE_SCALE,
        );
        let total_risk_capacity = checks.take(ratio(
            capacity.equity,
            FINANCE_SCALE,
            capacity.minimum_capital,
        ));
        let capital_cap = checks.take(ratio(
            positive(total_risk_capacity, capacity.risk_assets),
            FINANCE_SCALE,
            capacity.risk_weight,
        ));
        minimum(
            minimum(
                minimum(minimum(self.requested, service_cap), collateral_cap),
                capital_cap,
            ),
            capacity.liquidity,
        )
    }
}
