use bad_econ_domain::{Identity, enterprise::OwnershipShare};

pub(super) const SHARE_UNITS: u32 = 1_000_000;

pub(super) struct SharePayment {
    pub household: Identity,
    pub amount: u64,
}

pub(super) struct RemainingShare {
    pub household: Identity,
    units: u32,
    remaining: u64,
}

impl RemainingShare {
    pub fn portion(&self, balance: u64) -> u64 {
        (u128::from(balance) * u128::from(self.units) / u128::from(self.remaining)) as u64
    }
}

pub(super) struct ProRata<'a> {
    shares: &'a [OwnershipShare],
}

impl<'a> ProRata<'a> {
    pub fn new(shares: &'a [OwnershipShare]) -> Self {
        Self { shares }
    }

    pub fn cumulative_floor(&self, total: u64) -> impl Iterator<Item = SharePayment> + 'a {
        self.shares
            .iter()
            .scan((0u64, 0u64), move |(units, paid), share| {
                *units += u64::from(share.units);
                let cumulative =
                    (u128::from(total) * u128::from(*units) / u128::from(SHARE_UNITS)) as u64;
                let amount = cumulative - *paid;
                *paid = cumulative;
                Some(SharePayment {
                    household: share.household,
                    amount,
                })
            })
    }

    pub fn remaining_floor(&self) -> impl Iterator<Item = RemainingShare> + 'a {
        self.shares
            .iter()
            .scan(u64::from(SHARE_UNITS), |remaining, share| {
                let portion = RemainingShare {
                    household: share.household,
                    units: share.units,
                    remaining: *remaining,
                };
                *remaining -= u64::from(share.units);
                Some(portion)
            })
    }
}
