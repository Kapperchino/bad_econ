use super::tables::*;
use bad_econ_compute::storage::words::*;
use bad_econ_core::{
    schedule::Series,
    system,
    system::RowId,
    table::Ref,
    tally::{Enter, Roll, Shares},
};
use bad_econ_domain::finance::Consent;
use bad_econ_world::institutions::Support;
use bad_econ_world::tables::Actors;
use cubecl::prelude::*;

struct Needs;

impl Roll for Needs {}

#[cube]
fn offered(treasury: Ticks, needs: &Shares<Needs>) -> Ticks {
    minimum(treasury, needs.total())
}

#[system(over = Claimant)]
pub fn request_support(claimant: ClaimantRow, actors: Actors, mut needs: Enter<Needs>) {
    let cash = actors.at(claimant.household().target()).cash();
    if claimant.consent().is(Consent::Granted) {
        needs.enter(positive(claimant.target(), cash));
    }
}

#[system(over = Claimant)]
pub fn pay_support(
    id: RowId,
    mut claimant: ClaimantRow,
    treasuries: Treasurys,
    actors: Actors,
    needs: Shares<Needs>,
) {
    let treasury = treasuries.at(Ref::<Treasury>::new(0u32)).balance();
    let amount = needs.share(id.row, offered(treasury, &needs));
    claimant.set_granted(amount);
    let payment = Support { amount };
    payment.grant(&mut actors.claim(claimant.household()));
}

#[system(over = Treasury)]
pub fn debit_treasury(mut treasury: TreasuryRow, needs: Shares<Needs>) {
    let balance = treasury.balance();
    let payment = Support {
        amount: offered(balance, &needs),
    };
    payment.fund(&mut treasury);
}

pub fn support_households<C>() -> Series<C> {
    Series::of(request_support)
        .then(pay_support)
        .then(debit_treasury)
}
