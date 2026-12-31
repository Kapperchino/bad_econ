use super::tables::*;
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::words::*;
use bad_econ_core::{
    model,
    schedule::Series,
    system::RowId,
    table::Ref,
    tally::{Enter, Roll, Shares},
};
use bad_econ_domain::finance::Consent;
use bad_econ_world::institutions::Support;
use bad_econ_world::tables::Actors;

struct Needs;

impl Roll for Needs {}

#[calculation]
fn offered(treasury: Ticks, needs: &Shares<Needs>) -> Ticks {
    minimum(treasury, needs.total())
}

#[model]
pub fn request_support(claimant: &Claimant, actors: Actors, mut needs: Enter<Needs>) {
    let cash = actors.at(claimant.household.target()).cash();
    if claimant.consent.is(Consent::Granted) {
        needs.enter(positive(claimant.target, cash));
    }
}

#[model]
pub fn pay_support(
    id: RowId,
    claimant: &mut Claimant,
    treasuries: Treasurys,
    actors: Actors,
    needs: Shares<Needs>,
) {
    let treasury = treasuries.at(Ref::<Treasury>::new(0u32)).balance();
    let amount = needs.share(id.row, offered(treasury, &needs));
    claimant.granted = amount;
    let payment = Support { amount };
    payment.grant(&mut actors.claim(claimant.household));
}

#[model]
pub fn debit_treasury(treasury: &mut Treasury, needs: Shares<Needs>) {
    let balance = treasury.balance;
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
