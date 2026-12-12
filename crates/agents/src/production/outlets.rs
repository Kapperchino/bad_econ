use crate::*;
use bad_econ_domain::enterprise::EnterpriseModel;

#[cube]
pub fn sells_direct(ledger: &Ledger<'_>, actors: &ActorTable, firm: u32) -> bool {
    let good = actors.kind(firm).bits();
    select(
        good == good_word(Good::Grain),
        super::farming::FarmSite::new(firm, good).sells_direct(ledger),
        actors.capacity(firm) >= comptime!(EnterpriseModel::DIRECT_SALE_CAPACITY),
    )
}
