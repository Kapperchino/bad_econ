use crate::*;
use bad_econ_core::table::Reading;
use bad_econ_domain::enterprise::EnterpriseModel;

#[cube]
pub fn sells_direct(ledger: &Ledger<'_>, profiles: &Profiles<Reading>, firm: u32) -> bool {
    let profile = profiles.at(Ref::new(firm));
    let good = profile.kind().bits();
    select(
        good == good_word(Good::Grain),
        super::farming::FarmSite::new(firm, good).sells_direct(ledger),
        profile.capacity() >= comptime!(EnterpriseModel::DIRECT_SALE_CAPACITY),
    )
}
