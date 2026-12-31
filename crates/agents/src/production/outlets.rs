use crate::*;
use bad_econ_core::table::Reading;
use bad_econ_domain::enterprise::EnterpriseModel;
use bad_econ_world::tables::ActorView;

#[calculation]
pub fn sells_direct(profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    let profile = profiles.at(Ref::beside(firm.id()));
    let good = profile.kind().bits();
    select(
        good == good_word(Good::Grain),
        super::farming::sells_direct(profiles, firm, good),
        profile.typical_capacity() >= const { EnterpriseModel::DIRECT_SALE_CAPACITY },
    )
}
