use crate::*;
use bad_econ_domain::{
    enterprise::EnterpriseState,
    property::{REPAIR_CYCLE_DAYS, REPAIRS_PER_MILLE},
};
use bad_econ_world::{
    business::{installed_units, unit_building},
    stock::{each_good, use_input},
    tables::{ActorRow, ActorView},
};

#[cube]
fn upkeep(profiles: &Profiles<Reading>, firm: &ActorView) -> Ticks {
    let method = firm.plant_method().extract(LOW_WORD);
    let work = installed_units(profiles, firm) * unit_building(firm, method);
    ticks(ceildiv(work * REPAIRS_PER_MILLE, POLICY_SCALE), 0)
}

#[cube]
fn occupies(profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    let kind = profiles.at(Ref::beside(firm.id())).kind();
    !kind.is_household() && !kind.produces(Good::Housing) && !kind.produces(Good::Railway)
}

#[cube]
fn expired(profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    occupies(profiles, firm)
        && firm.maintenance_days().extract(LOW_WORD) == 0
        && firm
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating)
}

#[cube]
pub fn maintenance_due(profiles: &Profiles<Reading>, firm: &ActorView) -> Ticks {
    select(
        expired(profiles, firm),
        positive(upkeep(profiles, firm), firm.maintenance_work()),
        zero(),
    )
}

#[cube]
pub fn neglected(profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    !equal(maintenance_due(profiles, firm), zero())
}

#[cube]
pub fn maintain(profiles: &Profiles<Reading>, firm: &mut ActorRow) {
    if occupies(profiles, &firm.view()) {
        let due = maintenance_due(profiles, &firm.view());
        let lapsed = expired(profiles, &firm.view());
        let construction = each_good(good_word(Good::Construction));
        let stock = firm.inventory(construction);
        let work = minimum(due, stock);
        if !equal(work, zero()) {
            use_input(firm, good_word(Good::Construction), stock, work);
            firm.add_maintenance_work(work);
        }
        let complete = lapsed && equal(work, due);
        let days = firm.maintenance_days().extract(LOW_WORD);
        let done = firm.maintenance_work();
        firm.set_maintenance_days(ticks(
            select(complete, REPAIR_CYCLE_DAYS, max(days, 1) - 1),
            0,
        ));
        firm.set_maintenance_work(select(complete, zero(), done));
    }
}
