use crate::*;
use bad_econ_domain::property::{REPAIR_CYCLE_DAYS, REPAIRS_PER_MILLE};
use bad_econ_world::{
    business::{installed_units, operating, unit_building},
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
pub(super) fn lapsed(firm: &ActorView) -> bool {
    firm.maintenance_days().extract(LOW_WORD) == 0 && operating(firm)
}

#[cube]
pub(super) fn repair(firm: &mut ActorRow, due: Ticks) -> bool {
    let construction = good_word(Good::Construction);
    let stock = firm.inventory(each_good(construction));
    let work = minimum(due, stock);
    let complete = lapsed(&firm.view()) && equal(work, due);
    if !equal(work, zero()) {
        use_input(firm, construction, stock, work);
        firm.add_maintenance_work(work);
    }
    if complete {
        firm.set_maintenance_days(ticks(REPAIR_CYCLE_DAYS, 0));
        firm.set_maintenance_work(zero());
    }
    complete
}

#[cube]
pub fn maintenance_due(profiles: &Profiles<Reading>, firm: &ActorView) -> Ticks {
    select(
        occupies(profiles, firm) && lapsed(firm),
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
        let days = firm.maintenance_days().extract(LOW_WORD);
        let due = maintenance_due(profiles, &firm.view());
        let repaired = repair(firm, due);
        if !repaired {
            firm.set_maintenance_days(ticks(max(days, 1) - 1, 0));
        }
    }
}
