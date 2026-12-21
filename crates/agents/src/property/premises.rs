use crate::*;
use bad_econ_domain::{
    enterprise::EnterpriseState,
    property::{REPAIR_CYCLE_DAYS, REPAIRS_PER_MILLE},
};

#[cube]
fn upkeep(economy: &EconomyView<'_>, firm: u32) -> Ticks {
    let ledger = &economy.ledger;
    let method = ledger.number(Field::PlantMethod, firm);
    let work = crate::firms::installed_units(economy, firm)
        * crate::firms::unit_building(ledger, firm, method);
    ticks(ceildiv(work * REPAIRS_PER_MILLE, POLICY_SCALE), 0)
}

#[cube]
fn occupies(economy: &EconomyView<'_>, firm: u32) -> bool {
    let kind = economy.profiles.at(Ref::new(firm)).kind();
    !kind.is_household() && !kind.produces(Good::Housing) && !kind.produces(Good::Railway)
}

#[cube]
fn expired(economy: &EconomyView<'_>, firm: u32) -> bool {
    occupies(economy, firm)
        && economy.ledger.number(Field::MaintenanceDays, firm) == 0
        && economy
            .ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating)
}

#[cube]
pub fn maintenance_due(economy: &EconomyView<'_>, firm: u32) -> Ticks {
    select(
        expired(economy, firm),
        positive(
            upkeep(economy, firm),
            economy.ledger.value(Field::MaintenanceWork, firm),
        ),
        zero(),
    )
}

#[cube]
pub fn neglected(economy: &EconomyView<'_>, firm: u32) -> bool {
    !equal(maintenance_due(economy, firm), zero())
}

#[cube]
pub fn maintain(economy: &mut EconomyView<'_>, control: &mut [u32], firm: u32) {
    if occupies(&*economy, firm) {
        let due = maintenance_due(&*economy, firm);
        let lapsed = expired(&*economy, firm);
        let ledger = &mut economy.ledger;
        let stock = ledger.value(Field::Construction, firm);
        let work = minimum(due, stock);
        if !equal(work, zero()) {
            ledger.use_input(control, good_word(Good::Construction), firm, stock, work);
            ledger.increase(control, Field::MaintenanceWork, firm, work);
        }
        let complete = lapsed && equal(work, due);
        let days = ledger.number(Field::MaintenanceDays, firm);
        let done = ledger.value(Field::MaintenanceWork, firm);
        ledger.set_number(
            Field::MaintenanceDays,
            firm,
            select(complete, REPAIR_CYCLE_DAYS, max(days, 1) - 1),
        );
        ledger.set(Field::MaintenanceWork, firm, select(complete, zero(), done));
    }
}
