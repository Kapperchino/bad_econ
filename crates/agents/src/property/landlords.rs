use super::lettings::{self, Rents, gather_rents};
use crate::*;
use bad_econ_core::{
    schedule::{Gating, HostStage, Schedule, Series},
    system,
    system::RowId,
    tally::Sums,
};
use bad_econ_domain::property::{CONSTRUCTION_WORK_PER_PLOT, REPAIR_CYCLE_DAYS};
use bad_econ_world::{
    host::{Books, Control},
    service::ServiceBook,
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, Landlord, LandlordRow, Regions, Tenant, TenantRow},
};

#[system(over = Actor)]
fn reset_rentals(id: RowId, mut books: Books) {
    if !books.profiles.at(Ref::new(id.row)).kind().is_household() {
        let mut ledger = Ledger::new(&books.words, &books.config);
        ledger.set_number(Field::HousingAvailable, id.row, 0);
        ledger.set_number(Field::Landlord, id.row, 0);
    }
}

#[system(over = Landlord)]
fn open_rentals(landlord: LandlordRow, mut books: Books, mut control: Control) {
    let mut ledger = Ledger::new(&books.words, &books.config);
    Building::of(&landlord).open(&mut control.words, &mut ledger);
}

#[system(over = Tenant)]
fn register_premises(tenant: TenantRow, mut books: Books) {
    let actor = tenant.actor().row();
    if !books.profiles.at(Ref::new(actor)).kind().is_household() {
        let landlord = tenant.landlord().row() + 1;
        Ledger::new(&books.words, &books.config).set_number(Field::Landlord, actor, landlord);
    }
}

#[system(over = Landlord)]
fn settle_rentals(
    landlord: LandlordRow,
    mut books: Books,
    mut control: Control,
    tables: MarketTables,
    regions: Regions,
    rents: Sums<Rents>,
) {
    let mut economy = EconomyView::of(&books);
    let building = Building::of(&landlord);
    let collected = rents.amount(building.firm - books.config.first_firm);
    building.close(
        &tables,
        &regions,
        &mut control.words,
        &mut economy,
        collected,
    );
}

fn letting<C: Hosted>(context: &C) -> Gating {
    match context.economy().config().rental_businesses {
        0 => Gating::Skip,
        _ => Gating::Run,
    }
}

pub fn schedule_rentals<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage("reset_rentals", reset_rentals)
        .within(Phase::Observation, Slot::Main)
        .when(letting)
        .stage("open_rentals", open_rentals)
        .within(Phase::Observation, Slot::Main)
        .when(letting)
        .stage("register_premises", register_premises)
        .within(Phase::Observation, Slot::Main)
        .when(letting)
        .stage(
            "let_homes",
            HostStage::open(|context: &mut C| {
                let world = context.economy();
                lettings::let_homes(world, world.scenario.config().seed as u32)
            }),
        )
        .within(Phase::Observation, Slot::Main)
        .when(letting);
}

pub fn schedule_settlement<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "settle_rentals",
            Series::of(gather_rents).then(settle_rentals),
        )
        .within(Phase::AccountsDecisions, Slot::Main)
        .when(letting);
}

#[cube]
fn maintenance(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    let built = ledger.number(Field::OccupiedPlots, firm);
    let rented = ceildiv(
        ledger.number(Field::Sales, firm),
        max(ledger.number(Field::OutputTicks, firm), 1),
    );
    let plots = select(ledger.config.household_rent > 0, min(built, rented), built);
    times32(plots, ledger.number(Field::FirstInputTicks, firm))
}

#[cube]
fn upkeep_cost(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
    times(
        maintenance(ledger, firm),
        firms::construction_price(ledger.config),
    )
    .record(control)
}

#[cube]
pub fn maintenance_due(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    select(
        maintenance_expired(ledger, firm),
        positive(
            maintenance(ledger, firm),
            ledger.value(Field::MaintenanceWork, firm),
        ),
        zero(),
    )
}

#[cube]
fn maintenance_expired(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger.number(Field::MaintenanceDays, firm) == 0
        && ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating)
}

#[cube]
pub(super) fn maintain(ledger: &mut Ledger<'_>, control: &mut [u32], firm: u32) {
    let due = maintenance_due(&*ledger, firm);
    let stock = ledger.value(Field::Construction, firm);
    let work = minimum(due, stock);
    if !equal(work, zero()) {
        ledger.use_input(control, good_word(Good::Construction), firm, stock, work);
        ledger.increase(control, Field::MaintenanceWork, firm, work);
    }
    if maintenance_expired(&*ledger, firm) && equal(work, due) {
        ledger.set_number(Field::MaintenanceDays, firm, REPAIR_CYCLE_DAYS);
        ledger.set(Field::MaintenanceWork, firm, zero());
    }
}

#[cube]
fn homes(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    times32(
        ledger.number(Field::OccupiedPlots, firm),
        ledger.number(Field::OutputTicks, firm),
    )
}

#[cube]
fn turned_away(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    positive(
        ledger.value(Field::Demand, firm),
        ledger.value(Field::Sales, firm),
    )
}

#[cube]
pub(super) fn rental_units(economy: &EconomyView<'_>, tenant: u32) -> u32 {
    let renter = economy.profiles.at(Ref::new(tenant)).kind().is_household()
        && economy.ledger.number(Field::LandPlots, tenant) == 0
        && economy.ledger.number(Field::LivingMembers, tenant) > 0;
    select(
        renter,
        crate::households::consumers(&economy.ledger, tenant),
        0,
    )
}

#[derive(CubeType)]
struct Building {
    firm: u32,
}

#[cube]
impl Building {
    fn of(landlord: &LandlordRow) -> Building {
        Building {
            firm: landlord.firm().row(),
        }
    }

    fn open(&self, control: &mut [u32], ledger: &mut Ledger<'_>) {
        let firm = self.firm;
        let expired = ledger.value(Field::Housing, firm);
        ledger.use_input(control, good_word(Good::Housing), firm, expired, expired);
        let days = ledger.number(Field::MaintenanceDays, firm);
        let operating = ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating);
        let open = operating && (days > 0 || ledger.config.household_rent > 0);
        let supply = select(open, homes(&*ledger, firm), zero());
        ledger.set_number(
            Field::MaintenanceDays,
            firm,
            select(operating && days > 0, max(days, 1) - 1, days),
        );
        ledger.set(Field::Housing, firm, supply);
        ledger.increase(control, Field::Produced, firm, supply);
        ledger.increase(control, Field::UnscaledProduced, firm, supply);
    }

    fn close(
        &self,
        tables: &MarketTables,
        regions: &Regions,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        collected: Ticks,
    ) {
        let firm = self.firm;
        economy
            .ledger
            .increase(control, Field::Cash, firm, collected);
        economy
            .ledger
            .increase(control, Field::RentalIncome, firm, collected);
        let cash = economy.ledger.value(Field::Cash, firm);
        let revenue = minus(
            economy.ledger.value(Field::RentalIncome, firm),
            economy.ledger.value(Field::BusinessOpeningRent, firm),
        );
        economy.ledger.set(Field::BusinessClosingCash, firm, cash);
        economy.ledger.set(Field::BusinessRevenue, firm, revenue);
        ServiceBook::new(
            homes(&economy.ledger, firm),
            economy.ledger.value(Field::Sales, firm),
            turned_away(&economy.ledger, firm),
        )
        .reprice(tables, &mut economy.ledger, control, firm);
        let upkeep = upkeep_cost(&economy.ledger, control, firm);
        self.develop(economy, regions, upkeep);
        let price = firms::construction_price(economy.ledger.config);
        let reserve = plus(
            upkeep,
            times32(
                crate::firms::construction_commitment(&economy.ledger, firm),
                price,
            ),
        )
        .record(control);
        economy.ledger.set(Field::OperatingReserve, firm, reserve);
    }

    fn develop(&self, economy: &mut EconomyView<'_>, regions: &Regions, upkeep: Ticks) {
        let firm = self.firm;
        let config = economy.ledger.config;
        let site = property::PropertySite::new(firm);
        let ledger = &economy.ledger;
        let per_plot = max(ledger.number(Field::OutputTicks, firm), 1);
        let underway = (ledger.number(Field::RequestedPlots, firm)
            + ledger.number(Field::ReservedPlots, firm))
            * per_plot;
        let turned_away = turned_away(ledger, firm).extract(LOW_WORD);
        let wanted = ceildiv(turned_away - min(turned_away, underway), per_plot);
        let price = firms::construction_price(config);
        let cost = times32(CONSTRUCTION_WORK_PER_PLOT, price);
        let committed = times32(crate::firms::construction_commitment(ledger, firm), price);
        let available = positive(positive(ledger.value(Field::Cash, firm), upkeep), committed);
        let affordable = minimum(
            bounded_product_ratio(available, ticks(1, 0), maximum(cost, ticks(1, 0))),
            ticks(wanted, 0),
        )
        .extract(LOW_WORD);
        let owner = economy.profiles.at(Ref::new(firm)).owner().row();
        let willing = enterprises::expands(&*economy, firm)
            && ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
            && equal(maintenance_due(ledger, firm), zero())
            && site.authorized(ledger, regions, owner);
        let plots = select(willing, affordable, 0u32);
        if plots > 0 {
            let reserved = economy.ledger.number(Field::ReservedPlots, firm);
            site.extend_construction(economy, plots, plots * CONSTRUCTION_WORK_PER_PLOT);
            if comptime!(config.property == PropertyModel::Implicit) {
                economy
                    .ledger
                    .set_number(Field::ReservedPlots, firm, reserved + plots);
            }
        }
    }
}
