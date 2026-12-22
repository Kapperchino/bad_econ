use super::lettings::{self, Rents, gather_rents};
use crate::*;
use bad_econ_core::{
    schedule::{Gating, HostStage, Schedule, Series},
    system,
    tally::Sums,
};
use bad_econ_domain::property::{CONSTRUCTION_WORK_PER_PLOT, REPAIR_CYCLE_DAYS};
use bad_econ_world::{
    business::{construction_commitment, construction_price, expands},
    host::Control,
    service::ServiceBook,
    stock::{each_good, use_input},
    subsystem::{Hosted, Placed, Slot},
    tables::{
        Actor, ActorRow, ActorView, Actors, Landlord, LandlordRow, Regions, Tenant, TenantRow,
    },
};

#[system(over = Actor)]
fn reset_rentals(mut row: ActorRow, profiles: Profiles<Reading>) {
    if !profiles.at(Ref::beside(row.id())).kind().is_household() {
        row.set_housing_available(zero());
        row.set_landlord(zero());
    }
}

#[system(over = Landlord)]
fn open_rentals(landlord: LandlordRow, config: EconomyConfig, actors: Actors) {
    open_homes(&config, &mut actors.claim(landlord.firm()));
}

#[system(over = Tenant)]
fn register_premises(tenant: TenantRow, profiles: Profiles<Reading>, actors: Actors) {
    let mut occupant = actors.claim(tenant.actor());
    if !profiles
        .at(Ref::beside(occupant.id()))
        .kind()
        .is_household()
    {
        occupant.set_landlord(ticks(tenant.landlord().row() + 1, 0));
    }
}

#[system(over = Landlord)]
fn settle_rentals(
    landlord: LandlordRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    tables: MarketTables,
    regions: Regions,
    rents: Sums<Rents>,
) {
    let mut firm = actors.claim(landlord.firm());
    let collected = rents.amount(firm.id().row() - config.first_firm);
    close_homes(
        &tables,
        &regions,
        &config,
        &profiles,
        &mut firm,
        collected,
        &mut control.words,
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
fn maintenance(config: &EconomyConfig, firm: &ActorView) -> Ticks {
    let built = firm.occupied_plots().extract(LOW_WORD);
    let rented = ceildiv(
        firm.sales().extract(LOW_WORD),
        max(firm.output_ticks().extract(LOW_WORD), 1),
    );
    let plots = select(config.household_rent > 0, min(built, rented), built);
    times32(plots, firm.first_input_ticks().extract(LOW_WORD))
}

#[cube]
fn upkeep_cost(config: &EconomyConfig, firm: &ActorView, control: &mut [u32]) -> Ticks {
    times(maintenance(config, firm), construction_price(config)).record(control)
}

#[cube]
pub fn maintenance_due(config: &EconomyConfig, firm: &ActorView) -> Ticks {
    select(
        maintenance_expired(firm),
        positive(maintenance(config, firm), firm.maintenance_work()),
        zero(),
    )
}

#[cube]
fn maintenance_expired(firm: &ActorView) -> bool {
    firm.maintenance_days().extract(LOW_WORD) == 0
        && firm
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating)
}

#[cube]
pub(super) fn maintain(config: &EconomyConfig, firm: &mut ActorRow) {
    let due = maintenance_due(config, &firm.view());
    let stock = firm.inventory(each_good(good_word(Good::Construction)));
    let work = minimum(due, stock);
    if !equal(work, zero()) {
        use_input(firm, good_word(Good::Construction), stock, work);
        firm.add_maintenance_work(work);
    }
    if maintenance_expired(&firm.view()) && equal(work, due) {
        firm.set_maintenance_days(ticks(REPAIR_CYCLE_DAYS, 0));
        firm.set_maintenance_work(zero());
    }
}

#[cube]
fn homes(firm: &ActorView) -> Ticks {
    times32(
        firm.occupied_plots().extract(LOW_WORD),
        firm.output_ticks().extract(LOW_WORD),
    )
}

#[cube]
fn turned_away(firm: &ActorView) -> Ticks {
    positive(firm.demand(), firm.sales())
}

#[cube]
pub(super) fn rental_units(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    tenant: &ActorView,
) -> u32 {
    let renter = profiles.at(Ref::beside(tenant.id())).kind().is_household()
        && tenant.land_plots().extract(LOW_WORD) == 0
        && tenant.living_members().extract(LOW_WORD) > 0;
    select(renter, households::consumers(config, tenant), 0)
}

#[cube]
fn open_homes(config: &EconomyConfig, firm: &mut ActorRow) {
    let housing = each_good(good_word(Good::Housing));
    let expired = firm.inventory(housing);
    use_input(firm, good_word(Good::Housing), expired, expired);
    let days = firm.maintenance_days().extract(LOW_WORD);
    let operating = firm
        .code::<EnterpriseState>()
        .is(EnterpriseState::Operating);
    let open = operating && (days > 0 || config.household_rent > 0);
    let supply = select(open, homes(&firm.view()), zero());
    firm.set_maintenance_days(ticks(
        select(operating && days > 0, max(days, 1) - 1, days),
        0,
    ));
    firm.set_inventory(housing, supply);
    firm.add_produced(supply);
    firm.add_unscaled_produced(supply);
}

#[cube]
fn close_homes(
    tables: &MarketTables,
    regions: &Regions,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    collected: Ticks,
    control: &mut [u32],
) {
    firm.add_cash(collected);
    firm.add_rental_income(collected);
    let cash = firm.cash();
    let revenue = minus(firm.rental_income(), firm.business_opening_rent());
    firm.set_business_closing_cash(cash);
    firm.set_business_revenue(revenue);
    let book = ServiceBook::new(homes(&firm.view()), firm.sales(), turned_away(&firm.view()));
    book.reprice(tables, config, firm, control);
    let upkeep = upkeep_cost(config, &firm.view(), control);
    develop_homes(regions, config, profiles, firm, upkeep);
    let price = construction_price(config);
    let reserve = plus(
        upkeep,
        times32(construction_commitment(&firm.view()), price),
    )
    .record(control);
    firm.set_operating_reserve(reserve);
}

#[cube]
fn develop_homes(
    regions: &Regions,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    upkeep: Ticks,
) {
    let built = firm.view();
    let per_plot = max(built.output_ticks().extract(LOW_WORD), 1);
    let underway = (built.requested_plots().extract(LOW_WORD)
        + built.reserved_plots().extract(LOW_WORD))
        * per_plot;
    let turned_away = turned_away(&built).extract(LOW_WORD);
    let wanted = ceildiv(turned_away - min(turned_away, underway), per_plot);
    let price = construction_price(config);
    let cost = times32(CONSTRUCTION_WORK_PER_PLOT, price);
    let committed = times32(construction_commitment(&built), price);
    let available = positive(positive(built.cash(), upkeep), committed);
    let affordable = minimum(
        bounded_product_ratio(available, ticks(1, 0), maximum(cost, ticks(1, 0))),
        ticks(wanted, 0),
    )
    .extract(LOW_WORD);
    let owner = profiles.at(Ref::beside(built.id())).owner().row();
    let willing = expands(config, profiles, &built)
        && built
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating)
        && equal(maintenance_due(config, &built), zero())
        && property::authorized(config, regions, &built, owner);
    let plots = select(willing, affordable, 0u32);
    if plots > 0 {
        let reserved = firm.reserved_plots().extract(LOW_WORD);
        property::extend_construction(
            config,
            profiles,
            firm,
            plots,
            plots * CONSTRUCTION_WORK_PER_PLOT,
        );
        if comptime!(config.property == PropertyModel::Implicit) {
            firm.set_reserved_plots(ticks(reserved + plots, 0));
        }
    }
}
