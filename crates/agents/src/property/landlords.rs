use super::{
    lettings::{Rents, gather_rents, let_homes},
    premises,
};
use crate::*;
use bad_econ_core::{
    schedule::{Gating, HostStage, Schedule, Series},
    system,
    tally::Sums,
};
use bad_econ_domain::property::CONSTRUCTION_WORK_PER_PLOT;
use bad_econ_world::{
    business::{construction_commitment, construction_price, cost, expands, operating},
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
    let mut firm = actors.claim(landlord.firm());
    let housing = good_word(Good::Housing);
    let expired = firm.inventory(each_good(housing));
    use_input(&mut firm, housing, expired, expired);
    let days = firm.maintenance_days().extract(LOW_WORD);
    let operating = operating(&firm.view());
    let open = operating && (days > 0 || config.household_rent > 0);
    let supply = select(open, homes(&firm.view()), zero());
    firm.set_maintenance_days(ticks(select(operating, max(days, 1) - 1, days), 0));
    firm.set_inventory(each_good(housing), supply);
    firm.add_produced(supply);
    firm.add_unscaled_produced(supply);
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
    let control = &mut control.words;
    let collected = rents.amount(firm.id().row() - config.first_firm);
    firm.add_cash(collected);
    firm.add_rental_income(collected);
    let cash = firm.cash();
    let revenue = minus(firm.rental_income(), firm.business_opening_rent());
    firm.set_business_closing_cash(cash);
    firm.set_business_revenue(revenue);
    let book = ServiceBook::new(homes(&firm.view()), firm.sales(), turned_away(&firm.view()));
    book.reprice(&tables, &config, &mut firm, control);
    let upkeep = upkeep_cost(&config, &firm.view(), control);
    develop_homes(&regions, &config, &profiles, &mut firm, upkeep);
    let commitment = cost(&config, construction_commitment(&firm.view()));
    firm.set_operating_reserve(plus(upkeep, commitment).record(control));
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
            HostStage::open(|context: &mut C| let_homes(context.economy())),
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
        premises::lapsed(firm),
        positive(maintenance(config, firm), firm.maintenance_work()),
        zero(),
    )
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
    let plot_cost = cost(config, CONSTRUCTION_WORK_PER_PLOT);
    let committed = cost(config, construction_commitment(&built));
    let available = positive(positive(built.cash(), upkeep), committed);
    let affordable = minimum(
        bounded_product_ratio(available, ticks(1, 0), maximum(plot_cost, ticks(1, 0))),
        ticks(wanted, 0),
    )
    .extract(LOW_WORD);
    let owner = profiles.at(Ref::beside(built.id())).owner().row();
    let willing = expands(config, profiles, &built)
        && operating(&built)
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
