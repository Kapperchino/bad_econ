use super::{Neighbors, close_accounts, close_day, finish_day, plan_day, run_batches};
use crate::{
    market::{eligibility::Marketplace, news::Board, rivals::Contest},
    *,
};
use bad_econ_agents::production::handicrafts::Crafts;
use bad_econ_core::{
    system,
    system::{Clock, Group},
    table::At,
};
use bad_econ_world::{
    host::Control,
    tables::{
        Actor, ActorRow, Actors, Brokers, EachGood, Firm, FirmRow, Firms, Portfolios, Regions,
    },
};

#[system(over = Actor)]
pub fn plan_production(
    mut actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    firms: Firms,
    tables: MarketTables,
    portfolios: Portfolios,
    networks: routing::Networks,
    mut control: Control,
    clock: Clock,
) {
    let mut retail = firms.beside(&actor);
    plan_day(
        &Marketplace::new(&tables, &config, &profiles),
        &portfolios,
        &networks,
        &mut actor,
        &mut retail,
        clock.day(),
        &mut control.words,
    );
}

#[system(over = Actor)]
pub fn finish_work(
    mut actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    regions: Regions,
    board: Board,
    crafts: Crafts,
    mut control: Control,
    clock: Clock,
) {
    let mut retail = firms.beside(&actor);
    finish_day(
        &Marketplace::new(&tables, &config, &profiles),
        &Neighbors::new(&actors, &firms, &regions, &board, &crafts),
        &mut actor,
        &mut retail,
        clock.day(),
        &mut control.words,
    );
}

#[system(over = Actor)]
pub fn produce_batches(mut row: ActorRow, config: EconomyConfig) {
    run_batches(&config, &mut row);
}

#[system(over = Actor)]
pub fn close_production(
    mut actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
    clock: Clock,
) {
    close_day(
        &config,
        &profiles,
        &mut actor,
        clock.day(),
        &mut control.words,
    );
}

#[system(over = Actor)]
pub fn update_accounts(
    mut actor: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    firms: Firms,
    tables: MarketTables,
    mut control: Control,
    clock: Clock,
) {
    let mut retail = firms.beside(&actor);
    close_accounts(
        &Marketplace::new(&tables, &config, &profiles),
        &mut actor,
        &mut retail,
        clock.day(),
        &mut control.words,
    );
}

#[system(over = Actor)]
pub fn collect_firm_rent(
    mut firm: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
) {
    let landlord = rent::landlord_of(&actors, &firm.view());
    rent::settle_rent(
        &config,
        &profiles,
        &mut firm,
        &landlord,
        rent::Tenants::Firms,
        &mut control.words,
    );
}

#[system(over = Actor)]
pub fn collect_household_rent(
    mut household: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
) {
    let landlord = rent::landlord_of(&actors, &household.view());
    rent::settle_rent(
        &config,
        &profiles,
        &mut household,
        &landlord,
        rent::Tenants::Households,
        &mut control.words,
    );
}

#[system(over = Firm, per = EachGood, lanes = Plane)]
pub fn survey_rivals(
    row: ActorRow,
    mut retail: FirmRow,
    good: At<EachGood>,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    brokers: Brokers,
    clock: Clock,
    group: Group,
) {
    if !profiles.at(Ref::beside(row.id())).kind().is_household() {
        let contest = Contest::new(&config, &profiles, &actors, &firms, &brokers);
        market::distribution::survey_rivals(
            &contest,
            row.view(),
            &mut retail,
            good.index() + 1,
            clock.day(),
            &group,
        );
    }
}
