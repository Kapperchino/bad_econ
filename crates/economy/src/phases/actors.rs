use super::ActorDay;
use crate::*;
use bad_econ_core::{
    system,
    system::{Clock, Group, Res, ResMut, RowId},
    table::At,
};
use bad_econ_world::{
    configuration::PlanningTables,
    host::{Books, Control},
    tables::{Actor, EachGood, Firm},
};

#[system(over = Actor)]
pub fn plan_production(
    id: RowId,
    mut books: Books,
    mut tables: ResMut<PlanningTables>,
    mut control: Control,
    clock: Clock,
) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).plan_production(
        &mut tables.value.market,
        &mut control.words,
        &mut economy,
    );
}

#[system(over = Actor)]
pub fn finish_work(
    id: RowId,
    mut books: Books,
    tables: Res<MarketTables>,
    mut control: Control,
    clock: Clock,
) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).finish_work(tables.get(), &mut control.words, &mut economy);
}

#[system(over = Actor)]
pub fn produce_batches(id: RowId, mut books: Books, mut control: Control, clock: Clock) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).produce_batches(&mut control.words, &mut economy);
}

#[system(over = Actor)]
pub fn close_production(id: RowId, mut books: Books, mut control: Control, clock: Clock) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).close_production(&mut control.words, &mut economy);
}

#[system(over = Actor)]
pub fn update_accounts(
    id: RowId,
    mut books: Books,
    tables: Res<MarketTables>,
    mut control: Control,
    clock: Clock,
) {
    let mut economy = EconomyView::of(&books);
    ActorDay::new(id.row, clock.day()).update_accounts(
        tables.get(),
        &mut control.words,
        &mut economy,
    );
}

#[system(over = Actor)]
pub fn collect_firm_rent(id: RowId, mut books: Books, mut control: Control) {
    let mut economy = EconomyView::of(&books);
    rent::collect(
        &mut economy,
        &mut control.words,
        id.row,
        rent::Tenants::Firms,
    );
}

#[system(over = Actor)]
pub fn collect_household_rent(id: RowId, mut books: Books, mut control: Control) {
    let mut economy = EconomyView::of(&books);
    rent::collect(
        &mut economy,
        &mut control.words,
        id.row,
        rent::Tenants::Households,
    );
}

#[system(over = Firm, per = EachGood, lanes = Plane)]
pub fn survey_rivals(
    id: RowId,
    good: At<EachGood>,
    mut books: Books,
    tables: Res<PlanningTables>,
    clock: Clock,
    group: Group,
) {
    let firm = books.firm(id.row);
    if !books.actors.kind(firm).is_household() {
        let mut economy = EconomyView::of(&books);
        market::distribution::survey_rivals(
            &mut economy,
            &tables.get().market,
            firm,
            good.index() + 1,
            clock.day(),
            &group,
        );
    }
}
