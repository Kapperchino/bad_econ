use super::distribution;
use crate::*;
use bad_econ_compute::Device;
use bad_econ_core::{
    system,
    system::{Config, RowId},
    table,
    table::{Ref, TableName, Unique},
    world::{TableStore, World as CoreWorld},
};
use bad_econ_world::{
    host::{Books, Control},
    tables::{Actor, LaterActor},
    world::World,
};

#[table]
pub struct Refusal {
    units: Ticks,
}

#[cube]
pub(super) fn turn_away(refusals: &Refusals, seller: u32, units: u32) {
    let row = Ref::<Refusal>::new(seller);
    let mut refusal = refusals.claim(Unique::<Refusal>::assume(row));
    let refused = plus(refusal.units(), ticks(units, 0)).value;
    refusal.set_units(refused);
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum StapleRequests {
    Observed,
    Unobserved,
}

impl StapleRequests {
    pub fn of(stores: StoreNetwork, market: MarketFlag) -> Self {
        match (stores, market) {
            (
                StoreNetwork::Separate,
                MarketFlag::Household | MarketFlag::Input(InputMarket::Flour),
            ) => Self::Observed,
            _ => Self::Unobserved,
        }
    }
}

pub fn apply(world: &World) {
    world.play().run(apply_feedback);
}

pub fn record_orders(world: &World, parameters: &EconomyParameters) {
    world
        .play()
        .supply::<EconomyParameters>(|| parameters.launch())
        .run(record_retail_orders);
}

#[system(over = Actor)]
fn apply_feedback(id: RowId, mut books: Books, refusals: Refusals) {
    let refused = refusals.at(Ref::<Refusal>::new(id.row)).units();
    Ledger::new(&books.words, &books.config).set(Field::Unfilled, id.row, refused);
}

#[system(over = LaterActor)]
fn record_retail_orders(
    id: RowId,
    mut books: Books,
    mut control: Control,
    terms: Config<EconomyParameters>,
    refusals: Refusals,
) {
    distribution::record(
        &mut EconomyView::of(&books),
        &refusals,
        &mut control.words,
        terms.value.traded_good(),
        books.later(id.row),
    );
}

pub fn table(device: &Device, actors: usize) -> TableStore {
    TableStore::cleared::<Refusal>(device, actors)
}

pub fn clear(world: &CoreWorld) {
    world.device.clear(&world.table(Refusal::NAME).buffer);
}
