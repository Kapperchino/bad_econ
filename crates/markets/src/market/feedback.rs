use super::{distribution, news::Sourcing};
use crate::*;
use bad_econ_compute::Device;
use bad_econ_core::{
    system,
    system::Config,
    table::{Ref, Unique},
    world::{TableStore, World as CoreWorld},
};
use bad_econ_world::{
    host::Control,
    tables::{
        Actor, ActorRow, Consultation, Dealing, Firms, LaterActor, LocalMarket, Refusal, Refusals,
    },
    world::World,
};

#[cube]
pub(super) fn turn_away(refusals: &Refusals, seller: u32, units: u32, orders: u32) {
    let row = Ref::<Refusal>::new(seller);
    let mut refusal = refusals.claim(Unique::<Refusal>::assume(row));
    let refused = plus(refusal.units(), ticks(units, 0)).value;
    refusal.set_units(refused);
    refusal.add_orders(orders);
}

#[cube]
pub fn serve(refusals: &Refusals, seller: u32, orders: u32) {
    let row = Ref::<Refusal>::new(seller);
    refusals
        .claim(Unique::<Refusal>::assume(row))
        .add_served(orders);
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
    world.play().tune(*parameters).run(record_retail_orders);
}

#[system(over = Actor)]
fn apply_feedback(mut actor: ActorRow, refusals: Refusals) {
    let refused = refusals.at(Ref::<Refusal>::beside(actor.id())).units();
    actor.set_unfilled(refused);
}

#[system(over = LaterActor)]
fn record_retail_orders(
    mut seller: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    firms: Firms,
    mut control: Control,
    terms: Config<EconomyParameters>,
    refusals: Refusals,
) {
    let mut retail = firms.beside(&seller);
    distribution::record(
        &config,
        &profiles,
        &refusals,
        &mut seller,
        &mut retail,
        terms.value.traded_good(),
        &mut control.words,
    );
}

pub fn tables(device: &Device, actors: usize) -> [TableStore; 2] {
    [
        TableStore::cleared::<Refusal>(device, actors),
        TableStore::cleared::<Consultation>(device, actors),
    ]
}

pub fn clear(world: &CoreWorld) {
    world.clear::<Refusal>();
    world.clear::<Consultation>();
    world.clear::<LocalMarket>();
    world.clear::<Sourcing>();
    world.clear::<Dealing>();
}
