use super::{
    ledgers::{TransitTotal, goods_in_transit},
    *,
};
use bad_econ_core::{
    table,
    table::{At, Ref},
    world::World as CoreWorld,
};
use bad_econ_world::tables::{ActorRow, ActorView, Actors, EachGood, RingSlot};

pub enum RingValidation<'a> {
    All,
    Occupied { changed: Vec<&'a TableStore> },
}

#[table]
pub struct Suspect {
    actor: Ref<Actor>,
}

impl Suspect {
    pub fn listed(device: &Device, actors: &[u32]) -> TableStore {
        TableStore::filled::<Self, SuspectMirror, _>(device, actors, |suspects, row, &actor| {
            suspects.set_actor(row, actor);
        })
    }
}

impl RingValidation<'_> {
    pub(super) fn check(&self, world: &CoreWorld) {
        match self {
            Self::All => {
                world.play().run(track_rings).run(audit_rings);
            }
            Self::Occupied { changed } => {
                changed.iter().for_each(|&suspects| {
                    let beside = world.beside([suspects.clone()]);
                    beside.play().run(track_suspects);
                });
                world.play().run(audit_occupied_rings);
            }
        }
    }
}

#[calculation]
fn add_booked(config: &EconomyConfig, actor: &ActorView, good: u32, total: &mut TransitTotal) {
    let shelf = At::<EachGood>::new(good);
    for slot in 0u32..config.ring {
        let at = At::<RingSlot>::new(slot);
        let amount = actor.shipments[shelf][at];
        let waiting = actor.awaiting_cartage[shelf][at];
        total.add(amount);
        total.add(waiting);
    }
}

#[calculation]
fn audit(config: &EconomyConfig, actor: &ActorView, good: u32, control: &mut [u32]) {
    let mut total = TransitTotal::new();
    add_booked(config, actor, good, &mut total);
    total.check(goods_in_transit(actor, good), control);
}

#[calculation]
fn track(rings: &RingGoods, actor: &ActorView) {
    let mut goods = 0u32;
    for good in 0u32..Good::COUNT as u32 {
        let held = goods_in_transit(actor, good);
        goods |= ((!equal(held, zero())) as u32) << good;
    }
    rings.mark(actor.id().row(), goods);
}

#[bad_econ_core::model]
fn track_rings(actor: &Actor, mut rings: RingGoods) {
    track(&rings, &actor.view());
}

#[bad_econ_core::model]
fn audit_rings(actor: &Actor, good: At<EachGood>, config: EconomyConfig, mut control: Control) {
    audit(&config, &actor.view(), good.index(), &mut control.words);
}

#[bad_econ_core::model]
fn audit_occupied_rings(
    actor: &Actor,
    good: At<EachGood>,
    config: EconomyConfig,
    mut control: Control,
    rings: RingGoods,
) {
    let actor = actor.view();
    let good = good.index();
    let mut total = TransitTotal::new();
    if rings.holds(actor.id().row(), good) {
        add_booked(&config, &actor, good, &mut total);
    }
    total.check(goods_in_transit(&actor, good), &mut control.words);
}

#[bad_econ_core::model]
fn track_suspects(suspect: &Suspect, actors: Actors, mut rings: RingGoods) {
    track(&rings, &actors.at(suspect.actor));
}
