use super::{
    ledgers::{TransitTotal, goods_in_transit},
    *,
};
use bad_econ_core::{
    table,
    table::{At, Ref},
    world::{Footprint, World as CoreWorld},
};
use bad_econ_world::tables::{ActorRow, ActorView, Actors, EachGood, RingSlot, Rings, actor};

pub enum RingValidation<'a> {
    All,
    Occupied,
    Unchanged,
    Selected(&'a TableStore),
    Changed {
        entries: &'a TableStore,
        settlements: &'a TableStore,
    },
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
                world.retrace::<Rings>();
                world.play().run(track_rings).run(audit_rings);
            }
            Self::Occupied => {
                world.retrace::<Rings>();
                world.play().run(audit_occupied_rings);
            }
            Self::Unchanged => (),
            Self::Selected(actors) => check_suspects(world, actors),
            Self::Changed {
                entries,
                settlements,
            } => {
                check_suspects(world, entries);
                check_suspects(world, settlements);
            }
        }
    }
}

fn check_suspects(world: &CoreWorld, suspects: &TableStore) {
    world
        .beside([suspects.clone()])
        .play()
        .run(track_suspects)
        .run(audit_suspects);
}

#[derive(CubeType)]
struct Ring {
    good: u32,
}

#[cube]
impl Ring {
    fn add_booked(
        &self,
        config: &EconomyConfig,
        actor: &ActorView,
        total: &mut TransitTotal,
        marks: &mut Footprint<Rings>,
    ) {
        let good = At::<EachGood>::new(self.good);
        let row = actor.id().row();
        for slot in 0u32..config.ring {
            let at = At::<RingSlot>::new(slot);
            let amount = actor.shipments(good, at);
            let waiting = actor.awaiting_cartage(good, at);
            let key = self.good * config.ring + slot;
            marks.mark::<actor::shipments>(row, key, !equal(amount, zero()));
            marks.mark::<actor::awaiting_cartage>(row, key, !equal(waiting, zero()));
            total.add(amount);
            total.add(waiting);
        }
    }

    fn audit(
        &self,
        config: &EconomyConfig,
        actor: &ActorView,
        control: &mut [u32],
        marks: &mut Footprint<Rings>,
    ) {
        let mut total = TransitTotal::new();
        self.add_booked(config, actor, &mut total, marks);
        total.check(goods_in_transit(actor, self.good), control);
    }

    fn audit_occupied(
        &self,
        config: &EconomyConfig,
        actor: &ActorView,
        control: &mut [u32],
        marks: &mut Footprint<Rings>,
        rings: &RingGoods,
    ) {
        let mut total = TransitTotal::new();
        if rings.holds(actor.id().row(), self.good) {
            self.add_booked(config, actor, &mut total, marks);
        }
        total.check(goods_in_transit(actor, self.good), control);
    }
}

#[cube]
fn track(rings: &RingGoods, actor: &ActorView) {
    let mut goods = 0u32;
    for good in 0u32..Good::COUNT as u32 {
        let held = goods_in_transit(actor, good);
        goods |= u32::cast_from(!equal(held, zero())) << good;
    }
    rings.mark(actor.id().row(), goods);
}

#[system(over = Actor)]
fn track_rings(actor: ActorRow, mut rings: RingGoods) {
    track(&rings, &actor.view());
}

#[system(over = Actor, per = EachGood)]
fn audit_rings(
    actor: ActorRow,
    good: At<EachGood>,
    config: EconomyConfig,
    mut control: Control,
    mut marks: Footprint<Rings>,
) {
    Ring { good: good.index() }.audit(&config, &actor.view(), &mut control.words, &mut marks);
}

#[system(over = Actor, per = EachGood)]
fn audit_occupied_rings(
    actor: ActorRow,
    good: At<EachGood>,
    config: EconomyConfig,
    mut control: Control,
    rings: RingGoods,
    mut marks: Footprint<Rings>,
) {
    Ring { good: good.index() }.audit_occupied(
        &config,
        &actor.view(),
        &mut control.words,
        &mut marks,
        &rings,
    );
}

#[system(over = Suspect)]
fn track_suspects(suspect: SuspectRow, actors: Actors, mut rings: RingGoods) {
    track(&rings, &actors.at(suspect.actor()));
}

#[system(over = Suspect, per = EachGood)]
fn audit_suspects(
    suspect: SuspectRow,
    good: At<EachGood>,
    config: EconomyConfig,
    actors: Actors,
    mut control: Control,
    mut marks: Footprint<Rings>,
) {
    Ring { good: good.index() }.audit(
        &config,
        &actors.at(suspect.actor()),
        &mut control.words,
        &mut marks,
    );
}
