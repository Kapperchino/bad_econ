use super::{
    ledgers::{TransitTotal, goods_in_transit},
    *,
};
use bad_econ_core::{
    table,
    table::{At, Ref},
    world::{Footprint, World as CoreWorld},
};
use bad_econ_world::tables::{EachGood, Rings, actor};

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
    actor: u32,
    good: u32,
}

#[cube]
impl Ring {
    fn add_booked(
        &self,
        ledger: &Ledger<'_>,
        total: &mut TransitTotal,
        marks: &mut Footprint<Rings>,
    ) {
        let config = ledger.config;
        for slot in 0u32..config.ring {
            let shipped = LedgerField::shipment(config, self.good, slot);
            let awaiting = LedgerField::awaiting(config, self.good, slot);
            let amount = ledger.value_at(shipped, self.actor);
            let waiting = ledger.value_at(awaiting, self.actor);
            let key = self.good * config.ring + slot;
            marks.mark::<actor::shipments>(self.actor, key, !equal(amount, zero()));
            marks.mark::<actor::awaiting_cartage>(self.actor, key, !equal(waiting, zero()));
            total.add(amount);
            total.add(waiting);
        }
    }

    fn audit(&self, books: &Books, control: &mut [u32], marks: &mut Footprint<Rings>) {
        let ledger = EconomyView::of(books).ledger;
        let mut total = TransitTotal::new();
        self.add_booked(&ledger, &mut total, marks);
        total.check(goods_in_transit(&ledger, self.good, self.actor), control);
    }

    fn audit_occupied(
        &self,
        books: &Books,
        control: &mut [u32],
        marks: &mut Footprint<Rings>,
        rings: &RingGoods,
    ) {
        let ledger = EconomyView::of(books).ledger;
        let mut total = TransitTotal::new();
        if rings.holds(self.actor, self.good) {
            self.add_booked(&ledger, &mut total, marks);
        }
        total.check(goods_in_transit(&ledger, self.good, self.actor), control);
    }
}

#[cube]
fn track(books: &Books, rings: &RingGoods, actor: u32) {
    let ledger = EconomyView::of(books).ledger;
    let mut goods = 0u32;
    for good in 0u32..Good::COUNT as u32 {
        let held = goods_in_transit(&ledger, good, actor);
        goods |= u32::cast_from(!equal(held, zero())) << good;
    }
    rings.mark(actor, goods);
}

#[system(over = Actor)]
fn track_rings(actor: RowId, books: Books, mut rings: RingGoods) {
    track(&books, &rings, actor.row);
}

#[system(over = Actor, per = EachGood)]
fn audit_rings(
    actor: RowId,
    good: At<EachGood>,
    books: Books,
    mut control: Control,
    mut marks: Footprint<Rings>,
) {
    Ring {
        actor: actor.row,
        good: good.index(),
    }
    .audit(&books, &mut control.words, &mut marks);
}

#[system(over = Actor, per = EachGood)]
fn audit_occupied_rings(
    actor: RowId,
    good: At<EachGood>,
    books: Books,
    mut control: Control,
    rings: RingGoods,
    mut marks: Footprint<Rings>,
) {
    Ring {
        actor: actor.row,
        good: good.index(),
    }
    .audit_occupied(&books, &mut control.words, &mut marks, &rings);
}

#[system(over = Suspect)]
fn track_suspects(suspect: SuspectRow, books: Books, mut rings: RingGoods) {
    track(&books, &rings, suspect.actor().row());
}

#[system(over = Suspect, per = EachGood)]
fn audit_suspects(
    suspect: SuspectRow,
    good: At<EachGood>,
    books: Books,
    mut control: Control,
    mut marks: Footprint<Rings>,
) {
    Ring {
        actor: suspect.actor().row(),
        good: good.index(),
    }
    .audit(&books, &mut control.words, &mut marks);
}
