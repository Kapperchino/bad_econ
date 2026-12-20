use super::{
    ledgers::{TransitTotal, goods_in_transit},
    *,
};
use bad_econ_compute::{
    gpu::snapshot::{RingMaskState, SNAPSHOT_BLOCK_WORDS, reset_ring_mask},
    storage::tiles::Words,
    system::{AsBufferArg, FrameArg, Res, ResMut, Resource},
};
use bad_econ_core::{
    play::Play,
    table,
    table::{At, Extents, Ref, Storage, TableName},
    world::TableShape,
};
use bad_econ_world::tables::EachGood;

pub enum RingValidation<'a> {
    All,
    Occupied,
    Unchanged,
    Selected(&'a CubeTensor),
    Changed {
        entries: &'a CubeTensor,
        settlements: &'a CubeTensor,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RingTracking {
    Untracked,
    Observed,
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct RingMarks {
    blocks: Words,
    #[cube(comptime)]
    tracking: RingTracking,
}

impl Resource for RingMarks {
    const NAME: &'static str = "ring_marks";
}

impl RingMarks {
    fn launch(device: &Device, mask: Option<&CubeTensor>) -> RingMarksLaunch {
        RingMarksLaunch {
            blocks: mask.map_or_else(|| device.blank().buffer_arg(), CubeTensor::buffer_arg),
            tracking: match mask {
                Some(_) => RingTracking::Observed,
                None => RingTracking::Untracked,
            },
        }
    }
}

#[cube]
impl RingMarks {
    fn mark(&mut self, cell: u32, amount: Ticks) {
        if comptime!(self.tracking == RingTracking::Observed) && !equal(amount, zero()) {
            let word = cell * comptime!(TICK_WORDS as u32);
            self.blocks
                .set(word / comptime!(SNAPSHOT_BLOCK_WORDS as u32), 1u32);
        }
    }
}

#[table]
pub struct Suspect {
    actor: Ref<Actor>,
}

impl Suspect {
    fn listed(actors: &CubeTensor) -> TableStore {
        TableStore::within(
            &TableShape::of::<Self>(&Extents::default()),
            actors.clone(),
            Storage { owner: Self::NAME },
            0,
            actors.meta.num_elements(),
        )
    }
}

impl RingValidation<'_> {
    pub(super) fn check<'h>(
        &self,
        host: EconomyHost<'h>,
        mask: Option<&CubeTensor>,
    ) -> EconomyHost<'h> {
        match self {
            Self::All => {
                restart(&host, mask);
                marking(&host, mask).run(track_rings).run(audit_rings);
                host
            }
            Self::Occupied => {
                restart(&host, mask);
                marking(&host, mask).run(audit_occupied_rings);
                host
            }
            Self::Unchanged => host,
            Self::Selected(actors) => check_suspects(host, actors, mask),
            Self::Changed {
                entries,
                settlements,
            } => check_suspects(check_suspects(host, entries, mask), settlements, mask),
        }
    }
}

fn restart(host: &EconomyHost<'_>, mask: Option<&CubeTensor>) {
    mask.into_iter()
        .for_each(|mask| reset_ring_mask(host.device(), mask, RingMaskState::Empty));
}

fn marking<'p, 'h>(
    host: &'p EconomyHost<'h>,
    mask: Option<&'p CubeTensor>,
) -> Play<'p, EconomyHost<'h>> {
    host.play()
        .supply::<RingMarks>(move || RingMarks::launch(host.device(), mask))
}

fn check_suspects<'h>(
    host: EconomyHost<'h>,
    actors: &CubeTensor,
    mask: Option<&CubeTensor>,
) -> EconomyHost<'h> {
    let host = host.adopting([Suspect::listed(actors)]);
    marking(&host, mask).run(track_suspects).run(audit_suspects);
    host
}

#[derive(CubeType)]
struct Ring {
    actor: u32,
    good: u32,
}

#[cube]
impl Ring {
    fn add_booked(&self, ledger: &Ledger<'_>, total: &mut TransitTotal, marks: &mut RingMarks) {
        let config = ledger.config;
        for slot in 0u32..config.ring {
            let shipped = LedgerField::shipment(config, self.good, slot);
            let awaiting = LedgerField::awaiting(config, self.good, slot);
            let amount = ledger.value_at(shipped, self.actor);
            let waiting = ledger.value_at(awaiting, self.actor);
            marks.mark(shipped.cell(self.actor), amount);
            marks.mark(awaiting.cell(self.actor), waiting);
            total.add(amount);
            total.add(waiting);
        }
    }

    fn audit(&self, books: &Books, control: &mut [u32], marks: &mut RingMarks) {
        let ledger = EconomyView::of(books).ledger;
        let mut total = TransitTotal::new();
        self.add_booked(&ledger, &mut total, marks);
        total.check(goods_in_transit(&ledger, self.good, self.actor), control);
    }

    fn audit_occupied(
        &self,
        books: &Books,
        control: &mut [u32],
        marks: &mut RingMarks,
        tables: &MarketTables,
    ) {
        let ledger = EconomyView::of(books).ledger;
        let mut total = TransitTotal::new();
        if tables.ring_occupied(self.actor, self.good) {
            self.add_booked(&ledger, &mut total, marks);
        }
        total.check(goods_in_transit(&ledger, self.good, self.actor), control);
    }
}

#[cube]
fn track(books: &Books, tables: &mut MarketTables, actor: u32) {
    let ledger = EconomyView::of(books).ledger;
    let mut goods = 0u32;
    for good in 0u32..Good::COUNT as u32 {
        let held = goods_in_transit(&ledger, good, actor);
        goods |= u32::cast_from(!equal(held, zero())) << good;
    }
    tables.mark_ring_goods(actor, goods);
}

#[system(over = Actor)]
fn track_rings(actor: RowId, books: Books, mut tables: ResMut<MarketTables>) {
    track(&books, &mut tables.value, actor.row);
}

#[system(over = Actor, per = EachGood)]
fn audit_rings(
    actor: RowId,
    good: At<EachGood>,
    books: Books,
    mut control: Control,
    mut marks: ResMut<RingMarks>,
) {
    Ring {
        actor: actor.row,
        good: good.index(),
    }
    .audit(&books, &mut control.words, &mut marks.value);
}

#[system(over = Actor, per = EachGood)]
fn audit_occupied_rings(
    actor: RowId,
    good: At<EachGood>,
    books: Books,
    mut control: Control,
    tables: Res<MarketTables>,
    mut marks: ResMut<RingMarks>,
) {
    Ring {
        actor: actor.row,
        good: good.index(),
    }
    .audit_occupied(&books, &mut control.words, &mut marks.value, tables.get());
}

#[system(over = Suspect)]
fn track_suspects(suspect: SuspectRow, books: Books, mut tables: ResMut<MarketTables>) {
    track(&books, &mut tables.value, suspect.actor().row());
}

#[system(over = Suspect, per = EachGood)]
fn audit_suspects(
    suspect: SuspectRow,
    good: At<EachGood>,
    books: Books,
    mut control: Control,
    mut marks: ResMut<RingMarks>,
) {
    Ring {
        actor: suspect.actor().row(),
        good: good.index(),
    }
    .audit(&books, &mut control.words, &mut marks.value);
}
