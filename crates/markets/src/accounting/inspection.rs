use crate::*;
use bad_econ_core::{parameters, system, table, world::TableStore};
use bad_econ_world::{host::Books, world::World};
use burn_wgpu::CubeTensor;

#[table]
pub struct Entry {
    amount: Ticks,
}

#[parameters]
struct Subject {
    actor: u32,
}

pub fn inspect(world: &World, actor: u32) -> CubeTensor {
    let entries = TableStore::cleared::<Entry>(&world.device, world.config().fields as usize);
    world
        .beside([entries.clone()])
        .play()
        .tune(Subject { actor })
        .run(read_entry);
    entries.buffer
}

#[system(over = Entry)]
fn read_entry(mut entry: EntryRow, books: Books, subject: Subject) {
    let ledger = Ledger::new(&books.words, &books.config);
    let field = LedgerField::any(&books.config, entry.id().row());
    entry.set_amount(ledger.value_at(field, subject.actor));
}
