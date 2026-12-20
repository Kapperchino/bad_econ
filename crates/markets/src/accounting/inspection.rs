use crate::*;
use bad_econ_core::{
    parameters, system,
    system::{FrameArg, ResMut, Resource, RowId},
    table::TableName,
    world::TableStore,
};
use bad_econ_world::host::{Books, EconomyHost};
use burn_wgpu::CubeTensor;

struct Entry;

impl TableName for Entry {
    const NAME: &'static str = "Entry";
}

#[parameters]
struct Subject {
    actor: u32,
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct Statement {
    words: Words,
}

impl Resource for Statement {
    const NAME: &'static str = "statement";
}

pub fn inspect(host: EconomyHost<'_>, actor: u32, statement: &CubeTensor) {
    let entries = TableStore::numbered::<Entry>(host.device(), host.config().fields as usize);
    host.adopting([entries])
        .play()
        .tune(Subject { actor })
        .supply::<Statement>(|| StatementLaunch {
            words: statement.buffer_arg(),
        })
        .run(read_entry);
}

#[system(over = Entry)]
fn read_entry(id: RowId, books: Books, subject: Subject, mut statement: ResMut<Statement>) {
    let ledger = Ledger::new(&books.words, &books.config);
    statement.value.words.set_amount(
        id.row * comptime!(TICK_WORDS as u32),
        ledger.value_at(LedgerField::any(&books.config, id.row), subject.actor),
    );
}
