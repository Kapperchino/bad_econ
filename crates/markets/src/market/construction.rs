pub use bad_econ_world::firms::cost;

use crate::*;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::enterprise::{EnterpriseModel, EnterpriseState};
use bad_econ_world::{
    host::{Books, EconomyHost},
    tables::actor,
};

#[derive(CubeType, CubeLaunch)]
struct QuoteCells {
    tables: MarketTables,
    cells: Words,
}

#[system(threads)]
#[access(reads(Actor::enterprise_model, Actor::enterprise_status, Actor::price))]
fn post_construction_quotes(books: Books, mut input: Config<QuoteCells>, members: Members) {
    let economy = EconomyView::of(&books);
    let config = economy.ledger.config;
    let firm = config.first_firm + members.item;
    let mut quote = max_word();
    if firm < config.actors
        && economy.actors.kind(firm).produces(Good::Construction)
        && economy.ledger.number(Field::EnterpriseModel, firm)
            == comptime!(EnterpriseModel::Producer as u32)
        && economy
            .ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating)
    {
        quote = economy.ledger.number(Field::Price, firm);
    }
    let lowest = parallel::reduce::<u32>(quote, comptime!(Reduction::Minimum), &members);
    if members.unit == 0 {
        input.value.cells.set(members.group, lowest);
    }
}

#[system(threads)]
fn fold_construction_quotes(books: Books, mut input: Config<QuoteCells>, members: Members) {
    let groups = ceildiv(
        max(books.config.actors - books.config.first_firm, 1),
        members.width,
    );
    let mut lowest = max_word();
    let mut cell = members.unit;
    while cell < groups {
        lowest = min(lowest, input.value.cells.get(cell));
        cell += members.width;
    }
    let lowest = parallel::reduce::<u32>(lowest, comptime!(Reduction::Minimum), &members);
    if members.unit == 0 {
        input.value.tables.set_construction_quote(lowest);
    }
}

pub fn refresh(host: &EconomyHost<'_>) {
    let device = host.device();
    let config = host.config();
    let width = device.workgroup();
    let firms = (config.actors - config.first_firm).max(1) as usize;
    let cells = device.empty(firms.div_ceil(width as usize));
    let input = || QuoteCellsLaunch {
        tables: config.tables(),
        cells: cells.buffer_arg(),
    };
    host.dispatch::<_, QuoteCells>(
        post_construction_quotes,
        Tiling::whole(ITEMS, firms, width),
        |_| input(),
    );
    host.dispatch::<_, QuoteCells>(
        fold_construction_quotes,
        Tiling::whole(ITEMS, width as usize, width),
        |_| input(),
    );
}

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
