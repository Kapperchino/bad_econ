pub use bad_econ_world::firms::cost;

use crate::*;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::enterprise::{EnterpriseModel, EnterpriseState};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::actor,
};

const QUOTE_CELL_WORDS: u32 = 10;

#[derive(CubeType, CubeLaunch)]
struct QuoteCells {
    tables: MarketTables,
    cells: Words,
}

#[derive(CubeType)]
struct BuilderQuotes {
    lowest: u32,
    tools: u32,
    value: Ticks,
    orders: Ticks,
    requested: Ticks,
    unfilled: Ticks,
}

#[cube]
fn total(amount: Ticks, control: &mut [u32], members: &Members) -> Ticks {
    let mut tree = TickTree::new(amount, members);
    WorkgroupTree::reduce::<TickTree>(&mut tree, members);
    tree.faults.record(control);
    tree.values[0]
}

#[cube]
impl BuilderQuotes {
    fn reduce(&self, control: &mut [u32], members: &Members) -> BuilderQuotes {
        BuilderQuotes {
            lowest: parallel::reduce::<u32>(self.lowest, comptime!(Reduction::Minimum), members),
            tools: parallel::reduce::<u32>(self.tools, comptime!(Reduction::Minimum), members),
            value: total(self.value, control, members),
            orders: total(self.orders, control, members),
            requested: total(self.requested, control, members),
            unfilled: total(self.unfilled, control, members),
        }
    }

    fn store(&self, cells: &mut Words, cell: u32) {
        let at = cell * comptime!(QUOTE_CELL_WORDS);
        cells.set(at, self.lowest);
        cells.set(at + 1, self.tools);
        cells.set(at + 2, self.value.extract(LOW_WORD));
        cells.set(at + 3, self.value.extract(HIGH_WORD));
        cells.set(at + 4, self.orders.extract(LOW_WORD));
        cells.set(at + 5, self.orders.extract(HIGH_WORD));
        cells.set(at + 6, self.requested.extract(LOW_WORD));
        cells.set(at + 7, self.requested.extract(HIGH_WORD));
        cells.set(at + 8, self.unfilled.extract(LOW_WORD));
        cells.set(at + 9, self.unfilled.extract(HIGH_WORD));
    }

    fn load(cells: &Words, cell: u32) -> BuilderQuotes {
        let at = cell * comptime!(QUOTE_CELL_WORDS);
        BuilderQuotes {
            lowest: cells.get(at),
            tools: cells.get(at + 1),
            value: ticks(cells.get(at + 2), cells.get(at + 3)),
            orders: ticks(cells.get(at + 4), cells.get(at + 5)),
            requested: ticks(cells.get(at + 6), cells.get(at + 7)),
            unfilled: ticks(cells.get(at + 8), cells.get(at + 9)),
        }
    }

    fn empty() -> BuilderQuotes {
        BuilderQuotes {
            lowest: max_word(),
            tools: max_word(),
            value: zero(),
            orders: zero(),
            requested: zero(),
            unfilled: zero(),
        }
    }

    fn absorb(&mut self, other: &BuilderQuotes, control: &mut [u32]) {
        self.lowest = min(self.lowest, other.lowest);
        self.tools = min(self.tools, other.tools);
        self.value = plus(self.value, other.value).record(control);
        self.orders = plus(self.orders, other.orders).record(control);
        self.requested = plus(self.requested, other.requested).record(control);
        self.unfilled = plus(self.unfilled, other.unfilled).record(control);
    }

    fn shortage(&self) -> u32 {
        select(
            equal(self.requested, zero()),
            0u32,
            fraction_index(self.unfilled, maximum(self.requested, ticks(1, 0))),
        )
    }

    fn going_price(&self, ceiling: u32, control: &mut [u32]) -> u32 {
        let scale = ceiling + 1;
        let average = bounded_product_ratio(
            self.value,
            ticks(scale, 0),
            times(maximum(self.orders, ticks(1, 0)), scale).record(control),
        )
        .extract(LOW_WORD);
        select(equal(self.orders, zero()), self.lowest, average)
    }
}

#[system(threads)]
#[access(reads(
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::price,
    Actor::sales,
    Actor::unfilled
))]
fn post_construction_quotes(
    books: Books,
    mut control: Control,
    mut input: Config<QuoteCells>,
    members: Members,
) {
    let economy = EconomyView::of(&books);
    let config = economy.ledger.config;
    let firm = config.first_firm + members.item;
    let mut quotes = BuilderQuotes::empty();
    if firm < config.actors
        && economy.ledger.number(Field::EnterpriseModel, firm)
            == comptime!(EnterpriseModel::Producer as u32)
        && economy
            .ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating)
    {
        let kind = economy.actors.kind(firm);
        let price = economy.ledger.number(Field::Price, firm);
        let builder = kind.produces(Good::Construction);
        let orders = select(builder, economy.ledger.value(Field::Demand, firm), zero());
        quotes.lowest = select(builder, price, max_word());
        quotes.tools = select(kind.produces(Good::Tools), price, max_word());
        quotes.value = times(orders, price).record(&mut control.words);
        quotes.orders = orders;
        let unfilled = select(builder, economy.ledger.value(Field::Unfilled, firm), zero());
        quotes.unfilled = unfilled;
        quotes.requested = select(
            builder,
            plus(economy.ledger.value(Field::Sales, firm), unfilled).record(&mut control.words),
            zero(),
        );
    }
    let reduced = quotes.reduce(&mut control.words, &members);
    if members.unit == 0 {
        reduced.store(&mut input.value.cells, members.group);
    }
}

#[system(threads)]
fn fold_construction_quotes(
    books: Books,
    mut control: Control,
    mut input: Config<QuoteCells>,
    members: Members,
) {
    let groups = ceildiv(
        max(books.config.actors - books.config.first_firm, 1),
        members.width,
    );
    let mut quotes = BuilderQuotes::empty();
    let mut cell = members.unit;
    while cell < groups {
        quotes.absorb(
            &BuilderQuotes::load(&input.value.cells, cell),
            &mut control.words,
        );
        cell += members.width;
    }
    let reduced = quotes.reduce(&mut control.words, &members);
    if members.unit == 0 {
        input.value.tables.set_construction_quote(
            reduced.going_price(books.config.maximum_price, &mut control.words),
        );
        input.value.tables.set_tools_quote(reduced.tools);
        input
            .value
            .tables
            .set_construction_shortage(reduced.shortage());
    }
}

pub fn refresh(host: &EconomyHost<'_>) {
    let device = host.device();
    let config = host.config();
    let width = device.workgroup();
    let firms = (config.actors - config.first_firm).max(1) as usize;
    let cells = device.empty(QUOTE_CELL_WORDS as usize * firms.div_ceil(width as usize));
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
