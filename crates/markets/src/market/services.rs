use crate::*;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::enterprise::{EnterpriseModel, EnterpriseState};
use bad_econ_domain::railway::CART_BILLABLE_MINUTES_PER_LOAD_DAY;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    service::{Service, ServiceBook, post_going_price},
    tables::actor,
};

const QUOTE_WORDS: u32 = 5;

#[cube]
pub fn construction_book(ledger: &Ledger<'_>, builder: u32) -> ServiceBook {
    ServiceBook::new(
        ledger.value(Field::FinishedToday, builder),
        ledger.value(Field::Sales, builder),
        ledger.value(Field::Unfilled, builder),
    )
}
const CELL_WORDS: u32 = 2 * QUOTE_WORDS + 1;

#[derive(CubeType, CubeLaunch)]
struct QuoteCells {
    tables: MarketTables,
    cells: Words,
}

#[derive(CubeType)]
struct Quote {
    lowest: u32,
    value: Ticks,
    orders: Ticks,
}

#[cube]
fn total(amount: Ticks, control: &mut [u32], members: &Members) -> Ticks {
    let mut tree = TickTree::new(amount, members);
    WorkgroupTree::reduce::<TickTree>(&mut tree, members);
    tree.faults.record(control);
    tree.values[0]
}

#[cube]
impl Quote {
    fn offer(provides: bool, price: u32, orders: Ticks, control: &mut [u32]) -> Quote {
        let orders = select(provides, orders, zero());
        Quote {
            lowest: select(provides, price, max_word()),
            value: times(orders, price).record(control),
            orders,
        }
    }

    fn empty() -> Quote {
        Quote {
            lowest: max_word(),
            value: zero(),
            orders: zero(),
        }
    }

    fn reduce(&self, control: &mut [u32], members: &Members) -> Quote {
        Quote {
            lowest: parallel::reduce::<u32>(self.lowest, comptime!(Reduction::Minimum), members),
            value: total(self.value, control, members),
            orders: total(self.orders, control, members),
        }
    }

    fn store(&self, cells: &mut Words, at: u32) {
        cells.set(at, self.lowest);
        cells.set(at + 1, self.value.extract(LOW_WORD));
        cells.set(at + 2, self.value.extract(HIGH_WORD));
        cells.set(at + 3, self.orders.extract(LOW_WORD));
        cells.set(at + 4, self.orders.extract(HIGH_WORD));
    }

    fn load(cells: &Words, at: u32) -> Quote {
        Quote {
            lowest: cells.get(at),
            value: ticks(cells.get(at + 1), cells.get(at + 2)),
            orders: ticks(cells.get(at + 3), cells.get(at + 4)),
        }
    }

    fn absorb(&mut self, other: &Quote, control: &mut [u32]) {
        self.lowest = min(self.lowest, other.lowest);
        self.value = plus(self.value, other.value).record(control);
        self.orders = plus(self.orders, other.orders).record(control);
    }

    fn going_price(&self, ceiling: u32, unquoted: u32, control: &mut [u32]) -> u32 {
        let scale = ceiling + 1;
        let average = bounded_product_ratio(
            self.value,
            ticks(scale, 0),
            times(maximum(self.orders, ticks(1, 0)), scale).record(control),
        )
        .extract(LOW_WORD);
        let lowest = select(self.lowest == max_word(), unquoted, self.lowest);
        select(equal(self.orders, zero()), lowest, average)
    }
}

#[derive(CubeType)]
struct ServiceQuotes {
    construction: Quote,
    haulage: Quote,
    tools: u32,
}

#[cube]
impl ServiceQuotes {
    fn offer(
        eligible: bool,
        kind: KernelActorKind,
        price: u32,
        orders: Ticks,
        control: &mut [u32],
    ) -> ServiceQuotes {
        ServiceQuotes {
            construction: Quote::offer(
                eligible && kind.produces(comptime!(Service::Construction.provider())),
                price,
                orders,
                control,
            ),
            haulage: Quote::offer(
                eligible && kind.produces(comptime!(Service::Haulage.provider())),
                price,
                orders,
                control,
            ),
            tools: select(eligible && kind.produces(Good::Tools), price, max_word()),
        }
    }

    fn empty() -> ServiceQuotes {
        ServiceQuotes {
            construction: Quote::empty(),
            haulage: Quote::empty(),
            tools: max_word(),
        }
    }

    fn reduce(&self, control: &mut [u32], members: &Members) -> ServiceQuotes {
        ServiceQuotes {
            construction: self.construction.reduce(control, members),
            haulage: self.haulage.reduce(control, members),
            tools: parallel::reduce::<u32>(self.tools, comptime!(Reduction::Minimum), members),
        }
    }

    fn store(&self, cells: &mut Words, cell: u32) {
        let at = cell * comptime!(CELL_WORDS);
        self.construction.store(cells, at);
        self.haulage.store(cells, at + comptime!(QUOTE_WORDS));
        cells.set(at + comptime!(2 * QUOTE_WORDS), self.tools);
    }

    fn load(cells: &Words, cell: u32) -> ServiceQuotes {
        let at = cell * comptime!(CELL_WORDS);
        ServiceQuotes {
            construction: Quote::load(cells, at),
            haulage: Quote::load(cells, at + comptime!(QUOTE_WORDS)),
            tools: cells.get(at + comptime!(2 * QUOTE_WORDS)),
        }
    }

    fn absorb(&mut self, other: &ServiceQuotes, control: &mut [u32]) {
        self.construction.absorb(&other.construction, control);
        self.haulage.absorb(&other.haulage, control);
        self.tools = min(self.tools, other.tools);
    }
}

#[system(threads)]
#[access(reads(
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::price
))]
fn post_service_quotes(
    books: Books,
    mut control: Control,
    mut input: Config<QuoteCells>,
    members: Members,
) {
    let economy = EconomyView::of(&books);
    let config = economy.ledger.config;
    let listed = config.first_firm + members.item;
    let valid = listed < config.actors;
    let firm = select(valid, listed, config.first_firm);
    let eligible = valid
        && economy.ledger.number(Field::EnterpriseModel, firm)
            == comptime!(EnterpriseModel::Producer as u32)
        && economy
            .ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating);
    let quotes = ServiceQuotes::offer(
        eligible,
        economy.actors.kind(firm),
        economy.ledger.number(Field::Price, firm),
        economy.ledger.value(Field::Demand, firm),
        &mut control.words,
    );
    let reduced = quotes.reduce(&mut control.words, &members);
    if members.unit == 0 {
        reduced.store(&mut input.value.cells, members.group);
    }
}

#[system(threads)]
fn fold_service_quotes(
    mut books: Books,
    mut control: Control,
    mut input: Config<QuoteCells>,
    members: Members,
) {
    let groups = ceildiv(
        max(books.config.actors - books.config.first_firm, 1),
        members.width,
    );
    let mut quotes = ServiceQuotes::empty();
    let mut cell = members.unit;
    while cell < groups {
        quotes.absorb(
            &ServiceQuotes::load(&input.value.cells, cell),
            &mut control.words,
        );
        cell += members.width;
    }
    let reduced = quotes.reduce(&mut control.words, &members);
    if members.unit == 0 {
        let ceiling = comptime!(PRICE_LIMIT);
        let construction = reduced.construction.going_price(
            ceiling,
            input
                .value
                .tables
                .opening_price(comptime!(Good::Construction as u32 - 1)),
            &mut control.words,
        );
        let haulage = reduced.haulage.going_price(
            ceiling,
            books.config.starting_wage * comptime!(CART_BILLABLE_MINUTES_PER_LOAD_DAY),
            &mut control.words,
        );
        post_going_price(
            &mut books.config.market_table,
            comptime!(Service::Construction),
            construction,
        );
        post_going_price(
            &mut books.config.market_table,
            comptime!(Service::Haulage),
            haulage,
        );
        input.value.tables.set_tools_quote(reduced.tools);
    }
}

pub fn refresh(host: &EconomyHost<'_>) {
    let device = host.device();
    let config = host.config();
    let width = device.workgroup();
    let firms = (config.actors - config.first_firm).max(1) as usize;
    let cells = device.empty(CELL_WORDS as usize * firms.div_ceil(width as usize));
    let input = || QuoteCellsLaunch {
        tables: config.tables(),
        cells: cells.buffer_arg(),
    };
    host.dispatch::<_, QuoteCells>(
        post_service_quotes,
        Tiling::whole(ITEMS, firms, width),
        |_| input(),
    );
    host.dispatch::<_, QuoteCells>(
        fold_service_quotes,
        Tiling::whole(ITEMS, width as usize, width),
        |_| input(),
    );
}

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
