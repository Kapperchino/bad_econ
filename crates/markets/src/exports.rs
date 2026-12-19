use crate::*;
use bad_econ_core::{
    schedule::{HostStage, Schedule},
    system,
    system::Config,
};
use bad_econ_domain::{RetailAccount, RetailHistory};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    subsystem::{Hosted, Placed, Slot},
};

#[derive(CubeType)]
struct Carriage {
    merchant: u32,
    good: u32,
    sites: u32,
}

#[cube]
impl Carriage {
    fn from(&self, books: &Books, ledger: &Ledger<'_>, works: u32) -> u32 {
        let config = &books.config;
        let trip = books.actors.distance(self.merchant, works);
        let road = cartage::trip_deposit(config, self.good, trip);
        let route = routing::route(
            config,
            &routing::Delivery::new(self.merchant, works, trip, self.good),
        );
        let rail = select(
            route.networked(),
            cartage::rail_fare(config, self.good, route.fee),
            road,
        );
        let supplies = books.actors.kind(works).bits() == self.good
            && !firms::merchant(ledger, works)
            && trip <= config.search_radius;
        select(supplies, min(road, rail), u32::MAX)
    }

    fn cheapest(&self, books: &Books, ledger: &Ledger<'_>, members: &Members) -> u32 {
        let mut carriage = u32::MAX.runtime();
        let mut works = books.config.first_firm + members.unit;
        while works < self.sites {
            carriage = min(carriage, self.from(books, ledger, works));
            works += members.width;
        }
        parallel::reduce::<u32>(carriage, comptime!(Reduction::Minimum), members)
    }
}

#[cube]
fn asking_price(ledger: &Ledger<'_>, merchant: u32, cost: u64) -> u32 {
    let config = ledger.config;
    let units = u64::cast_from(max(ledger.number(Field::BasicOutputTicks, merchant), 1));
    let handling = u64::cast_from(config.starting_wage)
        * u64::cast_from(ledger.number(Field::BasicLaborMinutes, merchant));
    let marked = (cost * units + handling)
        * u64::cast_from(comptime!(POLICY_SCALE) + ledger.number(Field::RetailMargin, merchant));
    let divisor = units * comptime!(POLICY_SCALE as u64);
    let price = min(marked.div_ceil(divisor), comptime!(PRICE_LIMIT as u64));
    max(u32::cast_from(price), config.minimum_price)
}

#[derive(CubeType)]
struct ForeignOrder {
    good: u32,
    units: Ticks,
    price: u32,
    credit: Ticks,
    open: bool,
}

#[cube]
impl ForeignOrder {
    fn load(ledger: &Ledger<'_>, good: u32, firm: u32, ceiling: u32) -> ForeignOrder {
        let price = ledger.number(Field::Price, firm);
        ForeignOrder {
            good,
            units: ledger.value(Field::ForeignOrders, firm),
            price,
            credit: ledger.value(Field::ForeignCredit, firm),
            open: price > 0
                && price <= ceiling
                && ledger
                    .code::<EnterpriseState>(firm)
                    .is(EnterpriseState::Operating),
        }
    }

    fn placed(&self) -> Ticks {
        select(self.open, self.units, zero())
    }

    fn filled(&self, stock: Ticks) -> Ticks {
        minimum(
            minimum(self.placed(), stock),
            divide(self.credit, max(self.price, 1)),
        )
    }
}

#[derive(CubeType, CubeLaunch)]
struct ExportInput {
    tables: MarketTables,
}

#[system(threads)]
fn ship_exports(
    mut books: Books,
    mut control: Control,
    input: Config<ExportInput>,
    members: Members,
) {
    let config = &books.config;
    let merchant = config.first_firm + members.group;
    if merchant < config.actors {
        let mut ledger = Ledger::new(&books.words, config);
        let good = books.actors.kind(merchant).bits();
        let buying = !equal(ledger.value(Field::ForeignOrders, merchant), zero());
        let carriage = Carriage {
            merchant,
            good,
            sites: select(buying, config.actors, config.first_firm),
        }
        .cheapest(&books, &ledger, &members);
        if buying && members.unit == 0 && carriage < u32::MAX {
            let works = input.value.tables.opening_price(good - 1);
            let ceiling = asking_price(
                &ledger,
                merchant,
                u64::cast_from(works) + u64::cast_from(carriage),
            );
            ledger.set_number(Field::ForeignPrice, merchant, ceiling);
            let order = ForeignOrder::load(&ledger, good, merchant, ceiling);
            let placed = order.placed();
            if !equal(placed, zero()) {
                let words = &mut control.words;
                let stock = ledger.good_value(GoodAccount::Inventory, order.good, merchant);
                let sold = order.filled(stock);
                let paid = times(sold, order.price).record(words);
                ledger.consume_final(words, order.good, merchant, stock, sold);
                ledger.increase(words, Field::Cash, merchant, paid);
                ledger.set(Field::ForeignCredit, merchant, minus(order.credit, paid));
                ledger.increase(words, Field::Sales, merchant, sold);
                ledger.increase(words, Field::BusinessRevenue, merchant, paid);
                ledger.increase(
                    words,
                    Field::PrimaryRetailUnfilled,
                    merchant,
                    minus(placed, sold),
                );
                ledger.increase_at(
                    words,
                    LedgerField::history(config, RetailHistory::PriorSales),
                    merchant,
                    sold,
                );
                ledger.increase_at(
                    words,
                    LedgerField::retail(config, order.good, comptime!(RetailAccount::Orders)),
                    merchant,
                    placed,
                );
                ledger.increase_at(
                    words,
                    LedgerField::retail(config, order.good, comptime!(RetailAccount::Sold)),
                    merchant,
                    sold,
                );
            }
        }
    }
}

pub fn ship(host: &EconomyHost<'_>) {
    let config = host.config();
    let width = host.device().workgroup();
    let merchants = (config.actors - config.first_firm).max(1) as usize;
    host.dispatch(
        ship_exports,
        Tiling::whole(merchants * width as usize, width),
        ExportInputLaunch {
            tables: config.tables(),
        },
    );
}

pub fn schedule_exports<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "ship_exports",
            HostStage::open(|context: &mut C| {
                ship(&context.world().hosted()?);
                Ok(())
            }),
        )
        .within(Phase::PhysicalClose, Slot::Main);
}
