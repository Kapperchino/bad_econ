use crate::*;
use bad_econ_core::{
    schedule::Schedule,
    system,
    system::{Group, RowId},
};
use bad_econ_domain::{RetailAccount, RetailHistory};
use bad_econ_world::{
    host::{Books, Control},
    subsystem::{Hosted, Placed, Slot},
    tables::LaterActor,
};

#[derive(CubeType)]
struct Carriage {
    merchant: u32,
    good: u32,
    sites: u32,
}

#[cube]
impl Carriage {
    fn from(
        &self,
        books: &Books,
        timetables: &routing::Timetables,
        ledger: &Ledger<'_>,
        works: u32,
    ) -> u32 {
        let config = &books.config;
        let merchant_at = books.profiles.at(Ref::new(self.merchant)).location();
        let trip = merchant_at.distance(&books.profiles.at(Ref::new(works)).location());
        let road = cartage::trip_deposit(config, self.good, trip);
        let route = routing::route(
            config,
            timetables,
            &routing::Delivery::new(self.merchant, works, trip, self.good),
        );
        let rail = select(
            route.networked(),
            cartage::rail_fare(config, self.good, route.fee),
            road,
        );
        let supplies = books.profiles.at(Ref::new(works)).kind().bits() == self.good
            && !firms::merchant(ledger, works)
            && trip <= config.search_radius;
        select(supplies, min(road, rail), u32::MAX)
    }

    fn cheapest(
        &self,
        books: &Books,
        timetables: &routing::Timetables,
        ledger: &Ledger<'_>,
        group: &Group,
    ) -> u32 {
        let mut carriage = u32::MAX.runtime();
        for works in group.split(books.config.first_firm, self.sites) {
            carriage = min(carriage, self.from(books, timetables, ledger, works));
        }
        group.minimum(carriage)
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

    fn ship(&self, ledger: &mut Ledger<'_>, control: &mut [u32], merchant: u32) {
        let config = ledger.config;
        let placed = self.placed();
        let stock = ledger.good_value(GoodAccount::Inventory, self.good, merchant);
        let sold = self.filled(stock);
        let paid = times(sold, self.price).record(control);
        ledger.consume_final(control, self.good, merchant, stock, sold);
        ledger.increase(control, Field::Cash, merchant, paid);
        ledger.set(Field::ForeignCredit, merchant, minus(self.credit, paid));
        ledger.increase(control, Field::Sales, merchant, sold);
        ledger.increase(control, Field::BusinessRevenue, merchant, paid);
        ledger.increase(
            control,
            Field::PrimaryRetailUnfilled,
            merchant,
            minus(placed, sold),
        );
        ledger.increase_at(
            control,
            LedgerField::history(config, RetailHistory::PriorSales),
            merchant,
            sold,
        );
        ledger.increase_at(
            control,
            LedgerField::retail(config, self.good, comptime!(RetailAccount::Orders)),
            merchant,
            placed,
        );
        ledger.increase_at(
            control,
            LedgerField::retail(config, self.good, comptime!(RetailAccount::Sold)),
            merchant,
            sold,
        );
    }
}

#[system(over = LaterActor, lanes = Workgroup)]
fn ship_exports(
    id: RowId,
    mut books: Books,
    mut control: Control,
    tables: MarketTables,
    timetables: routing::Timetables,
    group: Group,
) {
    let config = &books.config;
    let merchant = books.later(id.row);
    let mut ledger = Ledger::new(&books.words, config);
    let good = books.profiles.at(Ref::new(merchant)).kind().bits();
    let buying = !equal(ledger.value(Field::ForeignOrders, merchant), zero());
    let carriage = Carriage {
        merchant,
        good,
        sites: select(buying, config.actors, config.first_firm),
    }
    .cheapest(&books, &timetables, &ledger, &group);
    if buying && group.leader() && carriage < u32::MAX {
        let works = tables.opening_price(good - 1);
        let ceiling = asking_price(
            &ledger,
            merchant,
            u64::cast_from(works) + u64::cast_from(carriage),
        );
        ledger.set_number(Field::ForeignPrice, merchant, ceiling);
        let order = ForeignOrder::load(&ledger, good, merchant, ceiling);
        if !equal(order.placed(), zero()) {
            order.ship(&mut ledger, &mut control.words, merchant);
        }
    }
}

pub fn schedule_exports<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage("ship_exports", ship_exports)
        .within(Phase::PhysicalClose, Slot::Main);
}
