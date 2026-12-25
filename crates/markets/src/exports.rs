use crate::*;
use bad_econ_core::{schedule::Schedule, system, system::Group, table::Reading};
use bad_econ_world::{
    business::merchant,
    host::Control,
    stock::{consume_final, each_good},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, ActorView, Actors, FirmRow, Firms, LaterActor},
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
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        timetables: &routing::Timetables,
        works: u32,
    ) -> u32 {
        let site = profiles.at(Ref::new(works));
        let mut carriage = u32::MAX.runtime();
        if site.kind().bits() == self.good {
            let merchant_at = profiles.at(Ref::new(self.merchant)).location();
            let trip = merchant_at.distance(&site.location());
            if trip <= config.search_radius && !merchant(&actors.at(Ref::<Actor>::new(works))) {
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
                carriage = min(road, rail);
            }
        }
        carriage
    }

    fn cheapest(
        &self,
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        timetables: &routing::Timetables,
        group: &Group,
    ) -> u32 {
        let mut carriage = u32::MAX.runtime();
        for works in group.split(config.first_firm, self.sites) {
            carriage = min(
                carriage,
                self.from(config, profiles, actors, timetables, works),
            );
        }
        group.minimum(carriage)
    }
}

#[cube]
fn asking_price(config: &EconomyConfig, merchant: &ActorView, cost: u64) -> u32 {
    let units = u64::cast_from(max(merchant.basic_output_ticks().extract(LOW_WORD), 1));
    let handling = u64::cast_from(config.starting_wage)
        * u64::cast_from(merchant.basic_labor_minutes().extract(LOW_WORD));
    let marked = (cost * units + handling)
        * u64::cast_from(comptime!(POLICY_SCALE) + merchant.retail_margin().extract(LOW_WORD));
    let divisor = units * comptime!(POLICY_SCALE as u64);
    let price = min(quotient_up(marked, divisor), comptime!(PRICE_LIMIT as u64));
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
    fn load(firm: &ActorView, good: u32, ceiling: u32) -> ForeignOrder {
        let price = firm.price().extract(LOW_WORD);
        ForeignOrder {
            good,
            units: firm.foreign_orders(),
            price,
            credit: firm.foreign_credit(),
            open: price > 0 && price <= ceiling && eligibility::operating(firm),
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

    fn ship(&self, merchant: &mut ActorRow, retail: &mut FirmRow, control: &mut [u32]) {
        let good = each_good(self.good);
        let placed = self.placed();
        let stock = merchant.inventory(good);
        let sold = self.filled(stock);
        let paid = times(sold, self.price).record(control);
        consume_final(merchant, self.good, stock, sold);
        merchant.add_cash(paid);
        merchant.set_foreign_credit(minus(self.credit, paid));
        merchant.add_sales(sold);
        merchant.add_business_revenue(paid);
        merchant.add_primary_retail_unfilled(minus(placed, sold));
        retail.add_prior_sales(sold);
        retail.add_retail_orders(good, placed);
        retail.add_retail_sold(good, sold);
    }
}

#[system(over = LaterActor, lanes = Workgroup)]
fn ship_exports(
    mut merchant: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    tables: MarketTables,
    timetables: routing::Timetables,
    group: Group,
) {
    let view = merchant.view();
    let good = profiles.at(Ref::beside(view.id())).kind().bits();
    let buying = !equal(view.foreign_orders(), zero());
    let carriage = Carriage {
        merchant: view.id().row(),
        good,
        sites: select(buying, config.actors, config.first_firm),
    }
    .cheapest(&config, &profiles, &actors, &timetables, &group);
    if buying && group.leader() && carriage < u32::MAX {
        let works = tables.opening_price(good - 1);
        let ceiling = asking_price(
            &config,
            &view,
            u64::cast_from(works) + u64::cast_from(carriage),
        );
        merchant.set_foreign_price(ticks(ceiling, 0));
        let order = ForeignOrder::load(&merchant.view(), good, ceiling);
        if !equal(order.placed(), zero()) {
            let mut retail = firms.beside(&merchant);
            order.ship(&mut merchant, &mut retail, &mut control.words);
        }
    }
}

pub fn schedule_exports<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage("ship_exports", ship_exports)
        .within(Phase::PhysicalClose, Slot::Main);
}
