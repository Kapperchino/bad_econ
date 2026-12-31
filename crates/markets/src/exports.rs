use crate::*;
use bad_econ_core::{model, schedule::Schedule, system::Group, table::Reading};
use bad_econ_world::{
    business::merchant,
    host::Control,
    stock::{consume_final, each_good},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, ActorView, Actors, FirmRow, Firms, LaterActor},
};

#[value]
struct Carriage {
    merchant: u32,
    good: u32,
    sites: u32,
}

#[calculation]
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
        let mut carriage = const { u32::MAX };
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
        let mut carriage = const { u32::MAX };
        for works in group.split(config.first_firm, self.sites) {
            carriage = min(
                carriage,
                self.from(config, profiles, actors, timetables, works),
            );
        }
        group.minimum(carriage)
    }
}

#[calculation]
fn asking_price(config: &EconomyConfig, merchant: &ActorView, cost: u64) -> u32 {
    let units = max(merchant.basic_output_ticks.extract(LOW_WORD), 1) as u64;
    let handling =
        (config.starting_wage as u64) * (merchant.basic_labor_minutes.extract(LOW_WORD) as u64);
    let marked = (cost * units + handling)
        * ((const { POLICY_SCALE } + merchant.retail_margin.extract(LOW_WORD)) as u64);
    let divisor = units * const { POLICY_SCALE as u64 };
    let price = min(quotient_up(marked, divisor), const { PRICE_LIMIT as u64 });
    max(price as u32, config.minimum_price)
}

#[value]
struct ForeignOrder {
    good: u32,
    units: Ticks,
    price: u32,
    credit: Ticks,
    open: bool,
}

#[calculation]
impl ForeignOrder {
    fn load(firm: &ActorView, good: u32, ceiling: u32) -> ForeignOrder {
        let price = firm.price.extract(LOW_WORD);
        ForeignOrder {
            good,
            units: firm.foreign_orders,
            price,
            credit: firm.foreign_credit,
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
        let stock = merchant.inventory[good];
        let sold = self.filled(stock);
        let paid = times(sold, self.price).record(control);
        consume_final(merchant, self.good, sold);
        bad_econ_world::posting::export_receipt(merchant, paid);
        merchant.sales += sold;
        merchant.primary_retail_unfilled += minus(placed, sold);
        retail.prior_sales += sold;
        retail.retail_orders[good] += placed;
        retail.retail_sold[good] += sold;
    }
}

#[model(LaterActor, collective)]
fn ship_exports(
    merchant: &mut Actor,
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
        let ceiling = asking_price(&config, &view, (works as u64) + (carriage as u64));
        merchant.foreign_price = ticks(ceiling, 0);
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
