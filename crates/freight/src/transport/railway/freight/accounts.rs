use super::*;
use bad_econ_core::{system, table};
use bad_econ_world::host::{Books, Control};

#[table]
pub struct Limit {
    available: Ticks,
    wanted: Ticks,
    preferred: Ticks,
    taken: Ticks,
}

#[table]
pub struct Account {
    cost: Ticks,
    refund: Ticks,
    used: Ticks,
    sold: Ticks,
    revenue: Ticks,
}

#[cube]
pub(super) fn purse(seller: u32) -> Ref<Limit> {
    Ref::<Limit>::new(seller)
}

#[cube]
pub(super) fn track(config: &EconomyConfig, region: u32) -> Ref<Limit> {
    Ref::<Limit>::new(config.actors + region)
}

#[cube]
pub(super) fn contested(limits: &Limits, limit: Ref<Limit>) -> bool {
    let limit = limits.at(limit);
    lt(limit.available(), limit.wanted())
}

#[system(over = Limit)]
pub(super) fn open_limits(mut limit: LimitRow, books: Books, terms: RailTerms) {
    let config = &books.config;
    let ledger = Ledger::new(&books.words, config);
    let row = limit.id().row();
    if row < config.actors {
        limit.set_available(ledger.value(Field::Cash, row));
    } else {
        let capacity = RegionalCapacity::new(&terms, row - config.actors);
        limit.set_available(capacity.value(&ledger, comptime!(RailCapacityField::Available)));
    }
}

#[system(over = Limit)]
pub(super) fn release_limits(mut limit: LimitRow, mut books: Books, terms: RailTerms) {
    let row = limit.id().row();
    let held = limit.available();
    let left = minus(held, limit.taken());
    if row >= books.config.actors {
        let demand = maximum(limit.wanted(), limit.preferred());
        let capacity = RegionalCapacity::new(&terms, row - books.config.actors);
        let mut ledger = Ledger::new(&books.words, &books.config);
        let carried = minus(
            times32(capacity.level(&ledger), terms.units_per_level),
            held,
        );
        record_track(&mut ledger, &capacity, left, saturated_sum(carried, demand));
    }
    limit.set_available(left);
    limit.set_wanted(zero());
    limit.set_preferred(zero());
    limit.set_taken(zero());
}

#[cube]
fn record_track(ledger: &mut Ledger<'_>, capacity: &RegionalCapacity, left: Ticks, demand: Ticks) {
    let previous = capacity.value(&*ledger, comptime!(RailCapacityField::Demand));
    capacity.set(ledger, comptime!(RailCapacityField::Available), left);
    capacity.set(
        ledger,
        comptime!(RailCapacityField::Demand),
        maximum(previous, demand),
    );
}

#[cube]
fn saturated_sum(left: Ticks, right: Ticks) -> Ticks {
    let sum = plus(left, right);
    select(sum.faults.is_empty(), sum.value, ticks(u32::MAX, u32::MAX))
}

#[system(over = Account)]
pub(super) fn settle_accounts(
    account: AccountRow,
    mut books: Books,
    mut control: Control,
    terms: RailTerms,
) {
    let config = &books.config;
    let control = &mut control.words;
    let mut ledger = Ledger::new(&books.words, config);
    let id = account.id().row();
    let cost = account.cost();
    let revenue = account.revenue();
    let refund = account.refund();
    let sold = account.sold();
    let cash = plus(
        minus(ledger.value(Field::Cash, id), cost),
        plus(revenue, refund).record(control),
    )
    .record(control);
    ledger.set(Field::Cash, id, cash);
    let freight = plus(ledger.value(Field::OutboundFreight, id), cost).record(control);
    ledger.set(Field::OutboundFreight, id, minus(freight, refund));
    ledger.increase(control, Field::RailRevenue, id, revenue);
    record_use(&mut ledger, control, id, account.used());
    let stock = ledger.value(Field::Railway, id);
    ledger.set(Field::Railway, id, minus(stock, sold));
    ledger.increase(control, Field::Sales, id, sold);
    if !equal(sold, zero()) {
        let coal = good_word(Good::Coal);
        let fuel = ledger.good_value(GoodAccount::Inventory, coal, id);
        let burned = minimum(fuel_burned(&terms, sold), fuel);
        ledger.use_input(control, coal, id, fuel, burned);
    }
}
