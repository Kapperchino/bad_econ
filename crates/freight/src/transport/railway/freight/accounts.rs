use super::*;
use bad_econ_core::{system, table, table::Unique};
use bad_econ_world::{
    host::Control,
    stock::{each_good, use_input},
    tables::Actor,
};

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
pub(super) fn open_limits(
    mut limit: LimitRow,
    config: EconomyConfig,
    actors: Actors,
    terms: RailTerms,
) {
    let row = limit.id().row();
    if row < config.actors {
        limit.set_available(actors.at(Ref::beside(limit.id())).cash());
    } else {
        let capacity = RegionalCapacity::new(&terms, row - config.actors);
        limit.set_available(capacity.value(
            &actors.at(capacity.holder()),
            comptime!(RailCapacityField::Available),
        ));
    }
}

#[system(over = Limit)]
pub(super) fn release_limits(
    mut limit: LimitRow,
    config: EconomyConfig,
    actors: Actors,
    terms: RailTerms,
) {
    let row = limit.id().row();
    let held = limit.available();
    let left = minus(held, limit.taken());
    if row >= config.actors {
        let demand = maximum(limit.wanted(), limit.preferred());
        let capacity = RegionalCapacity::new(&terms, row - config.actors);
        let mut holder = actors.claim(Unique::<Actor>::assume(capacity.holder()));
        let carried = minus(
            times32(capacity.level(&holder.view()), terms.units_per_level),
            held,
        );
        record_track(&mut holder, &capacity, left, saturated_sum(carried, demand));
    }
    limit.set_available(left);
    limit.set_wanted(zero());
    limit.set_preferred(zero());
    limit.set_taken(zero());
}

#[cube]
fn record_track(holder: &mut ActorRow, capacity: &RegionalCapacity, left: Ticks, demand: Ticks) {
    let previous = capacity.value(&holder.view(), comptime!(RailCapacityField::Demand));
    capacity.set(holder, comptime!(RailCapacityField::Available), left);
    capacity.set(
        holder,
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
    actors: Actors,
    mut control: Control,
    terms: RailTerms,
) {
    let control = &mut control.words;
    let mut holder = actors.claim(Unique::<Actor>::beside(account.own()));
    let cost = account.cost();
    let revenue = account.revenue();
    let refund = account.refund();
    let sold = account.sold();
    let cash = plus(
        minus(holder.cash(), cost),
        plus(revenue, refund).record(control),
    )
    .record(control);
    holder.set_cash(cash);
    let freight = plus(holder.outbound_freight(), cost).record(control);
    holder.set_outbound_freight(minus(freight, refund));
    holder.add_rail_revenue(revenue);
    record_use(&mut holder, account.used());
    let stock = holder.inventory(railway());
    holder.set_inventory(railway(), minus(stock, sold));
    holder.add_sales(sold);
    if !equal(sold, zero()) {
        let coal = good_word(Good::Coal);
        let fuel = holder.inventory(each_good(coal));
        let burned = minimum(fuel_burned(&terms, sold), fuel);
        use_input(&mut holder, coal, fuel, burned);
    }
}
