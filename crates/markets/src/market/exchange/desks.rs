use super::*;
use crate::market::eligibility::Trader;
use bad_econ_core::{
    system,
    table::{At, Unique},
};
use bad_econ_world::{
    business::HandlingBatch,
    commerce::portfolios::portfolio_of,
    tables::{
        Actor, ActorView, Actors, Broker, BrokerRow, Brokerage, FirmView, Firms, Portfolio,
        PortfolioRow, Portfolios,
    },
    world::World,
};

pub(super) const DESK_MINUTES: u64 = 15;
const PRESSURE_SCALE: u32 = 1000;

#[cube]
pub fn capacity(config: &EconomyConfig, firm: &ActorView, retail: &FirmView) -> Ticks {
    let mut available = positive(firm.retail_open(), firm.sales());
    if comptime!(matches!(
        config.commercial_networks,
        CommercialNetworks::Enabled
    )) {
        let units = retail.brokerage(At::<Brokerage>::new(comptime!(
            CommercialAccount::BrokerageUnits as u32
        )));
        available = positive(available, units);
    }
    available
}

#[derive(CubeType)]
pub struct BrokerLabor {
    pub capacity: u32,
    pub prior_orders: u32,
    pub minutes: u32,
    pub output: u32,
}

#[cube]
impl BrokerLabor {
    pub fn of(config: &EconomyConfig, portfolios: &Portfolios, broker: &Trader) -> Self {
        let batch = HandlingBatch::of(config, &broker.actor);
        BrokerLabor {
            capacity: minimum(
                capacity(config, &broker.actor, &broker.retail),
                ticks(u32::MAX - 1, 0),
            )
            .extract(LOW_WORD),
            prior_orders: portfolios
                .live(portfolio_of(config, broker.row()))
                .settled_orders(),
            minutes: batch.minutes,
            output: batch.units,
        }
    }

    pub fn administration(&self, orders: u32) -> u64 {
        let minutes = u64::cast_from(self.minutes);
        let output = u64::cast_from(self.output);
        let setup = comptime!(DESK_MINUTES);
        let previous = u64::cast_from(self.prior_orders);
        let total = previous + u64::cast_from(orders);
        let opening = select(previous > 0, previous + setup, 0u64);
        let closing = select(total > 0, total + setup, 0u64);
        quotient_up(closing * output, minutes) - quotient_up(opening * output, minutes)
    }

    pub fn units(
        &self,
        config: &EconomyConfig,
        portfolios: &Portfolios,
        broker: u32,
        day: u32,
    ) -> u32 {
        let budget = u64::cast_from(self.capacity);
        let available = budget - min(budget, self.administration(1));
        let quiet = portfolios.at(portfolio_of(config, broker)).quiet_days();
        select(open_desk(quiet, broker, day), available as u32, 0)
    }
}

#[cube]
pub(super) fn commission_rate(posted: u32) -> u32 {
    select(
        posted > 0,
        posted,
        comptime!(CommercialNetworks::COMMISSION_PER_MILLE),
    )
}

#[cube]
fn per_thousand(amount: u64, rate: u64) -> u64 {
    quotient(amount, 1000) * rate + quotient(remainder(amount, 1000) * rate, 1000)
}

#[cube]
fn sustainable_rate(turnover: u64, cost: u64, markup: u32) -> u32 {
    let mut low = 5u32;
    let mut high = 150u32;
    while low < high {
        let mid = (low + high) / 2;
        let gross = per_thousand(turnover, u64::cast_from(mid));
        let factor = u64::cast_from(1000 + markup);
        let covered =
            quotient(gross, factor) * 1000 + quotient(remainder(gross, factor) * 1000, factor);
        if covered >= cost {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

#[cube]
fn adjust_rate(
    config: &EconomyConfig,
    portfolio: &mut PortfolioRow,
    broker: &ActorView,
    pressure: u32,
    units: Ticks,
) {
    let previous = portfolio.previous_orders();
    let orders = portfolio.settled_orders();
    let returning = portfolio.repeat_orders();
    let turnover = portfolio.turnover();
    let referrals = portfolio.referral_expense();
    let rate = commission_rate(portfolio.commission_rate());
    let mut next = rate;
    let quiet = portfolio.quiet_days();
    let mut stalled = equal(turnover, zero());
    if !equal(turnover, zero()) {
        let batch = HandlingBatch::of(config, broker);
        let mut faults = KernelFaults::none();
        let handling = CheckedTicks::ceiling_ratio(units, batch.minutes, max(batch.units, 1))
            .accumulate(&mut faults);
        let administration = plus(ticks(orders, 0), ticks(comptime!(DESK_MINUTES as u32), 0)).value;
        let work = plus(handling, administration).accumulate(&mut faults);
        let wages = times(work, max(broker.wage().extract(LOW_WORD), 1)).accumulate(&mut faults);
        let cost = plus(wages, referrals).accumulate(&mut faults);
        let margin = min(broker.retail_margin().extract(LOW_WORD), 1000);
        let retained = returning >= ceildiv(previous, 2) && orders >= previous;
        let markup = select(
            pressure >= 850 && retained,
            margin + margin / 2,
            select(pressure <= 250 || !retained, margin / 2, margin),
        );
        let target = sustainable_rate(
            native(turnover),
            select(faults.is_empty(), native(cost), u64::MAX),
            markup,
        );
        let gross = ratio_fixed(turnover, rate, comptime!(POLICY_SCALE)).value;
        stalled = rate == 150 && (lt(gross, cost) || !faults.is_empty());
        let step = ceildiv(max(rate, target) - min(rate, target), 4);
        next = select(rate < target, rate + step, rate - step);
    }
    let experienced = quiet > 0 || previous > 0 || orders > 0 || portfolio.forecast_orders() > 0;
    let days = select(stalled && experienced, min(quiet, 65534) + 1, 0);
    if equal(turnover, zero()) && days > 0 && days.is_multiple_of(7) {
        next = max(rate - max(rate / 10, 1), 5);
    }
    portfolio.set_settled_orders(0);
    portfolio.set_repeat_orders(0);
    portfolio.set_turnover(zero());
    portfolio.set_referral_expense(zero());
    portfolio.set_quiet_days(days);
    portfolio.set_commission_rate(next);
    portfolio.set_previous_orders(orders);
}

#[cube]
fn open_desk(quiet: u32, broker: u32, day: u32) -> bool {
    quiet < 14 || day % 7 == broker % 7
}

#[cube]
fn forecast(held: u32, observed: Ticks) -> u32 {
    let recent = min(native(observed), u64::cast_from(u32::MAX)) as u32;
    max(
        recent,
        ((3 * u64::cast_from(held) + u64::cast_from(recent)) / 4) as u32,
    )
}

#[cube]
pub(crate) fn staffing(
    config: &EconomyConfig,
    portfolios: &Portfolios,
    desk: &ActorView,
    retail: &FirmView,
    day: u32,
    control: &mut [u32],
) -> Ticks {
    let broker = desk.id().row();
    let mut portfolio = portfolios.claim(Unique::<Portfolio>::assume(portfolio_of(config, broker)));
    let requests = portfolio.requested_orders();
    let units = portfolio.requested_units();
    let fees = portfolio.expected_fees();
    portfolio.set_requested_orders(zero());
    portfolio.set_requested_units(zero());
    portfolio.set_expected_fees(zero());
    let sold = retail.brokerage(At::<Brokerage>::new(comptime!(
        CommercialAccount::BrokerageUnits as u32
    )));
    let orders = portfolio.settled_orders();
    let batch = HandlingBatch::of(config, desk);
    let minutes = batch.minutes;
    let output = max(batch.units, 1);
    let wage = max(desk.wage().extract(LOW_WORD), 1);
    let observed_units = maximum(units, sold);
    let observed_orders = maximum(requests, ticks(orders, 0));
    let handling = CheckedTicks::ceiling_ratio(observed_units, minutes, output).record(control);
    let work = plus(
        plus(handling, observed_orders).record(control),
        ticks(comptime!(DESK_MINUTES as u32), 0),
    )
    .record(control);
    let earned = retail.brokerage(At::<Brokerage>::new(comptime!(
        CommercialAccount::Commission as u32
    )));
    let viable = !lt(divide(maximum(earned, fees), wage), work);
    let mut expected_units = forecast(
        portfolio.forecast_units(),
        select(viable, observed_units, zero()),
    );
    let mut expected_orders = forecast(
        portfolio.forecast_orders(),
        select(viable, observed_orders, zero()),
    );
    portfolio.set_forecast_units(expected_units);
    portfolio.set_forecast_orders(expected_orders);
    let quiet = portfolio.quiet_days();
    if quiet >= 14 {
        expected_units = max(expected_units, 1);
        expected_orders = max(expected_orders, 1);
    }
    let mut service = zero();
    if open_desk(quiet, broker, day) && expected_orders > 0 {
        let admin = plus(
            ticks(expected_orders, 0),
            ticks(comptime!(DESK_MINUTES as u32), 0),
        )
        .value;
        service = plus(
            ticks(expected_units, 0),
            CheckedTicks::ceiling_ratio(admin, output, minutes).record(control),
        )
        .record(control);
    }
    service
}

pub fn open_desks(world: &World) {
    if world.config().commercial_networks == CommercialNetworks::Enabled {
        world.play().run(open_broker_accounts);
    }
}

#[system(over = Broker)]
fn open_broker_accounts(
    broker: BrokerRow,
    config: EconomyConfig,
    actors: Actors,
    firms: Firms,
    portfolios: Portfolios,
) {
    let firm = desk_of(&broker);
    let desk = actors.at(firm.target());
    let mut retail = firms.claim_of(firm);
    let units = At::<Brokerage>::new(comptime!(CommercialAccount::BrokerageUnits as u32));
    let used = retail.brokerage(units);
    let open = max(native(desk.retail_open()), 1);
    let used_units = min(native(used), open);
    let pressure = if used_units <= u64::MAX / (PRESSURE_SCALE as u64) {
        u32::cast_from(used_units * (PRESSURE_SCALE as u64) / open)
    } else {
        u32::cast_from(used_units / (open / (PRESSURE_SCALE as u64)))
    };
    let mut portfolio = portfolios.claim(Unique::<Portfolio>::assume(portfolio_of(
        &config,
        firm.row(),
    )));
    adjust_rate(
        &config,
        &mut portfolio,
        &desk,
        min(pressure, PRESSURE_SCALE),
        used,
    );
    retail.set_brokerage(units, zero());
    retail.set_brokerage(
        At::<Brokerage>::new(comptime!(CommercialAccount::Commission as u32)),
        zero(),
    );
}

#[cube]
pub(super) fn desk_of(broker: &BrokerRow) -> Unique<Actor> {
    Unique::<Actor>::assume(broker.firm())
}
