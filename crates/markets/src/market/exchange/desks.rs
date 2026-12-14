use super::relationships::portfolio;
use super::*;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::commerce::*;
use bad_econ_world::{
    commerce::broker_actor,
    host::{Books, EconomyHost},
    tables::{actor, firm},
};

const DESK_MINUTES: u64 = 15;
const PRESSURE_SCALE: u32 = 1000;

#[cube]
pub fn capacity(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    let mut available = positive(
        ledger.value(Field::RetailOpen, firm),
        ledger.value(Field::Sales, firm),
    );
    if comptime!(matches!(
        ledger.config.commercial_networks,
        CommercialNetworks::Enabled
    )) {
        let units = ledger.value_at(
            LedgerField::commercial(ledger.config, comptime!(CommercialAccount::BrokerageUnits)),
            firm,
        );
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
    pub fn of(tables: &MarketTables, ledger: &Ledger<'_>, broker: u32) -> Self {
        BrokerLabor {
            capacity: minimum(capacity(ledger, broker), ticks(u32::MAX - 1, 0)).extract(LOW_WORD),
            prior_orders: tables.commercial().portfolios
                [portfolio(ledger.config, broker) + comptime!(SETTLED_ORDERS)],
            minutes: max(ledger.number(Field::BasicLaborMinutes, broker), 1),
            output: ledger.number(Field::BasicOutputTicks, broker),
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
        (closing * output).div_ceil(minutes) - (opening * output).div_ceil(minutes)
    }

    pub fn units(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        broker: u32,
        day: u32,
    ) -> u32 {
        let budget = u64::cast_from(self.capacity);
        let available = budget - min(budget, self.administration(1));
        select(open_desk(config, tables, broker, day), available as u32, 0)
    }
}

#[cube]
pub(super) fn commission_rate(config: &EconomyConfig, tables: &MarketTables, broker: u32) -> u32 {
    let rate =
        tables.commercial().portfolios[portfolio(config, broker) + comptime!(COMMISSION_RATE)];
    select(
        rate > 0,
        rate,
        comptime!(CommercialNetworks::COMMISSION_PER_MILLE),
    )
}

#[cube]
fn take(tables: &mut MarketTables, at: usize) -> u32 {
    let value = tables.commercial().portfolios[at];
    tables.commercial_mut().portfolios[at] = 0;
    value
}

#[cube]
fn take_daily(tables: &mut MarketTables, at: usize) -> Ticks {
    ticks(take(tables, at), take(tables, at + 1))
}

#[cube]
fn sustainable_rate(turnover: u64, cost: u64, markup: u32) -> u32 {
    let mut low = 5u32;
    let mut high = 150u32;
    while low < high {
        let mid = (low + high) / 2;
        let gross = (turnover / 1000) * u64::cast_from(mid)
            + ((turnover % 1000) * u64::cast_from(mid)) / 1000;
        let factor = u64::cast_from(1000 + markup);
        let covered = (gross / factor) * 1000 + ((gross % factor) * 1000) / factor;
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
    tables: &mut MarketTables,
    ledger: &Ledger<'_>,
    broker: u32,
    pressure: u32,
    units: Ticks,
) {
    let config = ledger.config;
    let row = portfolio(config, broker);
    let previous = tables.commercial().portfolios[row + comptime!(PREVIOUS_ORDERS)];
    let orders = take(tables, row + comptime!(SETTLED_ORDERS));
    let returning = take(tables, row + comptime!(REPEAT_ORDERS));
    let turnover = take_daily(tables, row + comptime!(TURNOVER));
    let referrals = take_daily(tables, row + comptime!(REFERRAL_EXPENSE));
    let rate = commission_rate(config, tables, broker);
    let mut next = rate;
    let quiet = tables.commercial().portfolios[row + comptime!(QUIET_DAYS)];
    let mut stalled = equal(turnover, zero());
    if !equal(turnover, zero()) {
        let minutes = max(ledger.number(Field::BasicLaborMinutes, broker), 1);
        let output = max(ledger.number(Field::BasicOutputTicks, broker), 1);
        let mut faults = KernelFaults::none();
        let handling = CheckedTicks::ceiling_ratio(units, minutes, output).accumulate(&mut faults);
        let administration = plus(ticks(orders, 0), ticks(comptime!(DESK_MINUTES as u32), 0)).value;
        let work = plus(handling, administration).accumulate(&mut faults);
        let wages = times(work, max(ledger.number(Field::Wage, broker), 1)).accumulate(&mut faults);
        let cost = plus(wages, referrals).accumulate(&mut faults);
        let margin = min(ledger.number(Field::RetailMargin, broker), 1000);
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
    let experienced = quiet > 0
        || previous > 0
        || orders > 0
        || tables.commercial().portfolios[row + comptime!(FORECAST_ORDERS)] > 0;
    let days = select(stalled && experienced, min(quiet, 65534) + 1, 0);
    if equal(turnover, zero()) && days > 0 && days.is_multiple_of(7) {
        next = max(rate - max(rate / 10, 1), 5);
    }
    tables.commercial_mut().portfolios[row + comptime!(QUIET_DAYS)] = days;
    tables.commercial_mut().portfolios[row + comptime!(COMMISSION_RATE)] = next;
    tables.commercial_mut().portfolios[row + comptime!(PREVIOUS_ORDERS)] = orders;
}

#[cube]
fn open_desk(config: &EconomyConfig, tables: &MarketTables, broker: u32, day: u32) -> bool {
    let quiet = tables.commercial().portfolios[portfolio(config, broker) + comptime!(QUIET_DAYS)];
    quiet < 14 || day % 7 == broker % 7
}

#[cube]
pub(crate) fn staffing(
    tables: &mut MarketTables,
    ledger: &Ledger<'_>,
    control: &mut [u32],
    broker: u32,
    day: u32,
) -> Ticks {
    let config = ledger.config;
    let row = portfolio(config, broker);
    let requests = take_daily(tables, row + comptime!(REQUESTED_ORDERS));
    let units = take_daily(tables, row + comptime!(REQUESTED_UNITS));
    let fees = take_daily(tables, row + comptime!(EXPECTED_FEES));
    let history = &mut tables.commercial_mut().portfolios;
    let sold = ledger.value_at(
        LedgerField::commercial(config, comptime!(CommercialAccount::BrokerageUnits)),
        broker,
    );
    let orders = history[row + comptime!(SETTLED_ORDERS)];
    let minutes = max(ledger.number(Field::BasicLaborMinutes, broker), 1);
    let output = max(ledger.number(Field::BasicOutputTicks, broker), 1);
    let wage = max(ledger.number(Field::Wage, broker), 1);
    let observed_units = maximum(units, sold);
    let observed_orders = maximum(requests, ticks(orders, 0));
    let handling = CheckedTicks::ceiling_ratio(observed_units, minutes, output).record(control);
    let work = plus(
        plus(handling, observed_orders).record(control),
        ticks(comptime!(DESK_MINUTES as u32), 0),
    )
    .record(control);
    let earned = ledger.value_at(
        LedgerField::commercial(config, comptime!(CommercialAccount::Commission)),
        broker,
    );
    let viable = !lt(divide(maximum(earned, fees), wage), work);
    let mut forecasts = Array::<u32>::new(2usize);
    for i in 0..2usize {
        let observed = select(
            viable,
            select(i == 0, observed_units, observed_orders),
            zero(),
        );
        let old = history[row + comptime!(FORECAST_UNITS) + i];
        let recent = min(native(observed), u64::cast_from(u32::MAX)) as u32;
        let forecast = max(
            recent,
            ((3 * u64::cast_from(old) + u64::cast_from(recent)) / 4) as u32,
        );
        history[row + comptime!(FORECAST_UNITS) + i] = forecast;
        forecasts[i] = forecast;
    }
    let quiet = history[row + comptime!(QUIET_DAYS)];
    if quiet >= 14 {
        forecasts[0usize] = max(forecasts[0usize], 1);
        forecasts[1usize] = max(forecasts[1usize], 1);
    }
    let mut service = zero();
    if open_desk(config, tables, broker, day) && forecasts[1usize] > 0 {
        let admin = plus(
            ticks(forecasts[1usize], 0),
            ticks(comptime!(DESK_MINUTES as u32), 0),
        )
        .value;
        service = plus(
            ticks(forecasts[0usize], 0),
            CheckedTicks::ceiling_ratio(admin, output, minutes).record(control),
        )
        .record(control);
    }
    service
}

pub fn open_desks(host: &EconomyHost<'_>) {
    let config = host.config();
    if matches!(config.commercial_networks, CommercialNetworks::Enabled) {
        host.dispatch::<_, MarketTables>(
            open_broker_accounts,
            Tiling::whole(
                ITEMS,
                config.broker_directory.len(),
                host.device().workgroup(),
            ),
            |_| config.commercial_tables(),
        );
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::basic_labor_minutes,
        Actor::basic_output_ticks,
        Actor::inventory,
        Actor::retail_margin,
        Actor::retail_open,
        Actor::wage
    ),
    writes(Firm::brokerage)
)]
fn open_broker_accounts(books: Books, mut tables: Config<MarketTables>, members: Members) {
    let tables = &mut tables.value;
    let slot = members.item;
    if slot < books.config.brokers {
        let actor = broker_actor(tables, slot);
        let mut ledger = Ledger::new(&books.words, &books.config);
        let units =
            LedgerField::commercial(&books.config, comptime!(CommercialAccount::BrokerageUnits));
        let revenue =
            LedgerField::commercial(&books.config, comptime!(CommercialAccount::Commission));
        let used = ledger.value_at(units, actor);
        let open = max(native(ledger.value(Field::RetailOpen, actor)), 1);
        let used_units = min(native(used), open);
        let pressure = if used_units <= u64::MAX / (PRESSURE_SCALE as u64) {
            u32::cast_from(used_units * (PRESSURE_SCALE as u64) / open)
        } else {
            u32::cast_from(used_units / (open / (PRESSURE_SCALE as u64)))
        };
        adjust_rate(tables, &ledger, actor, min(pressure, PRESSURE_SCALE), used);
        ledger.set_at(units, actor, zero());
        ledger.set_at(revenue, actor, zero());
    }
}
