use super::*;

#[cube]
pub(in crate::simulation::economy) fn capacity(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    let mut available = positive(
        ledger.value(Field::RetailOpen, firm),
        ledger.value(Field::Sales, firm),
    );
    if comptime!(matches!(
        ledger.config.commercial_networks,
        CommercialNetworks::Enabled
    )) {
        let units = ledger.value_at(
            relationships::field(ledger.config, comptime!(CommercialAccount::BrokerageUnits)),
            firm,
        );
        available = positive(available, units);
    }
    available
}

#[derive(CubeType)]
pub(super) struct BrokerLabor {
    pub(super) capacity: u32,
    pub(super) prior_orders: u32,
    pub(super) minutes: u32,
    pub(super) output: u32,
}

#[cube]
impl BrokerLabor {
    pub(super) fn load(config: &EconomyConfig, tables: &MarketTables, broker: u32) -> Self {
        BrokerLabor {
            capacity: broker_value(config, tables, broker, comptime!(BrokerField::Capacity)),
            prior_orders: broker_value(config, tables, broker, comptime!(BrokerField::PriorOrders)),
            minutes: max(
                broker_value(config, tables, broker, comptime!(BrokerField::LaborMinutes)),
                1,
            ),
            output: broker_value(config, tables, broker, comptime!(BrokerField::Output)),
        }
    }

    pub(super) fn administration(&self, prior: u32, orders: u32) -> u64 {
        let minutes = u64::cast_from(self.minutes);
        let output = u64::cast_from(self.output);
        let setup = comptime!(relationships::DESK_MINUTES);
        let previous = u64::cast_from(prior);
        let total = previous + u64::cast_from(orders);
        let opening = select(previous > 0, previous + setup, 0u64);
        let closing = select(total > 0, total + setup, 0u64);
        (closing * output + minutes - 1) / minutes - (opening * output + minutes - 1) / minutes
    }

    fn prefers_service(&self, stock: Ticks, margin: u32, volume: Ticks, income: Ticks) -> bool {
        let overhead = self.administration(self.prior_orders, 1);
        let handling = native(volume) + overhead;
        let displaced = min(min(native(stock), u64::cast_from(self.capacity)), handling);
        lt(times(ticks(displaced as u32, 0), margin).value, income)
    }

    pub(super) fn serves(
        &self,
        config: &EconomyConfig,
        stock: Ticks,
        margin: u32,
        volume: Ticks,
        income: Ticks,
    ) -> bool {
        comptime!(config.commercial_networks == CommercialNetworks::Information)
            || self.prefers_service(stock, margin, volume, income)
    }

    pub(super) fn quote(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        broker: u32,
        day: u32,
        opening: u32,
    ) -> u32 {
        let quoted = match comptime!(config.commercial_networks) {
            CommercialNetworks::Information => u32::new(comptime!(i64::from(u32::MAX - 1))),
            _ => self.grant(0, 0, opening),
        };
        let desk_open = comptime!(config.commercial_networks == CommercialNetworks::Information)
            || relationships::open_desk(config, tables, broker, day);
        select(desk_open, quoted, 0)
    }

    pub(super) fn grant(&self, before: u64, preceding: u32, wanted: u32) -> u32 {
        let budget = u64::cast_from(self.capacity);
        let overhead = self.administration(self.prior_orders, preceding + 1);
        let available = budget - min(budget, overhead);
        min(u64::cast_from(wanted), available - min(available, before)) as u32
    }
}

#[cube]
pub(super) fn commission(ask: u32, amount: Ticks, rate: u32) -> Ticks {
    let gross = times(amount, ask);
    ratio_fixed(gross.value, rate, comptime!(POLICY_SCALE)).value
}

#[cube]
pub(super) fn funded_quantity(
    ask: u32,
    rate: u32,
    budget: u32,
    cash: Ticks,
    total: Ticks,
) -> Ticks {
    let scale = comptime!(POLICY_SCALE as u64);
    let funds = native(cash);
    let unit = u64::cast_from(budget) * scale + u64::cast_from(ask) * u64::cast_from(rate);
    if budget > 0
        && rate <= comptime!(POLICY_SCALE)
        && unit <= u64::cast_from(u32::MAX) * scale
        && funds <= (u64::MAX - (scale - 1)) / scale
    {
        let available = funds * scale + (scale - 1);
        let full = unit <= u64::cast_from(u32::MAX)
            && total.extract(HIGH_WORD) == 0
            && u64::cast_from(total.extract(LOW_WORD)) * u64::cast_from(unit as u32) <= available;
        let units = if full {
            native(total)
        } else if unit > available {
            u64::new(0)
        } else if available <= u64::cast_from(u32::MAX) {
            u64::cast_from(available as u32 / unit as u32)
        } else {
            available / unit
        };
        let quantity = min(native(total), units);
        ticks(quantity as u32, (quantity >> 32) as u32)
    } else {
        let maximum_fee = (u64::cast_from(ask) * u64::cast_from(rate)
            + comptime!(POLICY_SCALE as u64 - 1))
            / comptime!(POLICY_SCALE as u64);
        let estimated = min(
            u64::cast_from(u32::MAX),
            u64::cast_from(budget) + maximum_fee,
        ) as u32;
        let bounded = minimum(total, divide(cash, max(estimated, 1)));
        let mut lower = native(bounded);
        let mut upper = native(minimum(total, divide(cash, max(budget, 1))));
        while lower < upper {
            let amount = lower + (upper - lower + 1) / 2;
            let count = ticks(amount as u32, (amount >> 32) as u32);
            let cost = times(count, budget);
            let sum = plus(cost.value, commission(ask, count, rate));
            let funded = cost.faults.is_empty() && sum.faults.is_empty() && !lt(cash, sum.value);
            lower = select(funded, amount, lower);
            upper = select(funded, upper, amount - 1);
        }
        ticks(lower as u32, (lower >> 32) as u32)
    }
}

#[cube]
pub(super) fn unit_fee(fee: Ticks, amount: Ticks) -> u32 {
    let denominator = max(native(amount), 1u64);
    u32::cast_from(native(fee) / denominator)
}

const REFERRAL_DIVISOR: u32 = 4;

#[cube]
fn referral_fee(amount: Ticks) -> Ticks {
    divide_fixed(amount, comptime!(REFERRAL_DIVISOR))
}

#[cube]
pub(super) fn net_of_referral(gross: Ticks) -> Ticks {
    minus(gross, referral_fee(gross))
}

#[derive(CubeType)]
pub(super) struct Referral {
    pub(super) first: u32,
    pub(super) second: u32,
    pub(super) third: u32,
}

#[cube]
impl Referral {
    pub(super) fn direct() -> Self {
        Referral {
            first: no_actor(),
            second: no_actor(),
            third: no_actor(),
        }
    }

    pub(super) fn includes(&self, broker: u32) -> bool {
        self.first == broker || self.second == broker || self.third == broker
    }

    pub(super) fn record(&self, config: &EconomyConfig, tables: &mut MarketTables, buyer: u32) {
        write(config, tables, buyer, self.first, comptime!(Column::Parent));
        write(
            config,
            tables,
            buyer,
            self.second,
            comptime!(Column::ParentSecond),
        );
        write(
            config,
            tables,
            buyer,
            self.third,
            comptime!(Column::ParentThird),
        );
    }

    fn of(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Self {
        Referral {
            first: read(config, tables, buyer, comptime!(Column::Parent)),
            second: read(config, tables, buyer, comptime!(Column::ParentSecond)),
            third: read(config, tables, buyer, comptime!(Column::ParentThird)),
        }
    }
}

#[derive(CubeType)]
pub(super) struct ReferralShares {
    pub(super) parents: Referral,
    pub(super) first: Ticks,
    pub(super) second: Ticks,
    pub(super) third: Ticks,
    pub(super) income: Ticks,
}

#[cube]
impl ReferralShares {
    pub(super) fn of(
        config: &EconomyConfig,
        tables: &MarketTables,
        buyer: u32,
        gross: Ticks,
    ) -> Self {
        let parents = Referral::of(config, tables, buyer);
        let first = parents.first < config.actors;
        let second = first && parents.second < config.actors;
        let third = second && parents.third < config.actors;
        let access = select(first, referral_fee(gross), zero());
        let onward = select(second, referral_fee(access), zero());
        let last = select(third, referral_fee(onward), zero());
        ReferralShares {
            parents,
            first: minus(access, onward),
            second: minus(onward, last),
            third: last,
            income: minus(gross, access),
        }
    }
}

#[derive(CubeType)]
pub(super) struct Wide {
    pub(super) value: u64,
    pub(super) overflow: u32,
}

#[cube]
impl Wide {
    pub(super) fn zero() -> Wide {
        Wide {
            value: 0,
            overflow: 0,
        }
    }

    pub(super) fn add(&mut self, amount: u64) {
        let next = self.value + amount;
        self.overflow |= u32::cast_from(next < self.value);
        self.value = next;
    }

    pub(super) fn merge(&mut self, other: &Wide) {
        self.add(other.value);
        self.overflow |= other.overflow;
    }

    pub(super) fn total(&self, members: &Members) -> Wide {
        let mut tree = workgroup::WideSumTree::new(self.value, self.overflow, members);
        WorkgroupTree::reduce::<workgroup::WideSumTree>(&mut tree, members);
        let total = Wide {
            value: tree.values[0],
            overflow: tree.flags[0],
        };
        sync_cube();
        total
    }

    pub(super) fn ticks(&self) -> Ticks {
        ticks(self.value as u32, (self.value >> 32) as u32)
    }

    pub(super) fn onto(&self, base: Ticks) -> CheckedTicks {
        let mut sum = plus(base, self.ticks());
        if self.overflow != 0 {
            sum.faults.insert(KernelFaults::new(comptime!(
                FaultFlags::ARITHMETIC_OVERFLOW
            )));
        }
        sum
    }
}

#[derive(CubeType)]
pub(super) struct RequestedWork {
    pub(super) units: Ticks,
    pub(super) fee: Ticks,
}

#[cube]
impl RequestedWork {
    pub(super) fn of(
        config: &EconomyConfig,
        tables: &MarketTables,
        buyer: u32,
        broker: u32,
    ) -> Self {
        let units = read_wide(config, tables, buyer, comptime!(WideColumn::Quantity));
        let gross = commission(
            read(config, tables, buyer, comptime!(Column::Ask)),
            units,
            relationships::commission_rate(config, tables, broker),
        );
        let fee = select(
            read(config, tables, buyer, comptime!(Column::Parent)) < config.actors,
            net_of_referral(gross),
            gross,
        );
        RequestedWork {
            units,
            fee: congestion::expected(fee, read(config, tables, buyer, comptime!(Column::Risk))),
        }
    }
}
