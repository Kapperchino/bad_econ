use crate::{
    domain::{Good, ObservationSnapshot, QuoteDistribution, demography::Occupation},
    runtime::RuntimeState,
};
use std::{
    collections::VecDeque,
    fmt,
    ops::{Deref, RangeInclusive},
};

pub enum DisplayState {
    Initializing,
    Active(RuntimeState),
    Unavailable(String),
}
impl DisplayState {
    pub fn label(&self) -> String {
        match self {
            Self::Initializing => "Initializing simulation...".into(),
            Self::Active(state) => format!("{state:?}"),
            Self::Unavailable(message) => format!("Fault: {message}"),
        }
    }
    pub fn failed(&self) -> bool {
        matches!(
            self,
            Self::Unavailable(_) | Self::Active(RuntimeState::Fault { .. })
        )
    }
}

pub struct ComparisonRun {
    pub seed: u64,
    pub horizon: u64,
    pub history: VecDeque<ObservationSnapshot>,
}
impl ComparisonRun {
    pub fn at_day(&self, day: u64) -> Option<&ObservationSnapshot> {
        self.history
            .binary_search_by_key(&day, |snapshot| snapshot.day)
            .ok()
            .map(|index| &self.history[index])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunTarget {
    Open,
    UntilDay(u64),
}
impl RunTarget {
    pub fn reached(self, day: u64) -> bool {
        match self {
            Self::Open => false,
            Self::UntilDay(horizon) => day >= horizon,
        }
    }
}

enumerated! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Period {
        #[default]
        Month,
        Year,
        FiveYears,
        All,
    }
}
impl Period {
    pub fn label(self) -> &'static str {
        match self {
            Self::Month => "30 days",
            Self::Year => "1 year",
            Self::FiveYears => "5 years",
            Self::All => "All history",
        }
    }
    pub fn days(self, last: u64, history: &VecDeque<ObservationSnapshot>) -> RangeInclusive<u64> {
        let first = history
            .front()
            .map_or(last, |point| point.day)
            .max(self.first_day(last));
        first..=last
    }

    pub fn first_day(self, day: u64) -> u64 {
        match self {
            Self::Month => day.saturating_sub(29),
            Self::Year => day.saturating_sub(364),
            Self::FiveYears => day.saturating_sub(1824),
            Self::All => 0,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeriesSelection {
    #[default]
    All,
    Only(usize),
}
impl SeriesSelection {
    pub fn includes(self, series: usize) -> bool {
        match self {
            Self::All => true,
            Self::Only(selected) => series == selected,
        }
    }
}

#[derive(Clone, Copy)]
pub enum ValueFormat {
    Money,
    Quantity,
}

#[derive(Clone, Copy)]
pub enum Scale {
    Observed,
    Percent,
}

enumerated! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Menu {
        #[default]
        Overview,
        Market,
        Industry,
        Population,
        Finance,
    }
}
impl Menu {
    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Market => "Market",
            Self::Industry => "Industry",
            Self::Population => "Population",
            Self::Finance => "Finance",
        }
    }
    pub fn description(self) -> &'static str {
        match self {
            Self::Overview => "The state of the economy",
            Self::Market => "Goods, prices & supply",
            Self::Industry => "Production & enterprise",
            Self::Population => "People, occupations & living conditions",
            Self::Finance => "Credit & obligations",
        }
    }
    pub fn charts(self) -> &'static [Chart] {
        match self {
            Self::Overview => &[
                Chart::Employment,
                Chart::Unemployment,
                Chart::Cash,
                Chart::Money,
            ],
            Self::Market => &[
                Chart::Prices,
                Chart::Production,
                Chart::Consumption,
                Chart::Inputs,
                Chart::Inventories,
                Chart::Transit,
                Chart::Shortages,
            ],
            Self::Industry => &[
                Chart::Profits,
                Chart::Accounts,
                Chart::BusinessTypes,
                Chart::Industries,
                Chart::Businesses,
                Chart::BusinessChanges,
                Chart::Wages,
                Chart::Research,
            ],
            Self::Population => &[
                Chart::Occupations,
                Chart::Population,
                Chart::Deaths,
                Chart::Demography,
                Chart::Housing,
            ],
            Self::Finance => &[
                Chart::Credit,
                Chart::Debt,
                Chart::Rent,
                Chart::Arrears,
                Chart::Taxes,
            ],
        }
    }
}

#[derive(Clone, Copy)]
pub struct Reading<'a> {
    pub snapshot: &'a ObservationSnapshot,
    pub previous: Option<&'a ObservationSnapshot>,
}

impl<'a> Reading<'a> {
    pub fn at(history: &'a VecDeque<ObservationSnapshot>, index: usize) -> Self {
        Self {
            snapshot: &history[index],
            previous: index.checked_sub(1).map(|prior| &history[prior]),
        }
    }

    pub fn span(
        history: &'a VecDeque<ObservationSnapshot>,
        days: RangeInclusive<u64>,
    ) -> impl Iterator<Item = Self> + Clone {
        let start = history.partition_point(|point| point.day < *days.start());
        let end = history.partition_point(|point| point.day <= *days.end());
        (start..end).map(move |index| Self::at(history, index))
    }

    fn daily(self, value: f64) -> f64 {
        match self.snapshot.day {
            0 => f64::NAN,
            _ => value,
        }
    }

    fn change(self, field: impl Fn(&ObservationSnapshot) -> u64) -> f64 {
        self.previous
            .filter(|prior| self.snapshot.day > prior.day)
            .and_then(|prior| {
                field(self.snapshot)
                    .checked_sub(field(prior))
                    .map(|change| change as f64 / (self.snapshot.day - prior.day) as f64)
            })
            .unwrap_or(f64::NAN)
    }
}

impl Deref for Reading<'_> {
    type Target = ObservationSnapshot;

    fn deref(&self) -> &ObservationSnapshot {
        self.snapshot
    }
}

#[derive(Clone, Copy)]
pub enum SeriesName {
    Text(&'static str),
    Good(Good),
    Occupation(Occupation),
}

impl fmt::Display for SeriesName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(text) => formatter.write_str(text),
            Self::Good(good) => fmt::Display::fmt(good, formatter),
            Self::Occupation(occupation) => formatter.write_str(occupation.label()),
        }
    }
}

#[derive(Clone, Copy)]
enum Measure {
    Listed(fn(Reading) -> f64),
    Good(fn(Reading, Good) -> f64, Good),
    Occupation(fn(Reading, Occupation) -> f64, Occupation),
}

#[derive(Clone, Copy)]
pub struct Series {
    pub index: usize,
    pub name: SeriesName,
    measure: Measure,
}

impl Series {
    pub fn value(self, reading: Reading) -> f64 {
        match self.measure {
            Measure::Listed(value) => value(reading),
            Measure::Good(value, good) => value(reading, good),
            Measure::Occupation(value, occupation) => value(reading, occupation),
        }
    }
}

pub struct Line {
    name: &'static str,
    value: fn(Reading) -> f64,
}

impl Line {
    const fn new(name: &'static str, value: fn(Reading) -> f64) -> Self {
        Self { name, value }
    }
}

pub enum Lines {
    Listed(&'static [Line]),
    Goods(fn(Reading, Good) -> f64),
    Occupations(fn(Reading, Occupation) -> f64),
}

impl Lines {
    fn len(&self) -> usize {
        match self {
            Self::Listed(lines) => lines.len(),
            Self::Goods(_) => Good::COUNT,
            Self::Occupations(_) => Occupation::ALL.len(),
        }
    }

    fn series(&self, index: usize) -> Series {
        match *self {
            Self::Listed(lines) => Series {
                index,
                name: SeriesName::Text(lines[index].name),
                measure: Measure::Listed(lines[index].value),
            },
            Self::Goods(value) => Series {
                index,
                name: SeriesName::Good(Good::ALL[index]),
                measure: Measure::Good(value, Good::ALL[index]),
            },
            Self::Occupations(value) => Series {
                index,
                name: SeriesName::Occupation(Occupation::ALL[index]),
                measure: Measure::Occupation(value, Occupation::ALL[index]),
            },
        }
    }
}

pub struct ChartSpec {
    pub tab: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    pub menu: Menu,
    pub format: ValueFormat,
    pub scale: Scale,
    pub description: &'static str,
    lines: Lines,
}

impl ChartSpec {
    pub fn series(&self) -> impl Iterator<Item = Series> + Clone {
        (0..self.lines.len()).map(|index| self.lines.series(index))
    }

    pub fn series_count(&self) -> usize {
        self.lines.len()
    }
}

macro_rules! charts {
    ($(ChartSpec { chart: $chart:ident, $($field:ident: $value:expr),+ $(,)? }),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Chart {
            $($chart),+
        }

        impl Chart {
            pub const ALL: [Self; [$(Chart::$chart),+].len()] = [$(Chart::$chart),+];

            pub fn spec(self) -> &'static ChartSpec {
                match self {
                    $(Self::$chart => {
                        static SPEC: ChartSpec = ChartSpec { $($field: $value),+ };
                        &SPEC
                    })+
                }
            }
        }
    };
}

charts![
    ChartSpec {
        chart: Employment,
        tab: "Employment",
        label: "Labor status",
        unit: "count",
        menu: Menu::Overview,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Wage workers", |r| r
                .daily(r.economy.wage_employed(r.employed) as f64)),
            Line::new("Unemployed", |r| r.daily(
                r.economy
                    .workforce
                    .saturating_sub(r.economy.wage_employed(r.employed)) as f64
            )),
            Line::new("Farmers with paid work", |r| r
                .daily(r.economy.rural_employed as f64)),
            Line::new("Farmers without paid work", |r| r.daily(
                r.economy
                    .subsistence
                    .saturating_sub(r.economy.rural_employed) as f64
            )),
            Line::new("Inactive", |r| r.daily(r.economy.inactive as f64))
        ]),
        description: "Paid work counts people who worked a paid shift that day, including farmers. Workers can keep a job through an idle day. Subsistence counts farmers with land. Inactive includes people unavailable for work.",
    },
    ChartSpec {
        chart: Unemployment,
        tab: "Unemployment",
        label: "Unemployment rate",
        unit: "%",
        menu: Menu::Overview,
        format: ValueFormat::Quantity,
        scale: Scale::Percent,
        lines: Lines::Listed(&[Line::new("No paid work", |r| r
            .population
            .unemployment_rate()
            .filter(|_| r.day > 0)
            .unwrap_or(f64::NAN))]),
        description: "Share of unemployed people among wage workers and unemployed people. Available after the first simulated day.",
    },
    ChartSpec {
        chart: Cash,
        tab: "Cash brackets",
        label: "Liquid cash distribution",
        unit: "count",
        menu: Menu::Overview,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("0", bracket::<0, 1>),
            Line::new("1-15", bracket::<1, 5>),
            Line::new("16-255", bracket::<5, 9>),
            Line::new("256-4,095", bracket::<9, 13>),
            Line::new("4,096-65,535", bracket::<13, 17>),
            Line::new("65,536-1,048,575", bracket::<17, 21>),
            Line::new("1,048,576-16,777,215", bracket::<21, 25>),
            Line::new("16,777,216+", bracket::<25, 64>)
        ]),
        description: "Cohort runs count people by their share of pooled cash. Legacy household runs count accounts by their cash balance.",
    },
    ChartSpec {
        chart: Money,
        tab: "Money",
        label: "Spendable cash by sector",
        unit: "cash",
        menu: Menu::Overview,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Population", |r| r.economy.household_cash as f64),
            Line::new("Businesses", |r| r
                .economy
                .firm_cash
                .iter()
                .map(|&cash| cash as f64)
                .sum()),
            Line::new("Financial institutions", |r| r.financial_cash as f64)
        ]),
        description: "Closing spendable cash. Escrow, payroll reserves and tax treasuries are shown separately from spendable balances.",
    },
    ChartSpec {
        chart: Prices,
        tab: "Prices",
        label: "Mean asking prices",
        unit: "cash / tick",
        menu: Menu::Market,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| quote_mean(r.markets[slot(good)].prices)),
        description: "Mean firm asking prices, not transaction-weighted prices. Missing industries have no observation.",
    },
    ChartSpec {
        chart: Production,
        tab: "Production",
        label: "Goods produced per day",
        unit: "ticks / day",
        menu: Menu::Market,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| r.change(|s| s.produced[slot(good)])),
        description: "Total new output from businesses and households. Computed from changes in cumulative production; inventories and resold goods are not new production.",
    },
    ChartSpec {
        chart: Consumption,
        tab: "Consumption",
        label: "Final consumption per day",
        unit: "ticks / day",
        menu: Menu::Market,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| r.change(|s| s.consumption[slot(good)])),
        description: "Goods consumed by households and other final uses, including expiring housing services. Does not include production inputs.",
    },
    ChartSpec {
        chart: Inputs,
        tab: "Inputs",
        label: "Goods used as inputs per day",
        unit: "ticks / day",
        menu: Menu::Market,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| r.change(|s| s.used[slot(good)])),
        description: "Goods used by production, maintenance and construction. Research consumption is tracked separately by the simulation.",
    },
    ChartSpec {
        chart: Inventories,
        tab: "Stocks",
        label: "Available stocks by good",
        unit: "ticks",
        menu: Menu::Market,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| r.inventories[slot(good)] as f64),
        description: "Economy-wide stocks held by households and firms; goods in transit are shown in Deliveries.",
    },
    ChartSpec {
        chart: Transit,
        tab: "Deliveries",
        label: "Goods in transit",
        unit: "ticks",
        menu: Menu::Market,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| r.transit[slot(good)] as f64),
        description: "Paid goods still traveling to their buyers. Compare with production and stocks to identify delivery bottlenecks.",
    },
    ChartSpec {
        chart: Shortages,
        tab: "Food shortage",
        label: "Unmet daily bread need",
        unit: "bread ticks / day",
        menu: Menu::Market,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[Line::new("Unmet bread", |r| r.shortages as f64)]),
        description: "Daily unmet household bread requirement, measured in goods ticks, not a count of households.",
    },
    ChartSpec {
        chart: Profits,
        tab: "Profits",
        label: "Business cash profit by industry",
        unit: "cash / day",
        menu: Menu::Industry,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| r.daily(r.economy.accounts[slot(good)].profit() as f64)),
        description: "Cash receipts minus cash outlays between planning and owner distributions. Includes inventory, rent, wages and construction spending; excludes loan funding, debt service and owner payouts. Not accrual profit or GDP.",
    },
    ChartSpec {
        chart: Accounts,
        tab: "Accounts",
        label: "Business receipts, outlays and profit",
        unit: "cash / day",
        menu: Menu::Industry,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Receipts", |r| r.daily(
                r.economy
                    .accounts
                    .iter()
                    .map(|account| account.revenue as f64)
                    .sum()
            )),
            Line::new("Cash outlays", |r| r.daily(
                r.economy
                    .accounts
                    .iter()
                    .map(|account| account.outlays() as f64)
                    .sum()
            )),
            Line::new("Cash profit", |r| r.daily(
                r.economy
                    .accounts
                    .iter()
                    .map(|account| account.profit() as f64)
                    .sum()
            ))
        ]),
        description: "Receipts use actual trading-day prices and collected rent. Outlays include wages, inputs and capital purchases. Profit can be negative; no depreciation or inventory revaluation is applied.",
    },
    ChartSpec {
        chart: BusinessTypes,
        tab: "Types",
        label: "Open businesses by type",
        unit: "business sites",
        menu: Menu::Industry,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Producers", |r| r.economy.business_types[0] as f64),
            Line::new("Distributors", |r| r.economy.business_types[1] as f64),
            Line::new("Stores", |r| r.economy.business_types[2] as f64),
            Line::new("Landlords", |r| r.economy.business_types[3] as f64)
        ]),
        description: "Mutually exclusive types of non-closed business sites. Producers make goods, distributors supply businesses, stores sell to households, and landlords supply housing.",
    },
    ChartSpec {
        chart: Industries,
        tab: "Industries",
        label: "Open business sites by industry",
        unit: "business sites",
        menu: Menu::Industry,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| r.economy.active_by_good[slot(good)] as f64),
        description: "Counts non-closed sites by the good they supply. Multi-site companies contribute one count per site.",
    },
    ChartSpec {
        chart: Businesses,
        tab: "Lifecycle",
        label: "Business lifecycle",
        unit: "business sites",
        menu: Menu::Industry,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Forming", |r| r.economy.business_states[0] as f64),
            Line::new("Operating", |r| r.economy.business_states[1] as f64),
            Line::new("Dormant", |r| r.economy.business_states[2] as f64),
            Line::new("Liquidating", |r| r.economy.business_states[3] as f64)
        ]),
        description: "Current business states; closed firms are excluded. Liquidating firms are winding down.",
    },
    ChartSpec {
        chart: BusinessChanges,
        tab: "Entry / exit",
        label: "Business entries and closures per day",
        unit: "sites / day",
        menu: Menu::Industry,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Entries", |r| r.change(|s| s.firm_entries)),
            Line::new("Closures", |r| r.change(|s| s.firm_closures))
        ]),
        description: "Daily changes in cumulative business entries and closures.",
    },
    ChartSpec {
        chart: Wages,
        tab: "Wages",
        label: "Mean offered wages",
        unit: "cash / minute",
        menu: Menu::Industry,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Goods(|r, good| quote_mean(r.markets[slot(good)].wages)),
        description: "Mean posted wage per working minute. Negotiated or realized worker pay can differ.",
    },
    ChartSpec {
        chart: Occupations,
        tab: "Occupations",
        label: "Population by occupation",
        unit: "%",
        menu: Menu::Population,
        format: ValueFormat::Quantity,
        scale: Scale::Percent,
        lines: Lines::Occupations(|r, occupation| match r.population.living {
            0 => f64::NAN,
            living => r.daily(
                100.0 * r.population.occupations[occupation as usize] as f64 / living as f64
            ),
        }),
        description: "Each living person counts once. Working-age managing owners include landlords. Subsistence farmers retain that occupation when they take paid shifts. Wage workers include commercial farm employees.",
    },
    ChartSpec {
        chart: Population,
        tab: "Population",
        label: "Living population",
        unit: "people",
        menu: Menu::Population,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Living", |r| r.population.living as f64),
            Line::new("Dependents", |r| r.population.dependents as f64),
            Line::new(
                "Working age",
                |r| r.population.living.saturating_sub(r.population.dependents) as f64
            )
        ]),
        description: "Living people and age-based dependents. Working age is living population minus dependents, not the number of employed people.",
    },
    ChartSpec {
        chart: Demography,
        tab: "Births / deaths",
        label: "Daily demographic change",
        unit: "people / day",
        menu: Menu::Population,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Births", |r| r.change(|s| s.population.births)),
            Line::new("Background deaths", |r| r
                .change(|s| s.population.deaths[0])),
            Line::new("Work deaths", |r| r.change(|s| s.population.deaths[1])),
            Line::new("Famine deaths", |r| r.change(|s| s.population.deaths[2])),
            Line::new("Cold deaths", |r| r.change(|s| s.population.deaths[3]))
        ]),
        description: "Daily changes in cumulative births and deaths, separated by cause.",
    },
    ChartSpec {
        chart: Deaths,
        tab: "Death causes",
        label: "Deaths by cause",
        unit: "people",
        menu: Menu::Population,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Background", |r| r.population.deaths[0] as f64),
            Line::new("Occupational", |r| r.population.deaths[1] as f64),
            Line::new("Starvation", |r| r.population.deaths[2] as f64),
            Line::new("Cold", |r| r.population.deaths[3] as f64)
        ]),
        description: "Cumulative deaths since the run began, separated into background mortality, occupational hazards, starvation, and cold exposure.",
    },
    ChartSpec {
        chart: Housing,
        tab: "Housing",
        label: "Accounts with insufficient housing",
        unit: "accounts",
        menu: Menu::Population,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(
            &[Line::new("Insufficient housing", |r| r.homeless_households as f64)]
        ),
        description: "Population accounts with fewer housing units than they need.",
    },
    ChartSpec {
        chart: Credit,
        tab: "Loans",
        label: "Active and overdue loans",
        unit: "loans",
        menu: Menu::Finance,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Active loans", |r| r.active_loans as f64),
            Line::new("Overdue loans", |r| r.overdue_loans as f64)
        ]),
        description: "Current loan counts; overdue loans are a subset of active loans.",
    },
    ChartSpec {
        chart: Debt,
        tab: "Debt",
        label: "Outstanding credit obligations",
        unit: "cash",
        menu: Menu::Finance,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Principal", |r| r.loan_principal as f64),
            Line::new("Interest due", |r| r.loan_interest as f64)
        ]),
        description: "Unpaid principal and currently due interest. These are balances, not daily lending flows.",
    },
    ChartSpec {
        chart: Rent,
        tab: "Rent",
        label: "Daily rent payments",
        unit: "cash / day",
        menu: Menu::Finance,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Listed(&[Line::new("Rent paid", |r| r.change(|s| s.rent_collected))]),
        description: "Change in cumulative rent actually collected. Arrears are tracked separately.",
    },
    ChartSpec {
        chart: Arrears,
        tab: "Arrears",
        label: "Unpaid rent and payroll reserves",
        unit: "cash",
        menu: Menu::Finance,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Rent arrears", |r| r.rent_arrears as f64),
            Line::new("Payroll reserves", |r| r.payroll_reserves as f64)
        ]),
        description: "Outstanding rent balances and cash reserved for payroll settlement.",
    },
    ChartSpec {
        chart: Taxes,
        tab: "Taxes",
        label: "Daily tax and employee charges",
        unit: "cash / day",
        menu: Menu::Finance,
        format: ValueFormat::Money,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Income tax", |r| r.change(|s| s.income_tax)),
            Line::new("Employee charges", |r| r.change(|s| s.employee_charges))
        ]),
        description: "Changes in cumulative tax and employee-charge treasuries.",
    },
    ChartSpec {
        chart: Research,
        tab: "Research",
        label: "Research and industrial action",
        unit: "count",
        menu: Menu::Industry,
        format: ValueFormat::Quantity,
        scale: Scale::Observed,
        lines: Lines::Listed(&[
            Line::new("Attempts", |r| r.research.attempts as f64),
            Line::new("Discoveries", |r| r.research.discoveries as f64),
            Line::new("Striking", |r| r.research.striking as f64)
        ]),
        description: "Research totals and current strike count as recorded by the simulation.",
    },
];

impl Chart {
    pub fn file_label(self) -> String {
        format!("{self:?}").to_lowercase()
    }
    pub fn next(self) -> Self {
        let index = Self::ALL
            .iter()
            .position(|&chart| chart == self)
            .unwrap_or(0);
        Self::ALL[(index + 1) % Self::ALL.len()]
    }
}

fn slot(good: Good) -> usize {
    good as usize - 1
}

fn quote_mean(quotes: QuoteDistribution) -> f64 {
    match quotes.count {
        0 => f64::NAN,
        _ => quotes.mean(),
    }
}

fn bracket<const FIRST: usize, const END: usize>(reading: Reading) -> f64 {
    reading
        .wealth_bins
        .iter()
        .skip(FIRST)
        .take(END - FIRST)
        .map(|&count| count as f64)
        .sum()
}

pub struct ChartRange {
    pub first_day: u64,
    pub last_day: u64,
    pub minimum: f64,
    pub maximum: f64,
}
impl ChartRange {
    pub fn new(
        chart: Chart,
        snapshot: &ObservationSnapshot,
        history: &VecDeque<ObservationSnapshot>,
        comparison: Option<&ComparisonRun>,
        period: Period,
        selection: SeriesSelection,
    ) -> Self {
        let days = period.days(snapshot.day, history);
        let selected = chart
            .spec()
            .series()
            .filter(move |series| selection.includes(series.index));
        let values = std::iter::once(history)
            .chain(comparison.map(|run| &run.history))
            .flat_map(|history| Reading::span(history, days.clone()))
            .flat_map(|reading| selected.clone().map(move |series| series.value(reading)));
        Self::from_values(chart, days.clone(), values)
    }

    pub fn from_values(
        chart: Chart,
        days: RangeInclusive<u64>,
        values: impl Iterator<Item = f64>,
    ) -> Self {
        let (minimum, maximum) = values
            .filter(|value| value.is_finite())
            .fold((0.0_f64, 1.0_f64), |(low, high), value| {
                (low.min(value), high.max(value))
            });
        Self {
            first_day: *days.start(),
            last_day: *days.end(),
            minimum,
            maximum: match chart.spec().scale {
                Scale::Percent => 100.0,
                Scale::Observed => maximum,
            },
        }
    }
    pub fn fraction(&self, value: f64) -> f64 {
        (value - self.minimum) / (self.maximum - self.minimum)
    }
    pub fn day_fraction(&self, day: u64) -> f32 {
        let span = self.last_day.saturating_sub(self.first_day);
        match span {
            0 => 1.0,
            _ => (day.saturating_sub(self.first_day) as f64 / span as f64) as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(
        chart: Chart,
        snapshot: &ObservationSnapshot,
        previous: Option<&ObservationSnapshot>,
    ) -> Vec<f64> {
        let reading = Reading { snapshot, previous };
        chart
            .spec()
            .series()
            .map(|series| series.value(reading))
            .collect()
    }

    #[test]
    fn chart_scales_use_matching_days_and_cash_bracket_history() {
        let history: VecDeque<ObservationSnapshot> = [
            ObservationSnapshot {
                day: 1,
                employed: 40,
                wealth_bins: vec![0, 100],
                ..Default::default()
            },
            ObservationSnapshot {
                day: 2,
                employed: 20,
                wealth_bins: vec![0, 50, 50],
                ..Default::default()
            },
        ]
        .into();
        let reference = ComparisonRun {
            seed: 4,
            horizon: 3,
            history: [
                ObservationSnapshot {
                    day: 1,
                    employed: 60,
                    wealth_bins: vec![0, 90],
                    ..Default::default()
                },
                ObservationSnapshot {
                    day: 2,
                    employed: 30,
                    wealth_bins: vec![0, 0, 80],
                    ..Default::default()
                },
                ObservationSnapshot {
                    day: 3,
                    employed: 1000,
                    wealth_bins: vec![1000],
                    ..Default::default()
                },
            ]
            .into(),
        };
        let snapshot = history.back().unwrap();
        let employment = ChartRange::new(
            Chart::Employment,
            snapshot,
            &history,
            Some(&reference),
            Period::All,
            SeriesSelection::All,
        );
        assert_eq!(employment.maximum, 60.0);
        assert_eq!(employment.first_day, 1);
        assert_eq!(employment.last_day, 2);
        let cash = ChartRange::new(
            Chart::Cash,
            snapshot,
            &history,
            Some(&reference),
            Period::All,
            SeriesSelection::All,
        );
        assert_eq!(cash.maximum, 100.0);
    }
    #[test]
    fn periods_clip_levels_but_keep_previous_day_for_daily_flows() {
        let history: VecDeque<_> = (0..=2000)
            .map(|day| {
                let mut point = ObservationSnapshot {
                    day,
                    ..Default::default()
                };
                point.produced[0] = day * 7;
                point.inventories[0] = match day {
                    0 => 1_000_000,
                    _ => 10,
                };
                point
            })
            .collect();
        let snapshot = history.back().unwrap();
        for (period, first) in [
            (Period::Month, 1971),
            (Period::Year, 1636),
            (Period::FiveYears, 176),
            (Period::All, 0),
        ] {
            let range = ChartRange::new(
                Chart::Inventories,
                snapshot,
                &history,
                None,
                period,
                SeriesSelection::All,
            );
            assert_eq!(range.first_day, first);
            assert_eq!(range.last_day, 2000);
            assert_eq!(range.maximum, if first == 0 { 1_000_000.0 } else { 10.0 });
        }
        let range = ChartRange::new(
            Chart::Production,
            snapshot,
            &history,
            None,
            Period::Month,
            SeriesSelection::All,
        );
        assert_eq!(range.maximum, 7.0);
        assert_eq!(
            values(Chart::Production, &history[1971], Some(&history[1970]))[0],
            7.0
        );
        assert!(values(Chart::Production, &history[0], None)[0].is_nan());
    }

    #[test]
    fn losses_and_focused_series_use_signed_ranges() {
        let mut snapshot = ObservationSnapshot {
            day: 1,
            ..Default::default()
        };
        snapshot.economy.accounts[0] = crate::domain::diagnostics::BusinessAccount {
            opening_cash: 300,
            closing_cash: 100,
            revenue: 50,
        };
        snapshot.economy.accounts[1] = crate::domain::diagnostics::BusinessAccount {
            opening_cash: 100,
            closing_cash: 1100,
            revenue: 1000,
        };
        let history = VecDeque::from([snapshot.clone()]);
        let range = ChartRange::new(
            Chart::Profits,
            &snapshot,
            &history,
            None,
            Period::All,
            SeriesSelection::All,
        );
        assert_eq!(range.minimum, -200.0);
        assert_eq!(range.maximum, 1000.0);
        assert_eq!(range.fraction(-200.0), 0.0);
        assert_eq!(range.fraction(1000.0), 1.0);
        let range = ChartRange::new(
            Chart::Profits,
            &snapshot,
            &history,
            None,
            Period::All,
            SeriesSelection::Only(0),
        );
        assert_eq!(range.minimum, -200.0);
        assert_eq!(range.maximum, 1.0);
    }

    #[test]
    fn population_shares_and_empty_workforce_have_explicit_meanings() {
        let mut snapshot = ObservationSnapshot {
            day: 1,
            ..Default::default()
        };
        snapshot.population.living = 20;
        snapshot.population.occupations = [4, 5, 2, 1, 6, 2];
        assert_eq!(
            values(Chart::Occupations, &snapshot, None),
            vec![20.0, 25.0, 10.0, 5.0, 30.0, 10.0]
        );
        assert!((values(Chart::Unemployment, &snapshot, None)[0] - 100.0 / 6.0).abs() < 0.000_001);
        snapshot.population.occupations = [0; 6];
        assert!(values(Chart::Unemployment, &snapshot, None)[0].is_nan());
        snapshot.economy.workforce = 10;
        snapshot.employed = 7;
        snapshot.economy.rural_employed = 3;
        snapshot.economy.subsistence = 8;
        snapshot.economy.inactive = 2;
        assert_eq!(
            values(Chart::Employment, &snapshot, None),
            vec![4.0, 6.0, 3.0, 5.0, 2.0]
        );
        for chart in Chart::ALL {
            assert!(chart.spec().menu.charts().contains(&chart));
        }
    }
}
