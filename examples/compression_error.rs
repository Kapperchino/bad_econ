use anyhow::{Context, Result, anyhow};
use bad_econ::parity::distributions::{Production, cdf_gap};
use bad_econ_domain::{
    Good,
    demography::{DeathCause, Occupation},
};
use clap::{Parser, ValueEnum};
use serde::Deserialize;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

#[derive(ValueEnum, Clone, Copy, Debug)]
enum Metric {
    Decisions,
    Windows,
    Components,
    All,
    AllWindows,
    Worst,
    Distributions,
    DistributionWindows,
    Legacy,
    Both,
}

impl Metric {
    fn measures(self, score: &Score) -> impl Iterator<Item = Component> {
        let extra = matches!(self, Self::All | Self::AllWindows);
        score
            .measures()
            .chain(score.supplementary().filter(move |_| extra))
    }

    fn largest(self, score: &Score) -> Component {
        self.measures(score)
            .max_by(|a, b| a.gap.total_cmp(&b.gap))
            .expect("at least one component")
    }

    fn maximum(self, score: &Score) -> f64 {
        100.0 * self.largest(score).gap
    }

    fn percent(self, score: &Score, windows: &[Score], runs: &[Run]) -> Result<f64> {
        let legacy = 100.0 * score.legacy;
        let observed = runs.iter().flat_map(|run| &run.scores);
        if matches!(self, Self::All | Self::AllWindows) {
            score.extra.context(
                "all measures require complete income, bread, migration and firm observations",
            )?;
        }
        Ok(match self {
            Self::Decisions => score.percent(),
            Self::Windows => windows.iter().map(Score::percent).fold(0.0, f64::max),
            Self::Components | Self::All => self.maximum(score),
            Self::Worst | Self::AllWindows => observed
                .map(|window| self.maximum(window))
                .fold(0.0, f64::max),
            Self::Distributions => score.distributions(),
            Self::DistributionWindows => observed.map(Score::distributions).fold(0.0, f64::max),
            Self::Legacy => legacy,
            Self::Both => legacy.max(score.percent()),
        })
    }
}

#[derive(ValueEnum, Clone, Copy)]
enum Comparison {
    Pooled,
    Paired,
}

impl Comparison {
    fn references(self, windows: &[Window], run: usize) -> Result<&[Window]> {
        match self {
            Self::Pooled => Ok(windows),
            Self::Paired => windows.get(run..=run).context("missing paired reference"),
        }
    }
}

#[derive(Parser)]
#[command(about = "Compare per-person outcomes in GPU trajectories")]
struct Study {
    #[arg(long, num_args = 1.., required = true)]
    reference: Vec<PathBuf>,
    #[arg(long, num_args = 1.., required = true)]
    grouped: Vec<PathBuf>,
    #[arg(long, default_value = "400")]
    days: NonZeroUsize,
    #[arg(long, default_value = "100")]
    window: NonZeroUsize,
    #[arg(
        long,
        value_enum,
        default_value = "paired",
        help = "Compare with the mean reference or match files by argument order"
    )]
    comparison: Comparison,
    #[arg(
        long,
        value_enum,
        default_value = "worst",
        help = "Worst checks all primary measures per seed and window. All-windows includes supplementary measures. Components and all check their respective means"
    )]
    metric: Metric,
    #[arg(long, default_value_t = 10.0)]
    limit: f64,
}

#[derive(Deserialize, Default)]
struct Day {
    day: usize,
    households: u64,
    population: Population,
    economy: Economy,
    homeless: u64,
    employed: u64,
    shortages: u64,
    public_benefits: u64,
    consumed: u64,
    wealth_bins: Vec<u64>,
    #[serde(flatten)]
    details: Details,
    markets: [Market; Good::COUNT],
    used: [u64; Good::COUNT],
    produced: [u64; Good::COUNT],
    consumption: [u64; Good::COUNT],
    inventories: [u64; Good::COUNT],
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Details {
    income_bins: Vec<u64>,
    food_by_savings: Vec<u64>,
    firms_by_revenue: Vec<u64>,
    revenue_by_size: Vec<u64>,
    arrivals_due: Option<u64>,
}

impl Details {
    fn consistent(&self, living: u64) -> bool {
        let tables = [
            &self.income_bins,
            &self.food_by_savings,
            &self.firms_by_revenue,
            &self.revenue_by_size,
        ];
        match self.arrivals_due {
            None => tables.iter().all(|table| table.is_empty()),
            Some(arrivals) => {
                arrivals <= living
                    && tables.iter().all(|table| table.len() == 64)
                    && self
                        .income_bins
                        .iter()
                        .try_fold(0u64, |sum, &n| sum.checked_add(n))
                        == Some(living)
            }
        }
    }
}

struct Distribution {
    income: [f64; 64],
    bread: [f64; 5],
    arrivals: f64,
    concentration: f64,
}

fn share_between(counts: &[u64], amounts: &[u64], start: f64, end: f64) -> f64 {
    let total = counts.iter().map(|&n| n as f64).sum::<f64>();
    let mut position = 0.0;
    counts
        .iter()
        .zip(amounts)
        .map(|(&n, &amount)| {
            let first = position;
            position += n as f64;
            let overlap = position.min(total * end) - first.max(total * start);
            overlap.max(0.0) * amount as f64 / n.max(1) as f64
        })
        .sum()
}

impl Distribution {
    fn window(days: &[Day], population: f64) -> Option<Self> {
        let arrivals = days
            .iter()
            .map(|day| day.details.arrivals_due.map(|n| n as f64))
            .sum::<Option<f64>>()?;
        let people = days
            .iter()
            .map(|day| day.population.living as f64)
            .sum::<f64>()
            .max(1.0);
        let mut cumulative = 0.0;
        let income = std::array::from_fn(|index| {
            cumulative += days
                .iter()
                .map(|day| day.details.income_bins[index] as f64)
                .sum::<f64>();
            cumulative / people
        });
        let bread = std::array::from_fn(|quintile| {
            days.iter()
                .map(|day| {
                    let data = &day.details;
                    share_between(
                        &day.wealth_bins,
                        &data.food_by_savings,
                        quintile as f64 / 5.0,
                        (quintile + 1) as f64 / 5.0,
                    )
                })
                .sum::<f64>()
                * 5.0
                / people
        });
        let concentration = mean(days.iter().map(|day| {
            let data = &day.details;
            let sales = data.revenue_by_size.iter().map(|&n| n as f64).sum::<f64>();
            share_between(&data.firms_by_revenue, &data.revenue_by_size, 0.9, 1.0) / sales.max(1.0)
        }));
        Some(Self {
            income,
            bread,
            concentration,
            arrivals: arrivals / population,
        })
    }

    fn gaps(&self, references: &[Window]) -> Option<[f64; EXTRA.len()]> {
        let expected = references
            .iter()
            .map(|r| r.distribution.as_ref())
            .collect::<Option<Vec<_>>>()?;
        let target = |read: &dyn Fn(&Self) -> f64| mean(expected.iter().map(|w| read(w)));
        let gap = |read: &dyn Fn(&Self) -> f64| (read(self) - target(read)).abs();
        let income = (0..64).map(|i| gap(&|w| w.income[i])).fold(0.0, f64::max);
        let bread = |i| relative(gap(&|w| w.bread[i]), target(&|w| w.bread[i]));
        Some([
            income,
            gap(&|w| w.arrivals),
            gap(&|w| w.concentration),
            bread(0),
            bread(1),
            bread(2),
            bread(3),
            bread(4),
        ])
    }
}

const EXTRA: [&str; 8] = [
    "expected income CDF (pp)",
    "arrivals due per 100",
    "top decile revenue (pp)",
    "bread poorest fifth (%)",
    "bread second fifth (%)",
    "bread middle fifth (%)",
    "bread fourth fifth (%)",
    "bread richest fifth (%)",
];

#[derive(Deserialize, Default)]
struct Quote {
    count: u64,
    total: u64,
}

impl Quote {
    fn mean(&self) -> f64 {
        self.total as f64 / self.count.max(1) as f64
    }
}

#[derive(Deserialize, Default)]
struct Market {
    wages: Quote,
    prices: Quote,
}

#[derive(Deserialize, Default)]
struct Population {
    occupations: [u64; Occupation::ALL.len()],
    living: u64,
    births: u64,
    deaths: [u64; 5],
}

impl Population {
    fn starting_size(&self) -> Option<u64> {
        self.deaths
            .iter()
            .try_fold(self.living, |people, &deaths| people.checked_add(deaths))?
            .checked_sub(self.births)
    }
}

#[derive(Deserialize, Default)]
struct Economy {
    household_cash: u64,
    transport_workers: u64,
    labor: Labor,
}

#[derive(Deserialize, Default)]
struct Labor {
    union_members: u64,
}

struct Trajectory {
    days: Vec<Day>,
    population: f64,
}

impl Trajectory {
    fn read(path: &Path, length: usize) -> Result<Self> {
        let days = BufReader::new(File::open(path)?)
            .lines()
            .take(length)
            .enumerate()
            .map(|(index, line)| {
                let day: Day = serde_json::from_str(&line?)?;
                let people = day
                    .wealth_bins
                    .iter()
                    .try_fold(0u64, |sum, &n| sum.checked_add(n));
                (day.day == index + 1
                    && day.wealth_bins.len() == 64
                    && day.details.consistent(day.population.living)
                    && people == Some(day.population.living))
                .then_some(day)
                .with_context(|| format!("invalid observation on day {}", index + 1))
            })
            .collect::<Result<Vec<_>>>()?;
        let first = days.first().context("empty trajectory")?;
        let population = first
            .population
            .starting_size()
            .context("invalid starting population")?;
        let consistent = days
            .iter()
            .all(|day| day.population.starting_size() == Some(population))
            && days.windows(2).all(|pair| {
                pair[0].used.iter().zip(pair[1].used).all(|(&a, b)| a <= b)
                    && pair[0]
                        .produced
                        .iter()
                        .zip(pair[1].produced)
                        .all(|(&a, b)| a <= b)
                    && pair[0]
                        .consumption
                        .iter()
                        .zip(pair[1].consumption)
                        .all(|(&a, b)| a <= b)
            });
        (days.len() == length && population > 0 && consistent)
            .then_some(Self {
                days,
                population: population as f64,
            })
            .context("incomplete trajectory or inconsistent population")
    }

    fn window(&self, start: usize, length: usize) -> Window {
        let days = &self.days[start..start + length];
        let opening = Day::default();
        let before = start
            .checked_sub(1)
            .map_or(&opening, |index| &self.days[index]);
        let after = &days[length - 1];
        let flow = |read: &dyn Fn(&Day) -> u64| {
            (read(after) as f64 - read(before) as f64) / self.population
        };
        let level = |read: &dyn Fn(&Day) -> u64| {
            days.iter().map(|day| read(day) as f64).sum::<f64>() / length as f64 / self.population
        };
        let living = level(&|d| d.population.living);
        let mut cumulative = 0.0;
        Window {
            distribution: Distribution::window(days, self.population),
            closing: after.population.living as f64 / self.population,
            living,
            births: flow(&|d| d.population.births),
            unemployment: {
                let workers =
                    |job: Occupation| level(&|day| day.population.occupations[job as usize]);
                let idle = workers(Occupation::Unemployed);
                let force =
                    idle + workers(Occupation::WageWorker) + workers(Occupation::MedicalOfficer);
                idle / force.max(f64::EPSILON)
            },
            real_offer: {
                let wages = days
                    .iter()
                    .flat_map(|day| &day.markets)
                    .map(|market| &market.wages);
                let wage = wages.clone().map(|w| w.total as f64).sum::<f64>()
                    / wages.map(|w| w.count as f64).sum::<f64>().max(1.0);
                let bread = days.iter().map(|d| &d.markets[Good::Bread.index()].prices);
                let loaves = bread.clone().map(|p| p.count as f64).sum::<f64>();
                let cost = bread.map(|p| p.total as f64).sum::<f64>();
                wage * loaves / cost.max(1.0)
            },
            opening_prices: std::array::from_fn(|i| self.days[0].markets[i].prices.mean()),
            inputs: std::array::from_fn(|i| flow(&|d| d.used[i])),
            deaths: std::array::from_fn(|i| flow(&|d| d.population.deaths[i])),
            relief: flow(&|d| d.public_benefits),
            eaten: flow(&|d| d.consumed),
            employed: level(&|d| d.employed),
            homeless: level(&|d| d.homeless),
            shortages: level(&|d| d.shortages),
            cash: level(&|d| d.economy.household_cash),
            union: level(&|d| d.economy.labor.union_members),
            transport: level(&|d| d.economy.transport_workers),
            wealth: std::array::from_fn(|i| {
                cumulative += level(&|d| d.wealth_bins[i]);
                cumulative / living.max(f64::EPSILON)
            }),
            produced: std::array::from_fn(|i| flow(&|d| d.produced[i])),
            used: std::array::from_fn(|i| flow(&|d| d.consumption[i])),
            stocks: std::array::from_fn(|i| level(&|d| d.inventories[i])),
        }
    }

    fn closing_share(&self) -> f64 {
        self.days[self.days.len() - 1].population.living as f64 / self.population
    }
}

struct Window {
    distribution: Option<Distribution>,
    closing: f64,
    opening_prices: [f64; Good::COUNT],
    inputs: [f64; Good::COUNT],
    real_offer: f64,
    unemployment: f64,
    living: f64,
    births: f64,
    deaths: [f64; 5],
    relief: f64,
    eaten: f64,
    employed: f64,
    homeless: f64,
    shortages: f64,
    cash: f64,
    union: f64,
    transport: f64,
    wealth: [f64; 64],
    produced: [f64; Good::COUNT],
    used: [f64; Good::COUNT],
    stocks: [f64; Good::COUNT],
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let n = values.len();
    values.sum::<f64>() / n as f64
}

impl Window {
    fn net_output(&self, prices: &[f64; Good::COUNT]) -> f64 {
        prices
            .iter()
            .enumerate()
            .map(|(i, price)| price * (self.produced[i] - self.inputs[i]))
            .sum()
    }

    fn benchmark(&self) -> Vec<f64> {
        use Good::*;
        let select = |goods: &[Good], amounts: &[f64]| {
            goods
                .iter()
                .map(|good| amounts[good.index()])
                .collect::<Vec<_>>()
        };
        let mut values = vec![
            self.births,
            self.deaths[0],
            self.deaths[4],
            self.relief,
            self.eaten,
            self.living,
            self.employed,
            self.homeless,
            self.shortages,
            self.cash,
            self.union,
            self.transport,
        ];
        values.extend(select(
            &[
                Flour,
                Bread,
                Linen,
                Cloth,
                Clothes,
                Wood,
                Furniture,
                Glass,
                LuxuryClothes,
                LuxuryFurniture,
                Coal,
            ],
            &self.produced,
        ));
        values.extend(select(
            &[Clothes, LuxuryClothes, Furniture, Cloth],
            &self.used,
        ));
        values.extend(select(
            &[Grain, Flour, Bread, Linen, Clothes, Coal],
            &self.stocks,
        ));
        values
    }

    fn explain(&self, references: &[Window], score: &Score) {
        let largest = |gaps: &[f64]| {
            gaps.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .map(|(i, _)| i)
                .unwrap_or_default()
        };
        let savings: [f64; 64] =
            std::array::from_fn(|i| self.wealth[i] - mean(references.iter().map(|w| w.wealth[i])));
        let bin = largest(&savings);
        let threshold = match bin {
            63 => u64::MAX,
            _ => (1u64 << bin) - 1,
        };
        let index = largest(&score.contributions);
        let reference = mean(references.iter().map(|w| w.produced[index]));
        println!(
            "  Savings through {threshold} ticks {:+.2} pp, {:?} output {:.4} vs {:.4} per initial person ({:.2} pp of volume error)",
            100.0 * savings[bin],
            Good::ALL[index],
            self.produced[index],
            reference,
            100.0 * score.contributions[index]
        );
    }

    fn compare(&self, references: &[Window]) -> Score {
        let average = |read: &dyn Fn(&Window) -> f64| mean(references.iter().map(read));
        let gap = |read: &dyn Fn(&Window) -> f64| (read(self) - average(read)).abs();
        let volume = |read: &dyn Fn(&Window) -> [f64; Good::COUNT]| {
            let measure = |index| average(&|window| read(window)[index]);
            let total = (0..Good::COUNT).map(measure).sum::<f64>();
            let difference = read(self)
                .into_iter()
                .enumerate()
                .map(|(i, actual)| (actual - measure(i)).abs())
                .sum::<f64>();
            match total {
                0.0 => f64::from(difference > 0.0),
                _ => difference / total,
            }
        };
        let events = gap(&|w| w.births)
            + (0..self.deaths.len())
                .map(|i| gap(&|w| w.deaths[i]))
                .sum::<f64>();
        let savings = cdf_gap(
            &self.wealth,
            &std::array::from_fn(|i| average(&|w| w.wealth[i])),
        );
        let output = std::array::from_fn(|i| average(&|w| w.produced[i]));
        let production = Production::compare(&self.produced, &output);
        let benchmark = self.benchmark();
        let expected = references.iter().map(Window::benchmark).collect::<Vec<_>>();
        let legacy = mean(benchmark.iter().enumerate().map(|(i, actual)| {
            let target = mean(expected.iter().map(|row| row[i]));
            match target {
                0.0 => 0.0,
                _ => (actual / target).max(0.135).ln().abs().min(2.0),
            }
        }));
        Score {
            components: [
                gap(&|w| w.employed),
                gap(&|w| w.homeless),
                gap(&|w| w.shortages),
                gap(&|w| w.union),
                events,
                savings,
                volume(&|w| w.used),
                production.volume,
                volume(&|w| w.stocks),
            ],
            diagnostics: {
                let prices = std::array::from_fn(|i| average(&|w| w.opening_prices[i]));
                let value = |w: &Window| w.net_output(&prices);
                let wage = |w: &Window| w.real_offer;
                [
                    gap(&|w| w.unemployment),
                    gap(&|w| w.deaths[DeathCause::Famine as usize - 1]),
                    relative(gap(&wage), average(&wage)),
                    relative(gap(&value), average(&value)),
                    relative(gap(&|w| w.closing), average(&|w| w.closing)),
                ]
            },
            extra: self
                .distribution
                .as_ref()
                .and_then(|data| data.gaps(references)),
            production_mix: production.mix,
            contributions: production.by_good,
            legacy,
        }
    }
}

fn relative(gap: f64, reference: f64) -> f64 {
    match reference {
        0.0 => f64::from(gap > 0.0),
        _ => gap / reference.abs(),
    }
}

const DIAGNOSTICS: [&str; 5] = [
    "unemployment rate (pp)",
    "famine deaths per 100",
    "posted wage in bread (%)",
    "priced net output (%)",
    "closing population (%)",
];
const SAVINGS: usize = 5;
const COMPONENTS: [&str; 9] = [
    "employment",
    "homelessness",
    "food shortfall",
    "union membership",
    "births and deaths",
    "savings CDF",
    "consumption",
    "production volume",
    "inventories",
];

#[derive(Clone, Copy)]
struct Score {
    extra: Option<[f64; EXTRA.len()]>,
    diagnostics: [f64; DIAGNOSTICS.len()],
    components: [f64; COMPONENTS.len()],
    production_mix: f64,
    contributions: [f64; Good::COUNT],
    legacy: f64,
}

impl Score {
    fn average(scores: &[Self]) -> Self {
        let details = scores.iter().map(|s| s.extra).collect::<Option<Vec<_>>>();
        Self {
            extra: details.map(|rows| std::array::from_fn(|i| mean(rows.iter().map(|row| row[i])))),
            diagnostics: std::array::from_fn(|i| mean(scores.iter().map(|s| s.diagnostics[i]))),
            components: std::array::from_fn(|i| mean(scores.iter().map(|s| s.components[i]))),
            production_mix: mean(scores.iter().map(|s| s.production_mix)),
            contributions: std::array::from_fn(|i| mean(scores.iter().map(|s| s.contributions[i]))),
            legacy: mean(scores.iter().map(|s| s.legacy)),
        }
    }

    fn supplementary(&self) -> impl Iterator<Item = Component> + use<> {
        DIAGNOSTICS
            .into_iter()
            .zip(self.diagnostics)
            .chain(EXTRA.into_iter().zip(self.extra.into_iter().flatten()))
            .map(|(name, gap)| Component {
                name,
                gap,
                suffix: "",
            })
    }

    fn distributions(&self) -> f64 {
        100.0 * self.components[SAVINGS].max(self.production_mix)
    }

    fn measures(&self) -> impl Iterator<Item = Component> + use<> {
        COMPONENTS
            .iter()
            .zip(self.components)
            .map(|(&name, gap)| Component {
                name,
                gap,
                suffix: "%",
            })
            .chain([Component {
                name: "production mix",
                gap: self.production_mix,
                suffix: "%",
            }])
    }

    fn percent(&self) -> f64 {
        100.0 * mean(self.components.into_iter())
    }

    fn report(&self, label: &str) {
        println!(
            "{label:<28} savings {:6.2}%    production mix {:6.2}%    volume {:6.2}%    decisions {:6.2}%    33 measures {:6.2}%",
            100.0 * self.components[SAVINGS],
            100.0 * self.production_mix,
            100.0 * self.contributions.iter().sum::<f64>(),
            self.percent(),
            100.0 * self.legacy
        );
    }
}

struct Component {
    name: &'static str,
    gap: f64,
    suffix: &'static str,
}

struct Peak<'a> {
    trajectory: &'a Path,
    start: usize,
    component: Component,
}

struct Run {
    scores: Vec<Score>,
    opening_rows: u64,
    closing_rows: u64,
    living: f64,
}

impl Run {
    fn table<I: Iterator<Item = Component>>(
        runs: &[Self],
        total: &Score,
        limit: f64,
        title: &str,
        read: fn(&Score) -> I,
    ) {
        println!("{title:<28} {:>8} {:>9} {:>11}", "Mean", "Peak", "Failures");
        for (index, component) in read(total).enumerate() {
            let gaps = runs
                .iter()
                .flat_map(|run| &run.scores)
                .filter_map(|score| read(score).nth(index))
                .map(|value| 100.0 * value.gap);
            let peak = gaps.clone().fold(0.0, f64::max);
            let failures = gaps.filter(|&gap| gap >= limit).count();
            let unit = component.suffix;
            println!(
                "{:<28} {:7.2}{unit} {peak:8.2}{unit} {failures:11}",
                component.name,
                100.0 * component.gap
            );
        }
    }

    fn report(runs: &[Self], references: &[Trajectory]) {
        let opening = mean(runs.iter().map(|run| run.opening_rows as f64));
        let closing = mean(runs.iter().map(|run| run.closing_rows as f64));
        let reference = 100.0 * mean(references.iter().map(Trajectory::closing_share));
        let living = 100.0 * mean(runs.iter().map(|run| run.living));
        println!("Mean household rows          day 1 {opening:.1}    final {closing:.1}");
        println!(
            "Final living / initial       reference {reference:.2}%    grouped {living:.2}%    gap {:+.2} pp",
            living - reference
        );
    }
}

fn main() -> Result<()> {
    let study = Study::parse();
    let days = study.days.get();
    let length = study.window.get();
    (days.is_multiple_of(length) && study.limit.is_finite() && study.limit > 0.0)
        .then_some(())
        .context("use whole windows and a positive error limit")?;
    if matches!(study.comparison, Comparison::Paired) {
        (study.grouped.len() == study.reference.len())
            .then_some(())
            .context("paired comparisons need the same number of files")?;
    }
    let load =
        |path: &PathBuf| Trajectory::read(path, days).with_context(|| path.display().to_string());
    let references = study
        .reference
        .iter()
        .map(load)
        .collect::<Result<Vec<_>>>()?;
    let starts = || (0..days).step_by(length);
    let windows = starts()
        .map(|start| {
            references
                .iter()
                .map(|r| r.window(start, length))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let runs = study
        .grouped
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let run = load(path)?;
            if matches!(study.comparison, Comparison::Paired) {
                (run.population == references[index].population)
                    .then_some(())
                    .context("paired trajectories need the same starting population")?;
            }
            let scores = starts()
                .zip(&windows)
                .map(|(start, reference)| {
                    let expected = study.comparison.references(reference, index)?;
                    let observed = run.window(start, length);
                    let score = observed.compare(expected);
                    if study.metric.maximum(&score) >= study.limit {
                        let failures = study
                            .metric
                            .measures(&score)
                            .filter(|component| 100.0 * component.gap >= study.limit)
                            .map(|component| {
                                format!(
                                    "{} {:.3}{}",
                                    component.name,
                                    100.0 * component.gap,
                                    component.suffix
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        println!(
                            "{} days {} to {} exceeded or met the limit in {failures}",
                            path.display(),
                            start + 1,
                            start + length
                        );
                        observed.explain(expected, &score);
                    }
                    Ok(score)
                })
                .collect::<Result<Vec<_>>>()?;
            Score::average(&scores).report(&path.display().to_string());
            Ok(Run {
                scores,
                opening_rows: run.days[0].households,
                closing_rows: run.days[days - 1].households,
                living: run.closing_share(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Run::report(&runs, &references);
    let averages = starts()
        .enumerate()
        .map(|(i, start)| {
            let window = runs.iter().map(|run| run.scores[i]).collect::<Vec<_>>();
            let score = Score::average(&window);
            score.report(&format!("Days {} to {}", start + 1, start + length));
            score
        })
        .collect::<Vec<_>>();
    let total = Score::average(&averages);
    Run::table(&runs, &total, study.limit, "Component", Score::measures);
    let mut goods = Good::ALL;
    let contribution = |good: Good| total.contributions[good.index()];
    goods.sort_by(|&a, &b| contribution(b).total_cmp(&contribution(a)));
    for good in goods.into_iter().take(3).filter(|&g| contribution(g) > 0.0) {
        println!(
            "  {good:?} contributes {:.2} pp to the production volume gap",
            100.0 * contribution(good)
        );
    }
    Run::table(
        &runs,
        &total,
        study.limit,
        "Supplementary gaps",
        Score::supplementary,
    );
    let misses = runs
        .iter()
        .flat_map(|run| &run.scores)
        .filter(|score| study.metric.maximum(score) >= study.limit)
        .count();
    let comparisons = runs.len() * averages.len();
    println!(
        "{misses} of {comparisons} seed windows have a component at or above {:.2}%",
        study.limit
    );
    let peak = runs
        .iter()
        .zip(&study.grouped)
        .flat_map(|(run, path)| {
            run.scores
                .iter()
                .enumerate()
                .map(move |(index, score)| Peak {
                    trajectory: path,
                    start: index * length,
                    component: study.metric.largest(score),
                })
        })
        .max_by(|a, b| a.component.gap.total_cmp(&b.component.gap))
        .context("no comparison windows")?;
    let worst = 100.0 * peak.component.gap;
    println!(
        "Largest single seed-window gap {worst:.2}{} in {} for {} on days {} to {}",
        peak.component.suffix,
        peak.component.name,
        peak.trajectory.display(),
        peak.start + 1,
        peak.start + length
    );
    total.report("Overall");
    let measured = study.metric.percent(&total, &averages, &runs)?;
    (measured < study.limit).then_some(()).ok_or_else(|| {
        anyhow!(
            "{:?} error is {measured:.3}% and must be below {}%",
            study.metric,
            study.limit
        )
    })
}
