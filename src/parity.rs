pub mod distributions;
use anyhow::{Result, anyhow};
use bad_econ_compute::Device;
use bad_econ_domain::{Detail, Economy, Experiment, Field, Good, GroupTarget, Scenario};
use bad_econ_simulation::{
    Simulation,
    reporting::steps::{Step, StepTotal},
};
use distributions::{Differences, Distribution};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Display, Formatter},
};

const MATERIAL: f64 = 0.05;
const BEYOND_CHANCE: f64 = 4.0;
const MANIFOLD: f64 = 10.0;
const WORST_STEPS: usize = 3;

const HEADLINES: [&str; 14] = [
    "population.living",
    "population.births",
    "employed",
    "homeless",
    "shortages",
    "consumed",
    "economy.household_cash",
    "public_benefits",
    "rent_collected",
    "economy.labor.union_members",
    "markets.Bread.prices.mean",
    "inventories.Bread",
    "produced.Bread",
    "produced.Cloth",
];

const INCOMPARABLE: [&str; 11] = [
    "day",
    "firm_groups",
    "households",
    "regions",
    "wealth_bins",
    "income_bins",
    "food_by_savings",
    "firms_by_revenue",
    "revenue_by_size",
    "weather",
    "cash",
];

const REPEATED: [&str; 8] = [
    ".opening_cash",
    ".closing_cash",
    ".minimum",
    ".maximum",
    ".squares",
    ".total",
    "_wage",
    "_price",
];

const TOTALS: [Field; 44] = [
    Field::Cash,
    Field::Bread,
    Field::Coal,
    Field::Wood,
    Field::Linen,
    Field::Cloth,
    Field::Clothes,
    Field::Furniture,
    Field::Glass,
    Field::LuxuryClothes,
    Field::LuxuryFurniture,
    Field::Fodder,
    Field::GrainReserve,
    Field::LivingMembers,
    Field::EligibleWorkers,
    Field::Employed,
    Field::Time,
    Field::Hours,
    Field::HomeMinutes,
    Field::CartageMinutes,
    Field::MedicalMinutes,
    Field::ResearchMinutes,
    Field::CropWork,
    Field::LandPlots,
    Field::GrossIncome,
    Field::IncomeForecast,
    Field::CartageIncome,
    Field::PoorRelief,
    Field::PublicClaims,
    Field::FoodNeed,
    Field::NutritionNeed,
    Field::Consumed,
    Field::Shortage,
    Field::HeatingNeed,
    Field::HeatingServed,
    Field::HousingAvailable,
    Field::RentPending,
    Field::RentArrears,
    Field::UnionMembers,
    Field::StrikeFund,
    Field::CohortBirths,
    Field::BackgroundDeaths,
    Field::FamineDeaths,
    Field::ColdDeaths,
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    pub people: u32,
    pub groups: Vec<GroupTarget>,
    #[serde(default)]
    pub order_groups: Option<GroupTarget>,
    pub seeds: Vec<u64>,
    pub days: u32,
    pub averaged: u32,
    pub traced: u32,
    pub settled: u32,
    pub economy: Economy,
    pub experiment: Experiment,
}

struct Life {
    averages: BTreeMap<String, f64>,
    distribution: Distribution,
    contrasts: Vec<Contrast>,
}

struct Movement(BTreeMap<Field, BTreeMap<Step, f64>>);

struct Contrast {
    alone: Movement,
    grouped: Vec<Movement>,
}

struct Estimate {
    mean: f64,
    error: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Gap {
    alone: f64,
    grouped: f64,
    error: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Alike,
    Unsure,
    Apart,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trend {
    Steady,
    Closer,
    Further,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StepDrift {
    step: Step,
    gaps: Vec<Gap>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Drift {
    field: Field,
    day: Vec<Gap>,
    steps: Vec<StepDrift>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    plan: Plan,
    #[serde(default)]
    distributions: Vec<Differences>,
    measures: BTreeMap<String, Vec<Gap>>,
    drifts: Vec<Drift>,
}

pub struct Progress {
    changes: Vec<Change>,
}

struct Change {
    measure: String,
    groups: GroupTarget,
    before: Gap,
    after: Gap,
    trend: Trend,
}

impl From<Vec<StepTotal>> for Movement {
    fn from(totals: Vec<StepTotal>) -> Self {
        let (moved, _) = totals.into_iter().fold(
            (BTreeMap::<_, BTreeMap<_, _>>::new(), BTreeMap::new()),
            |(mut moved, mut last), StepTotal { step, field, total }| {
                let total = total as f64;
                let before = last.insert(field, total).unwrap_or(0.0);
                let steps = moved.entry(field).or_default();
                *steps.entry(step).or_insert(0.0) += total - before;
                (moved, last)
            },
        );
        Self(moved)
    }
}

impl Movement {
    fn steps(&self, field: Field) -> impl Iterator<Item = (&Step, f64)> {
        let steps = self.0.get(&field).into_iter().flatten();
        steps.map(|(step, moved)| (step, *moved))
    }

    fn by(&self, field: Field, step: &Step) -> f64 {
        self.0
            .get(&field)
            .and_then(|steps| steps.get(step))
            .copied()
            .unwrap_or(0.0)
    }

    fn whole(&self, field: Field) -> f64 {
        self.steps(field).map(|(_, moved)| moved).sum()
    }

    fn turnover(&self, field: Field) -> f64 {
        self.steps(field)
            .filter(|(step, _)| **step != Step::Start)
            .map(|(_, moved)| moved.abs())
            .sum()
    }
}

impl Contrast {
    fn grouped(simulation: &mut Simulation, plan: &Plan) -> Result<Vec<Movement>> {
        plan.groups
            .iter()
            .map(|&groups| {
                let mut world = match groups {
                    GroupTarget::EACH => {
                        let device = simulation.device().clone();
                        Simulation::from_checkpoint(simulation.checkpoint()?, device)
                    }
                    groups => simulation.compressed_with_orders(groups, plan.orders(groups)),
                }?;
                (0..plan.settled).try_for_each(|_| world.advance())?;
                world.follow(&TOTALS).map(Movement::from)
            })
            .collect()
    }
}

impl Life {
    fn of(plan: &Plan, groups: GroupTarget, seed: u64, traces: &Traces) -> Result<Self> {
        let scenario = Scenario::for_people(
            plan.people,
            Detail {
                firms: GroupTarget::EACH,
                people: groups,
                orders: plan.orders(groups),
            },
            plan.economy,
            seed,
            plan.experiment,
        )?;
        let mut simulation = Simulation::new(scenario, traces.device.clone())?;
        let mut contrasts = Vec::new();
        let mut awaiting = BTreeMap::new();
        let mut distribution = Distribution::new();
        let before = plan.days.saturating_sub(plan.averaged.max(1));
        let seen = (1..=plan.days)
            .map(|day| {
                if traces.days.contains(&day) {
                    let grouped = Contrast::grouped(&mut simulation, plan)?;
                    awaiting.insert(day + plan.settled, grouped);
                }
                match awaiting.remove(&day) {
                    Some(grouped) => contrasts.push(Contrast {
                        alone: simulation.follow(&TOTALS)?.into(),
                        grouped,
                    }),
                    None => simulation.advance()?,
                }
                distribution.observe(&simulation.snapshot, day, before);
                measures(&simulation)
            })
            .collect::<Result<Vec<_>>>()?;
        let averaged = seen.len().min(plan.averaged.max(1) as usize);
        let averages = seen.iter().skip(seen.len() - averaged).flatten().fold(
            BTreeMap::new(),
            |mut averages, (name, value)| {
                *averages.entry(name.clone()).or_insert(0.0) += value / averaged as f64;
                averages
            },
        );
        Ok(Self {
            averages,
            distribution,
            contrasts,
        })
    }
}

struct Traces<'a> {
    device: &'a Device,
    days: BTreeSet<u32>,
}

fn measures(simulation: &Simulation) -> Result<BTreeMap<String, f64>> {
    let snapshot = &simulation.snapshot;
    let prices = Good::ALL.into_iter().map(|good| {
        (
            format!("markets.{good:?}.prices.mean"),
            snapshot.markets[good].prices.mean(),
        )
    });
    Ok(numbers("", &serde_json::to_value(snapshot)?)
        .into_iter()
        .filter(|(name, _)| comparable(name))
        .chain(prices)
        .collect())
}

fn numbers(name: &str, value: &Value) -> Vec<(String, f64)> {
    let inside = |part: &str| match name {
        "" => part.to_owned(),
        _ => format!("{name}.{part}"),
    };
    match value {
        Value::Number(number) => vec![(name.to_owned(), number.as_f64().unwrap_or_default())],
        Value::Object(fields) => fields
            .iter()
            .flat_map(|(field, value)| numbers(&inside(field), value))
            .collect(),
        Value::Array(values) if values.len() == Good::COUNT => Good::ALL
            .iter()
            .zip(values)
            .flat_map(|(good, value)| numbers(&inside(&format!("{good:?}")), value))
            .collect(),
        Value::Array(values) => values
            .iter()
            .enumerate()
            .flat_map(|(place, value)| numbers(&inside(&place.to_string()), value))
            .collect(),
        Value::Null | Value::Bool(_) | Value::String(_) => Vec::new(),
    }
}

fn comparable(name: &str) -> bool {
    let root = name.split('.').next().unwrap_or(name);
    !INCOMPARABLE.contains(&root) && !REPEATED.iter().any(|ending| name.ends_with(ending))
}

impl Estimate {
    fn of(values: impl Iterator<Item = f64>) -> Self {
        let values = values.collect::<Vec<_>>();
        let count = values.len().max(1) as f64;
        let mean = values.iter().sum::<f64>() / count;
        let squares = values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>();
        Self {
            mean,
            error: (squares / (count - 1.0).max(1.0) / count).sqrt(),
        }
    }
}

impl Gap {
    fn between(alone: &[Life], grouped: &[Life], read: impl Fn(&Life) -> f64) -> Self {
        let alone = Estimate::of(alone.iter().map(&read));
        let grouped = Estimate::of(grouped.iter().map(&read));
        Self {
            alone: alone.mean,
            grouped: grouped.mean,
            error: alone.error.hypot(grouped.error),
        }
    }

    fn drifting(usual: f64, drifts: impl Iterator<Item = f64>) -> Self {
        let Estimate { mean, error } = Estimate::of(drifts);
        Self {
            alone: usual,
            grouped: usual + mean,
            error,
        }
    }

    fn difference(&self) -> f64 {
        self.grouped - self.alone
    }

    fn share(&self) -> f64 {
        match self.difference() {
            0.0 => 0.0,
            difference => difference / self.alone.abs(),
        }
    }

    pub fn verdict(&self) -> Verdict {
        let certain = self.difference().abs() > BEYOND_CHANCE * self.error;
        match (self.share().abs() >= MATERIAL, certain) {
            (false, _) => Verdict::Alike,
            (true, false) => Verdict::Unsure,
            (true, true) => Verdict::Apart,
        }
    }

    pub fn trend(&self, before: &Self) -> Trend {
        let grown = self.difference().abs() - before.difference().abs();
        let certain = grown.abs() > BEYOND_CHANCE * self.error.hypot(before.error);
        let material = grown.abs() >= MATERIAL * self.alone.abs();
        match (certain && material, grown > 0.0) {
            (false, _) => Trend::Steady,
            (true, false) => Trend::Closer,
            (true, true) => Trend::Further,
        }
    }
}

impl Display for Gap {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mark = match self.verdict() {
            Verdict::Alike => ' ',
            Verdict::Unsure => '?',
            Verdict::Apart => '!',
        };
        let share = self.share();
        let share = match (share.is_finite(), share.abs() < MANIFOLD) {
            (false, _) => format!("from none{mark}"),
            (true, true) => format!("{:+.1}%{mark}", share * 100.0),
            (true, false) => format!("{:.0}x{mark}", share + 1.0),
        };
        f.pad(&share)
    }
}

impl Plan {
    fn orders(&self, groups: GroupTarget) -> GroupTarget {
        self.order_groups
            .unwrap_or_else(|| Detail::from(groups).orders)
    }

    pub fn compare(&self, device: &Device) -> Result<Report> {
        let traces = |days| Traces { device, days };
        let alone = self.lives(GroupTarget::EACH, &traces(self.traced_days()))?;
        let grouped = self
            .groups
            .iter()
            .map(|&groups| self.lives(groups, &traces(BTreeSet::new())))
            .collect::<Result<Vec<_>>>()?;
        let gaps = |read: &dyn Fn(&Life) -> f64| {
            grouped
                .iter()
                .map(|grouped| Gap::between(&alone, grouped, read))
                .collect::<Vec<_>>()
        };
        let names = alone
            .iter()
            .chain(grouped.iter().flatten())
            .flat_map(|life| life.averages.keys())
            .collect::<BTreeSet<_>>();
        let measures = names
            .into_iter()
            .map(|name| {
                let gaps = gaps(&|life| life.averages.get(name).copied().unwrap_or_default());
                (name.clone(), gaps)
            })
            .collect();
        let contrasts = alone
            .iter()
            .flat_map(|life| &life.contrasts)
            .collect::<Vec<_>>();
        let distributions =
            self.groups
                .iter()
                .zip(&grouped)
                .flat_map(|(&groups, lives)| {
                    self.seeds.iter().zip(&alone).zip(lives).map(
                        move |((&seed, reference), run)| {
                            run.distribution
                                .compare(&reference.distribution, groups, seed)
                        },
                    )
                })
                .collect();
        Ok(Report {
            plan: self.clone(),
            distributions,
            measures,
            drifts: TOTALS
                .into_iter()
                .map(|field| self.drift(field, &contrasts))
                .filter(|drift| apart(&drift.day))
                .collect(),
        })
    }

    fn traced_days(&self) -> BTreeSet<u32> {
        let starts = self.days.saturating_sub(self.settled);
        (1..=self.traced.min(starts))
            .map(|turn| turn * starts / (self.traced + 1) + 1)
            .collect()
    }

    fn drift(&self, field: Field, contrasts: &[&Contrast]) -> Drift {
        let usual = Estimate::of(contrasts.iter().map(|day| day.alone.turnover(field))).mean;
        let gaps = |moved: &dyn Fn(&Movement) -> f64| {
            (0..self.groups.len())
                .map(|place| {
                    let drifts = contrasts
                        .iter()
                        .map(|day| moved(&day.grouped[place]) - moved(&day.alone));
                    Gap::drifting(usual, drifts)
                })
                .collect::<Vec<_>>()
        };
        let steps = contrasts
            .iter()
            .flat_map(|day| day.grouped.iter().chain([&day.alone]))
            .flat_map(|movement| movement.steps(field).map(|(step, _)| step))
            .collect::<BTreeSet<_>>();
        let mut steps = steps
            .into_iter()
            .map(|step| StepDrift {
                step: step.clone(),
                gaps: gaps(&|movement| movement.by(field, step)),
            })
            .filter(|drift| apart(&drift.gaps))
            .collect::<Vec<_>>();
        steps.sort_by(|one, other| widest(&other.gaps).total_cmp(&widest(&one.gaps)));
        steps.truncate(WORST_STEPS);
        Drift {
            field,
            day: gaps(&|movement| movement.whole(field)),
            steps,
        }
    }

    fn lives(&self, groups: GroupTarget, traces: &Traces) -> Result<Vec<Life>> {
        self.seeds
            .iter()
            .map(|&seed| {
                eprintln!("{} with seed {seed}", label(groups));
                Life::of(self, groups, seed, traces)
            })
            .collect()
    }
}

fn apart(gaps: &[Gap]) -> bool {
    gaps.iter().any(|gap| gap.verdict() == Verdict::Apart)
}

fn widest(gaps: &[Gap]) -> f64 {
    gaps.iter()
        .filter(|gap| gap.verdict() == Verdict::Apart)
        .map(|gap| gap.share().abs())
        .fold(0.0, f64::max)
}

fn label(groups: GroupTarget) -> String {
    match groups {
        GroupTarget::EACH => "ungrouped".to_owned(),
        _ => format!("{} groups", groups.get()),
    }
}

impl Report {
    pub fn smallest_distribution_target(&self, limit: f64) -> Option<GroupTarget> {
        self.plan
            .groups
            .iter()
            .copied()
            .filter(|groups| groups.get() < self.plan.people)
            .filter(|&groups| {
                let gaps = self
                    .distributions
                    .iter()
                    .filter(|gap| gap.groups == groups)
                    .collect::<Vec<_>>();
                !gaps.is_empty()
                    && gaps.iter().all(|gap| gap.maximum() < limit)
                    && self
                        .plan
                        .seeds
                        .iter()
                        .all(|seed| gaps.iter().any(|gap| gap.seed == *seed))
            })
            .min_by_key(|groups| groups.get())
    }

    pub fn require_distributions_below(&self, limit: f64) -> Result<()> {
        let worst = self
            .distributions
            .iter()
            .max_by(|a, b| a.maximum().total_cmp(&b.maximum()))
            .ok_or_else(|| anyhow!("no distributions to compare"))?;
        (worst.maximum() < limit)
            .then_some(())
            .ok_or_else(|| anyhow!("expected each distribution gap below {limit}% for {worst}"))
    }

    pub fn require_consumption_below(&self, limit: f64) -> Result<()> {
        let peak = |gap: &Differences| gap.consumption_peak().unwrap_or(f64::INFINITY);
        let worst = self
            .distributions
            .iter()
            .max_by(|a, b| peak(a).total_cmp(&peak(b)))
            .ok_or_else(|| anyhow!("no consumption data to compare"))?;
        let actual = worst
            .consumption_peak()
            .ok_or_else(|| anyhow!("missing consumption data for {worst}"))?;
        (actual < limit)
            .then_some(())
            .ok_or_else(|| anyhow!("expected each consumption gap below {limit}% for {worst}"))
    }

    pub fn since(&self, before: &Self) -> Result<Progress> {
        (self.plan == before.plan)
            .then(|| Progress {
                changes: self
                    .measures
                    .iter()
                    .filter_map(|(measure, after)| {
                        before
                            .measures
                            .get(measure)
                            .map(|before| (measure, before, after))
                    })
                    .flat_map(|(measure, before, after)| {
                        self.plan.groups.iter().zip(before.iter().zip(after)).map(
                            move |(&groups, (before, after))| Change {
                                measure: measure.clone(),
                                groups,
                                before: *before,
                                after: *after,
                                trend: after.trend(before),
                            },
                        )
                    })
                    .filter(|change| change.trend != Trend::Steady)
                    .collect(),
            })
            .ok_or_else(|| anyhow!("the earlier report compared other worlds"))
    }

    fn apart(&self) -> Vec<(&String, &Vec<Gap>)> {
        let mut apart = self
            .measures
            .iter()
            .filter(|(name, gaps)| !HEADLINES.contains(&name.as_str()) && widest(gaps) > 0.0)
            .collect::<Vec<_>>();
        apart.sort_by(|(_, one), (_, other)| widest(other).total_cmp(&widest(one)));
        apart
    }

    fn heading(&self, f: &mut Formatter<'_>, title: &str, first: &str) -> fmt::Result {
        write!(f, "\n{title:<54}{first:>16}")?;
        self.plan
            .groups
            .iter()
            .try_for_each(|&groups| write!(f, "{:>16}", label(groups)))?;
        writeln!(f)
    }
}

fn row(f: &mut Formatter<'_>, name: &str, gaps: &[Gap]) -> fmt::Result {
    let alone = gaps.first().map_or(0.0, |gap| gap.alone);
    write!(f, "{name:<54}{alone:>16.1}")?;
    gaps.iter().try_for_each(|gap| write!(f, "{gap:>16}"))?;
    writeln!(f)
}

impl Display for Report {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let Plan {
            people,
            seeds,
            days,
            averaged,
            ..
        } = &self.plan;
        writeln!(
            f,
            "{people} people, {} seeds, averages of the last {} of {days} days",
            seeds.len(),
            averaged.min(days),
        )?;
        for distribution in &self.distributions {
            writeln!(f, "{distribution}")?;
        }
        writeln!(f, "! beyond chance    ? could be chance")?;
        self.heading(f, "headlines", "ungrouped")?;
        HEADLINES
            .iter()
            .filter_map(|&name| self.measures.get(name).map(|gaps| (name, gaps)))
            .try_for_each(|(name, gaps)| row(f, name, gaps))?;
        self.heading(f, "other gaps beyond chance", "ungrouped")?;
        self.apart()
            .into_iter()
            .try_for_each(|(name, gaps)| row(f, name, gaps))?;
        let days = self.plan.traced_days().len() * seeds.len();
        let title = format!(
            "error in day {} after grouping, {days} starts",
            self.plan.settled + 1
        );
        self.heading(f, &title, "moved in a day")?;
        self.drifts.iter().try_for_each(|drift| {
            row(f, &format!("{:?}", drift.field), &drift.day)?;
            drift
                .steps
                .iter()
                .try_for_each(|drift| row(f, &format!("  {}", drift.step), &drift.gaps))
        })
    }
}

impl Progress {
    pub fn settle(&self) -> Result<()> {
        let worse = self
            .changes
            .iter()
            .filter(|change| {
                change.trend == Trend::Further && HEADLINES.contains(&change.measure.as_str())
            })
            .map(|change| change.measure.as_str())
            .collect::<BTreeSet<_>>();
        worse
            .is_empty()
            .then_some(())
            .ok_or_else(|| anyhow!("grouped runs moved away from ungrouped ones: {worse:?}"))
    }
}

impl Display for Progress {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "\n{:<38}{:>16}{:>16}{:>16}",
            "changes beyond chance", "groups", "before", "after"
        )?;
        self.changes.iter().try_for_each(|change| {
            let trend = match change.trend {
                Trend::Steady => "steady",
                Trend::Closer => "closer",
                Trend::Further => "further",
            };
            writeln!(
                f,
                "{:<38}{:>16}{:>16}{:>16}  {trend}",
                change.measure,
                change.groups.get(),
                change.before,
                change.after
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_compute::testing::device;

    fn gap(alone: f64, grouped: f64, error: f64) -> Gap {
        Gap {
            alone,
            grouped,
            error,
        }
    }

    #[test]
    fn only_large_gaps_beyond_chance_count_as_apart() {
        assert_eq!(gap(100.0, 104.0, 0.1).verdict(), Verdict::Alike);
        assert_eq!(gap(100.0, 130.0, 10.0).verdict(), Verdict::Unsure);
        assert_eq!(gap(100.0, 130.0, 1.0).verdict(), Verdict::Apart);
        assert_eq!(gap(0.0, 0.0, 0.0).verdict(), Verdict::Alike);
        assert_eq!(gap(0.0, 5.0, 0.1).verdict(), Verdict::Apart);
    }

    #[test]
    fn a_day_is_split_into_what_each_step_moved() {
        let step = |name: &str| Step::System {
            phase: "work".to_owned(),
            name: name.to_owned(),
        };
        let total = |step, total| StepTotal {
            step,
            field: Field::Shortage,
            total,
        };
        let movement = Movement::from(vec![
            total(Step::Start, 9),
            total(Step::Start, 0),
            total(step("feed"), 7),
            total(step("serve"), 4),
            total(step("feed"), 5),
        ]);
        let field = Field::Shortage;
        assert_eq!(movement.by(field, &Step::Start), 0.0);
        assert_eq!(movement.by(field, &step("feed")), 8.0);
        assert_eq!(movement.by(field, &step("serve")), -3.0);
        assert_eq!(movement.whole(field), 5.0);
        assert_eq!(movement.turnover(field), 11.0);
    }

    #[test]
    fn a_gap_moves_only_when_the_change_is_beyond_chance() {
        let [wide, narrow, unsure] = [
            gap(100.0, 130.0, 1.0),
            gap(100.0, 98.0, 1.0),
            gap(100.0, 98.0, 10.0),
        ];
        assert_eq!(narrow.trend(&wide), Trend::Closer);
        assert_eq!(wide.trend(&narrow), Trend::Further);
        assert_eq!(wide.trend(&wide), Trend::Steady);
        assert_eq!(unsure.trend(&wide), Trend::Steady);
    }

    #[test]
    fn a_world_matches_itself_and_a_wider_headline_gap_fails_on_gpu() -> Result<()> {
        let plan = Plan {
            people: 2_000,
            groups: vec![GroupTarget::EACH, GroupTarget::at_least_one(200)],
            order_groups: Some(GroupTarget::EACH),
            seeds: vec![1, 2],
            days: 4,
            averaged: 2,
            traced: 2,
            settled: 1,
            economy: Economy::Industrial,
            experiment: Experiment::Baseline,
        };
        let report = plan.compare(&device(64)?)?;
        assert_eq!(report.distributions.len(), 4);
        assert!(
            report.distributions[..2]
                .iter()
                .all(|d| d.closing_rows == Some(2_000))
        );
        assert!(
            report.distributions[2..]
                .iter()
                .all(|d| d.closing_rows == Some(200))
        );
        assert!(report.distributions[..2].iter().all(|d| d.maximum() == 0.0));
        assert!(
            report.distributions[..2]
                .iter()
                .all(|d| d.consumption_peak() == Some(0.0))
        );
        let consumption = report
            .distributions
            .iter()
            .filter_map(Differences::consumption_peak)
            .fold(0.0, f64::max);
        assert!(consumption > 0.0);
        assert!(report.require_consumption_below(consumption).is_err());
        report.require_consumption_below(consumption + 1.0)?;
        let peak = report
            .distributions
            .iter()
            .map(Differences::maximum)
            .fold(0.0, f64::max);
        assert!(peak > 0.0);
        assert_eq!(report.smallest_distribution_target(peak), None);
        assert_eq!(
            report.smallest_distribution_target(peak + 1.0),
            Some(plan.groups[1])
        );
        assert!(report.require_distributions_below(peak).is_err());
        report.require_distributions_below(peak + 1.0)?;
        let shares = |place: usize| {
            report
                .measures
                .values()
                .map(move |gaps| gaps[place].share().abs())
        };
        assert!(shares(0).all(|share| share == 0.0));
        assert!(shares(1).any(|share| share > 0.0));
        assert!(!report.drifts.is_empty());
        report.drifts.iter().for_each(|drift| {
            let steps = drift.steps.iter().map(|step| &step.gaps);
            steps
                .chain([&drift.day])
                .for_each(|gaps| assert_eq!(gaps[0].difference(), 0.0));
        });
        assert!(
            HEADLINES
                .iter()
                .all(|&name| report.measures.contains_key(name))
        );

        let saved: Report = serde_json::from_slice(&serde_json::to_vec(&report)?)?;
        let unchanged = report.since(&saved)?;
        assert!(unchanged.changes.is_empty());
        unchanged.settle()?;

        let mut worse = report.clone();
        worse
            .measures
            .insert("homeless".to_owned(), vec![gap(100.0, 200.0, 1.0); 2]);
        let mut better = saved.clone();
        better
            .measures
            .insert("homeless".to_owned(), vec![gap(100.0, 100.0, 1.0); 2]);
        assert!(worse.since(&better)?.settle().is_err());
        better.since(&worse)?.settle()?;

        let elsewhere = Report {
            plan: Plan {
                people: 3_000,
                ..plan
            },
            ..saved
        };
        assert!(report.since(&elsewhere).is_err());
        Ok(())
    }
}
