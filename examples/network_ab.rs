use anyhow::{Context, Result, anyhow};
use bad_econ::diagnostics::{Database, Stream};
use bad_econ_domain::Good;
use clap::Parser;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Parser)]
struct Arguments {
    #[arg(long, default_value_os_t = Database::default_path())]
    database: PathBuf,
    #[arg(long, default_value_t = 365)]
    from: u64,
    #[arg(long, default_value_t = 730)]
    to: u64,
    #[arg(long, required = true, value_delimiter = ',')]
    baseline: Vec<u64>,
    #[arg(long, required = true, value_delimiter = ',')]
    candidate: Vec<u64>,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "Grain,Flour,Bread,Flax,Linen,Cloth,Wood,Tools"
    )]
    goods: Vec<String>,
}

const FLOWS: [&str; 7] = [
    "produced",
    "resold",
    "final_made",
    "final_resold",
    "stock_makers",
    "stock_resellers",
    "unmet",
];
const GAPS: [&str; 3] = ["median_excess_ppm", "violation_ppm", "slope_ppm"];
const POSITIONS: [&str; 3] = ["trial", "trading", "liquidating"];
const TIERS: [&str; 5] = ["direct", "one", "two", "deeper", "unreached"];
const SHOPPING: [&str; 3] = ["mean_distance", "p90_distance", "reseller_ppm"];
const STRUCTURE: [&str; 6] = [
    "churn_ppm",
    "new_ppm",
    "hub_overlap_ppm",
    "degree_gini_ppm",
    "coverage_ppm",
    "active",
];

#[derive(Default)]
struct Totals {
    sums: BTreeMap<String, f64>,
    counts: BTreeMap<String, f64>,
}

impl Totals {
    fn add(&mut self, key: String, value: f64) {
        *self.sums.entry(key.clone()).or_default() += value;
        *self.counts.entry(key).or_default() += 1.0;
    }

    fn record(&mut self, prefix: &str, values: &Value, fields: &[&str]) {
        fields.iter().for_each(|&field| {
            if let Some(value) = values[field].as_f64() {
                self.add(format!("{prefix}.{field}"), value);
            }
        });
    }

    fn sample(&mut self, sample: &Value) {
        Good::ALL.into_iter().enumerate().for_each(|(index, good)| {
            let flow = &sample["goods"][index];
            let tiers = &sample["structure"]["tiers"][index];
            self.record(&format!("{good:?}"), flow, &FLOWS);
            self.record(&format!("{good:?}.gaps"), &flow["gaps"], &GAPS);
            self.record(
                &format!("{good:?}.positions"),
                &flow["positions"],
                &POSITIONS,
            );
            self.record(&format!("{good:?}.tiers"), tiers, &TIERS);
        });
        self.record("shopping", &sample["shopping"], &SHOPPING);
        self.record("structure", &sample["structure"], &STRUCTURE);
        sample["structure"]["margins"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .for_each(|(bin, margin)| {
                let sellers = margin["sellers"].as_f64().unwrap_or(0.0);
                let median = margin["median_margin_ppm"].as_f64().unwrap_or(0.0);
                self.add(format!("margins.{bin}.sellers"), sellers);
                self.add(format!("margins.{bin}.weighted"), sellers * median);
            });
    }

    fn sum(&self, key: &str) -> f64 {
        self.sums.get(key).copied().unwrap_or(0.0)
    }

    fn mean(&self, key: &str) -> Option<f64> {
        self.counts.get(key).map(|count| self.sum(key) / count)
    }
}

fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator > 0.0).then(|| numerator / denominator)
}

fn read(db: &Database, id: u64, from: u64, to: u64) -> Result<Totals> {
    let mut totals = Totals::default();
    for sample in db.samples::<Value>(id, Stream::Network)? {
        if sample["day"]
            .as_u64()
            .is_some_and(|day| (from..=to).contains(&day))
        {
            totals.sample(&sample);
        }
    }
    (!totals.counts.is_empty())
        .then_some(totals)
        .with_context(|| format!("no network samples in run {id} between days {from} and {to}"))
}

fn metrics(totals: &Totals, goods: &[Good]) -> Vec<(String, Option<f64>)> {
    let per_good = goods.iter().flat_map(|good| {
        let key = |field: &str| format!("{good:?}.{field}");
        let sum = |field: &str| totals.sum(&key(field));
        let tiers = TIERS.map(|tier| sum(&format!("tiers.{tier}")));
        let tier_total = tiers.iter().sum::<f64>();
        let ratios = [
            ("resale_multiplier", sum("resold"), sum("produced")),
            (
                "middleman_share",
                sum("final_resold"),
                sum("final_resold") + sum("final_made"),
            ),
            ("flow_depth", sum("resold"), sum("final_resold")),
            (
                "reseller_stock_share",
                sum("stock_resellers"),
                sum("stock_resellers") + sum("stock_makers"),
            ),
            ("unmet_per_resold", sum("unmet"), sum("resold")),
        ]
        .map(|(name, part, whole)| (key(name), ratio(part, whole)));
        let means = [
            ("gap_excess_ppm", "gaps.median_excess_ppm"),
            ("gap_violation_ppm", "gaps.violation_ppm"),
            ("gap_slope_ppm", "gaps.slope_ppm"),
            ("trial_positions", "positions.trial"),
            ("trading_positions", "positions.trading"),
            ("liquidating_positions", "positions.liquidating"),
        ]
        .map(|(name, field)| (key(name), totals.mean(&key(field))));
        let shares = TIERS
            .into_iter()
            .zip(tiers)
            .map(|(tier, count)| (key(&format!("tier_{tier}_share")), ratio(count, tier_total)));
        ratios
            .into_iter()
            .chain(means)
            .chain(shares)
            .collect::<Vec<_>>()
    });
    let averages = STRUCTURE
        .map(|field| format!("structure.{field}"))
        .into_iter()
        .chain(SHOPPING.map(|field| format!("shopping.{field}")))
        .map(|key| {
            let mean = totals.mean(&key);
            (key, mean)
        });
    let margins = (0..5).map(|bin| {
        (
            format!("margin_ppm.rivals_bin_{bin}"),
            ratio(
                totals.sum(&format!("margins.{bin}.weighted")),
                totals.sum(&format!("margins.{bin}.sellers")),
            ),
        )
    });
    per_good.chain(averages).chain(margins).collect()
}

fn median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut values = values.collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}

fn render(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_string(), |value| format!("{value:.4}"))
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    (arguments.baseline.len() == arguments.candidate.len())
        .then_some(())
        .ok_or_else(|| anyhow!("baseline and candidate need the same number of runs"))?;
    let goods = arguments
        .goods
        .iter()
        .map(|name| {
            Good::ALL
                .into_iter()
                .find(|good| format!("{good:?}").eq_ignore_ascii_case(name))
                .ok_or_else(|| anyhow!("unknown good {name}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let db = Database::new(arguments.database, None);
    let load = |&id: &u64| -> Result<_> {
        Ok(metrics(
            &read(&db, id, arguments.from, arguments.to)?,
            &goods,
        ))
    };
    let pairs = arguments
        .baseline
        .iter()
        .zip(&arguments.candidate)
        .map(|(baseline, candidate)| Ok((load(baseline)?, load(candidate)?)))
        .collect::<Result<Vec<_>>>()?;
    println!(
        "metric\tbaseline_median\tcandidate_median\tdiff_median\tup\tdown\tper_run(baseline→candidate)"
    );
    let names = pairs.first().into_iter().flat_map(|(baseline, _)| baseline);
    names.enumerate().for_each(|(index, (name, _))| {
        let values = pairs
            .iter()
            .map(|(baseline, candidate)| (baseline[index].1, candidate[index].1))
            .collect::<Vec<_>>();
        let diffs = values
            .iter()
            .filter_map(|(baseline, candidate)| Some(candidate.as_ref()? - baseline.as_ref()?))
            .collect::<Vec<_>>();
        let up = diffs.iter().filter(|diff| **diff > 0.0).count();
        let down = diffs.iter().filter(|diff| **diff < 0.0).count();
        let runs = values
            .iter()
            .map(|(baseline, candidate)| format!("{}→{}", render(*baseline), render(*candidate)))
            .collect::<Vec<_>>()
            .join(" ");
        println!(
            "{name}\t{}\t{}\t{}\t{up}\t{down}\t{runs}",
            render(median(values.iter().filter_map(|(value, _)| *value))),
            render(median(values.iter().filter_map(|(_, value)| *value))),
            render(median(diffs.iter().copied())),
        );
    });
    Ok(())
}
