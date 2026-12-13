use anyhow::{Context, Result, anyhow};
use bad_econ_domain::Good;
use clap::Parser;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Parser)]
struct Arguments {
    #[arg(long, default_value_t = 365)]
    from: u64,
    #[arg(long, default_value_t = 730)]
    to: u64,
    #[arg(long, value_delimiter = ',')]
    baseline: Vec<PathBuf>,
    #[arg(long, value_delimiter = ',')]
    candidate: Vec<PathBuf>,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "Grain,Flour,Bread,Flax,Linen,Cloth,Wood,Tools"
    )]
    goods: Vec<String>,
}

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

    fn sum(&self, key: &str) -> f64 {
        self.sums.get(key).copied().unwrap_or(0.0)
    }

    fn mean(&self, key: &str) -> Option<f64> {
        self.counts
            .get(key)
            .filter(|count| **count > 0.0)
            .map(|count| self.sum(key) / count)
    }
}

fn number(value: &Value, path: &[&str]) -> Option<f64> {
    path.iter()
        .try_fold(value, |value, key| value.get(*key))
        .and_then(Value::as_f64)
}

fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator > 0.0).then(|| numerator / denominator)
}

fn read(path: &Path, from: u64, to: u64) -> Result<Totals> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    text.lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str::<Value>(line).map_err(anyhow::Error::from))
        .filter(|sample| {
            sample.as_ref().map_or(true, |sample| {
                number(sample, &["day"]).is_some_and(|day| day >= from as f64 && day <= to as f64)
            })
        })
        .try_fold(Totals::default(), |mut totals, sample| {
            let sample = sample?;
            Good::ALL.into_iter().enumerate().for_each(|(index, good)| {
                let flow = &sample["goods"][index];
                [
                    "produced",
                    "resold",
                    "final_made",
                    "final_resold",
                    "stock_makers",
                    "stock_resellers",
                    "unmet",
                ]
                .into_iter()
                .for_each(|field| {
                    totals.add(
                        format!("{good:?}.{field}"),
                        number(flow, &[field]).unwrap_or(0.0),
                    );
                });
                ["median_excess_ppm", "violation_ppm", "slope_ppm"]
                    .into_iter()
                    .for_each(|field| {
                        number(flow, &["gaps", field])
                            .into_iter()
                            .for_each(|value| totals.add(format!("{good:?}.gaps.{field}"), value));
                    });
                ["absent", "trial", "trading", "liquidating"]
                    .into_iter()
                    .for_each(|field| {
                        number(flow, &["positions", field])
                            .into_iter()
                            .for_each(|value| {
                                totals.add(format!("{good:?}.positions.{field}"), value)
                            });
                    });
                let tiers = &sample["structure"]["tiers"][index];
                ["direct", "one", "two", "deeper", "unreached"]
                    .into_iter()
                    .for_each(|field| {
                        number(tiers, &[field])
                            .into_iter()
                            .for_each(|value| totals.add(format!("{good:?}.tiers.{field}"), value));
                    });
            });
            ["mean_distance", "p90_distance", "reseller_ppm"]
                .into_iter()
                .for_each(|field| {
                    number(&sample, &["shopping", field])
                        .into_iter()
                        .for_each(|value| totals.add(format!("shopping.{field}"), value));
                });
            [
                "churn_ppm",
                "new_ppm",
                "hub_overlap_ppm",
                "degree_gini_ppm",
                "coverage_ppm",
                "active",
            ]
            .into_iter()
            .for_each(|field| {
                number(&sample, &["structure", field])
                    .into_iter()
                    .for_each(|value| totals.add(format!("structure.{field}"), value));
            });
            sample["structure"]["margins"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .for_each(|(bin, margin)| {
                    let sellers = number(margin, &["sellers"]).unwrap_or(0.0);
                    let median = number(margin, &["median_margin_ppm"]).unwrap_or(0.0);
                    totals.add(format!("margins.{bin}.sellers"), sellers);
                    totals.add(format!("margins.{bin}.weighted"), sellers * median);
                });
            Ok(totals)
        })
}

fn metrics(totals: &Totals, goods: &[Good]) -> Vec<(String, Option<f64>)> {
    let per_good = goods.iter().flat_map(|good| {
        let key = |field: &str| format!("{good:?}.{field}");
        let sum = |field: &str| totals.sum(&key(field));
        let tiers = ["direct", "one", "two", "deeper", "unreached"];
        let tier_total = tiers
            .iter()
            .map(|tier| sum(&format!("tiers.{tier}")))
            .sum::<f64>();
        [
            (
                key("resale_multiplier"),
                ratio(sum("resold"), sum("produced")),
            ),
            (
                key("middleman_share"),
                ratio(sum("final_resold"), sum("final_resold") + sum("final_made")),
            ),
            (key("flow_depth"), ratio(sum("resold"), sum("final_resold"))),
            (
                key("reseller_stock_share"),
                ratio(
                    sum("stock_resellers"),
                    sum("stock_resellers") + sum("stock_makers"),
                ),
            ),
            (key("unmet_per_resold"), ratio(sum("unmet"), sum("resold"))),
            (
                key("gap_excess_ppm"),
                totals.mean(&key("gaps.median_excess_ppm")),
            ),
            (
                key("gap_violation_ppm"),
                totals.mean(&key("gaps.violation_ppm")),
            ),
            (key("gap_slope_ppm"), totals.mean(&key("gaps.slope_ppm"))),
            (key("trial_positions"), totals.mean(&key("positions.trial"))),
            (
                key("trading_positions"),
                totals.mean(&key("positions.trading")),
            ),
            (
                key("liquidating_positions"),
                totals.mean(&key("positions.liquidating")),
            ),
        ]
        .into_iter()
        .chain(tiers.into_iter().map(move |tier| {
            (
                key(&format!("tier_{tier}_share")),
                ratio(sum(&format!("tiers.{tier}")), tier_total),
            )
        }))
        .collect::<Vec<_>>()
    });
    let structure = [
        "churn_ppm",
        "new_ppm",
        "hub_overlap_ppm",
        "degree_gini_ppm",
        "coverage_ppm",
        "active",
    ]
    .into_iter()
    .map(|field| {
        (
            format!("structure.{field}"),
            totals.mean(&format!("structure.{field}")),
        )
    });
    let shopping = ["mean_distance", "p90_distance", "reseller_ppm"]
        .into_iter()
        .map(|field| {
            (
                format!("shopping.{field}"),
                totals.mean(&format!("shopping.{field}")),
            )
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
    per_good
        .chain(structure)
        .chain(shopping)
        .chain(margins)
        .collect()
}

fn median(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    (!values.is_empty()).then(|| values[values.len() / 2])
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
    let pairs = arguments
        .baseline
        .iter()
        .zip(&arguments.candidate)
        .map(|(baseline, candidate)| {
            Ok((
                metrics(&read(baseline, arguments.from, arguments.to)?, &goods),
                metrics(&read(candidate, arguments.from, arguments.to)?, &goods),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let names = pairs
        .first()
        .map(|(baseline, _)| {
            baseline
                .iter()
                .map(|(name, _)| name.clone())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    println!(
        "metric\tbaseline_median\tcandidate_median\tdiff_median\tup\tdown\tper_run(baseline→candidate)"
    );
    names.iter().enumerate().for_each(|(index, name)| {
        let values = pairs
            .iter()
            .map(|(baseline, candidate)| (baseline[index].1, candidate[index].1))
            .collect::<Vec<_>>();
        let mut before = values
            .iter()
            .filter_map(|(value, _)| *value)
            .collect::<Vec<_>>();
        let mut after = values
            .iter()
            .filter_map(|(_, value)| *value)
            .collect::<Vec<_>>();
        let mut diffs = values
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
            render(median(&mut before)),
            render(median(&mut after)),
            render(median(&mut diffs)),
        );
    });
    Ok(())
}
