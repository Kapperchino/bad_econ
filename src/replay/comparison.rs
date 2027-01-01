use super::{AuditSchedule, Opening, Priming, Series, Session, Window};
use crate::{Audits, DEFAULT_WORKGROUP};
use anyhow::{Context, Result};
use bad_econ_core::gpu::workload::RowPacking;
use clap::Args;
use serde::{Deserialize, Serialize};
use std::{
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Args)]
pub(crate) struct ComparisonArgs {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[command(flatten)]
    opening: Opening,
    #[arg(long, default_value = "3")]
    days: NonZeroU32,
    #[arg(long, default_value = "2")]
    repeat: NonZeroU32,
    #[arg(long, default_value_t = DEFAULT_WORKGROUP)]
    baseline_workgroup: u32,
    #[arg(
        long,
        help = "Candidate width (default 128, or the baseline width for separate builds or audit comparisons)"
    )]
    candidate_workgroup: Option<u32>,
    #[arg(long)]
    baseline_audit_every: Option<NonZeroU32>,
    #[arg(
        long,
        help = "Compare audit cadences at the baseline width unless overridden"
    )]
    candidate_audit_every: Option<NonZeroU32>,
    #[arg(long, requires = "restore", conflicts_with_all = ["warmup", "save_start"])]
    baseline_bin: Option<PathBuf>,
    #[arg(long, requires = "restore", conflicts_with_all = ["warmup", "save_start"])]
    candidate_bin: Option<PathBuf>,
    #[arg(long, conflicts_with_all=["baseline_bin","candidate_bin","candidate_workgroup","candidate_audit_every"],help="Compare the largest eligible count filter against ordinary row order at the baseline width and audit cadence")]
    tune_packing: bool,
}

#[derive(Serialize)]
struct Comparison {
    #[serde(skip_serializing_if = "Option::is_none")]
    packing: Option<Packing>,
    median_speedup: f64,
    mean_speedup: f64,
    reserved_bytes_delta: i128,
    in_use_bytes_delta: i128,
    baseline_bin: PathBuf,
    candidate_bin: PathBuf,
    baseline: Series,
    candidate: Series,
}

#[derive(Serialize, Deserialize, Debug)]
enum Choice {
    Original,
    ByCount,
}

#[derive(Serialize, Deserialize)]
struct Packing {
    system: String,
    selected: Choice,
}

impl Packing {
    fn decide(system: &str, comparison: &Comparison) -> Self {
        let control = &comparison.baseline.trials;
        let grouped = &comparison.candidate.trials;
        let elapsed =
            |trial: &super::Trial| trial.daily.iter().map(|day| day.milliseconds).sum::<f64>();
        let consistent = control.len() >= 2
            && control.len() == grouped.len()
            && control
                .iter()
                .zip(grouped)
                .all(|(a, b)| elapsed(b) < elapsed(a));
        let selected = match consistent
            && comparison.median_speedup >= 1.01
            && comparison.mean_speedup >= 1.01
        {
            true => Choice::ByCount,
            false => Choice::Original,
        };
        Self {
            system: system.into(),
            selected,
        }
    }
}

#[derive(Deserialize)]
struct Saved {
    baseline: Series,
    packing: Option<Packing>,
}

pub(super) fn packing(
    diagnostics: &bad_econ::cli::Diagnostics,
    id: u64,
    start: &super::Start,
    width: u32,
) -> Result<RowPacking> {
    let saved: Saved = diagnostics.read(id, crate::Data::Comparison)?;
    let advice = saved
        .packing
        .context("comparison did not tune row packing")?;
    (saved.baseline.start == *start && saved.baseline.workgroup == width)
        .then_some(())
        .context("packing plan requires the same device, starting state and workgroup size")?;
    eprintln!(
        "Using {:?} for {} from DuckDB run {id}",
        advice.selected, advice.system
    );
    Ok(match advice.selected {
        Choice::Original => RowPacking::Ordered,
        Choice::ByCount => RowPacking::by_count(&[advice.system]),
    })
}

impl ComparisonArgs {
    fn external(&self, executable: &Path, window: Window) -> Result<Series> {
        let checkpoint = self
            .opening
            .restore
            .as_ref()
            .context("separate builds require --restore")?;
        let folder = tempfile::tempdir()?;
        let db =
            bad_econ::diagnostics::Database::new(folder.path().join("measurement.duckdb"), None);
        let output = Command::new(executable)
            .arg("replay")
            .arg("--database")
            .arg(db.path())
            .arg("--restore")
            .arg(checkpoint)
            .arg("--prime")
            .arg("--days")
            .arg(window.days.to_string())
            .arg("--workgroup")
            .arg(window.workgroup.to_string())
            .arg("--repeat")
            .arg(window.repeat.to_string())
            .args(
                window
                    .audits
                    .audit_every
                    .into_iter()
                    .flat_map(|every| ["--audit-every".to_owned(), every.to_string()]),
            )
            .stderr(Stdio::inherit())
            .output()
            .with_context(|| format!("starting {}", executable.display()))?;
        output
            .status
            .success()
            .then_some(())
            .with_context(|| format!("{} failed with {}", executable.display(), output.status))?;
        let series: Series = db.load(1, crate::Data::Replay).with_context(|| {
            format!(
                "reading the DuckDB measurement from {}",
                executable.display()
            )
        })?;
        (series.workgroup == window.workgroup
            && series.primed == Priming::Primed
            && series.trials.len() == window.repeat.get() as usize
            && series
                .trials
                .iter()
                .all(|trial| trial.daily.len() == window.days.get() as usize))
        .then_some(())
        .context("executable returned a different benchmark window")?;
        Ok(Series::new(
            series.start,
            series.workgroup,
            series.primed,
            series.trials,
        ))
    }

    fn local(&self, baseline: Window, candidate: Window) -> Result<Comparison> {
        let session = Session::open(&self.opening, baseline.workgroup, baseline.audits, &[])?;
        let discovery = match self.tune_packing {
            true => RowPacking::discover(),
            false => RowPacking::Ordered,
        };
        let before = session.trial_with(baseline, &discovery)?;
        let rule = self
            .tune_packing
            .then(|| {
                discovery
                    .largest()
                    .context("no eligible count filter in the measured window")
            })
            .transpose()?;
        let order = rule.map_or(RowPacking::Ordered, |name| {
            eprintln!("Testing count-based packing for {name}");
            RowPacking::by_count(&[name.into()])
        });
        let measure = || session.trial_with(candidate, &order);
        let after = measure()?;
        before.matches(&after, AuditSchedule::Varying)?;
        let mut a = Vec::new();
        let mut b = Vec::new();
        for round in 0..self.repeat.get() {
            match round % 2 {
                0 => {
                    a.push(session.trial(baseline)?);
                    b.push(measure()?);
                }
                _ => {
                    b.push(measure()?);
                    a.push(session.trial(baseline)?);
                }
            }
        }
        before.matches(
            a.first().context("no baseline measurements")?,
            AuditSchedule::Fixed,
        )?;
        let mut report = self.compare(
            Series::new(
                session.start.clone(),
                baseline.workgroup,
                Priming::Primed,
                a,
            ),
            Series::new(session.start, candidate.workgroup, Priming::Primed, b),
        )?;
        report.packing = rule.map(|name| Packing::decide(name, &report));
        Ok(report)
    }

    fn compare(&self, baseline: Series, candidate: Series) -> Result<Comparison> {
        (baseline.start == candidate.start)
            .then_some(())
            .context("device, scenario, arithmetic or starting state differs")?;
        let first = baseline
            .trials
            .first()
            .context("no baseline measurements")?;
        baseline
            .trials
            .iter()
            .chain(&candidate.trials)
            .try_for_each(|trial| trial.matches(first, AuditSchedule::Varying))?;
        let current = std::env::current_exe()?;
        Ok(Comparison {
            packing: None,
            median_speedup: baseline.median_day_ms / candidate.median_day_ms,
            mean_speedup: baseline.mean_day_ms / candidate.mean_day_ms,
            reserved_bytes_delta: i128::from(candidate.peak_reserved_bytes)
                - i128::from(baseline.peak_reserved_bytes),
            in_use_bytes_delta: i128::from(candidate.peak_in_use_bytes)
                - i128::from(baseline.peak_in_use_bytes),
            baseline_bin: self.baseline_bin.as_ref().unwrap_or(&current).clone(),
            candidate_bin: self.candidate_bin.as_ref().unwrap_or(&current).clone(),
            baseline,
            candidate,
        })
    }

    pub(crate) fn run(self) -> Result<()> {
        let baseline = Window {
            audits: Audits {
                audit_every: self.baseline_audit_every,
            },
            days: self.days,
            repeat: self.repeat,
            workgroup: self.baseline_workgroup,
        };
        let width = match (
            &self.baseline_bin,
            &self.candidate_bin,
            self.candidate_audit_every,
            self.baseline_audit_every,
        ) {
            (None, None, None, None) if !self.tune_packing => 128,
            _ => baseline.workgroup,
        };
        let candidate = Window {
            audits: Audits {
                audit_every: if self.tune_packing {
                    self.baseline_audit_every
                } else {
                    self.candidate_audit_every
                },
            },
            workgroup: self.candidate_workgroup.unwrap_or(width),
            ..baseline
        };
        let report = match (&self.baseline_bin, &self.candidate_bin) {
            (None, None) => self.local(baseline, candidate)?,
            (a, b) => {
                let current = std::env::current_exe()?;
                self.compare(
                    self.external(a.as_ref().unwrap_or(&current), baseline)?,
                    self.external(b.as_ref().unwrap_or(&current), candidate)?,
                )?
            }
        };
        eprintln!(
            "Matching states and phase counts. Median {:.2} ms to {:.2} ms ({:.3}x).",
            report.baseline.median_day_ms, report.candidate.median_day_ms, report.median_speedup
        );
        if let Some(guide) = &report.packing {
            eprintln!("Selected {:?} for {}", guide.selected, guide.system);
        }
        self.diagnostics.record(crate::Data::Comparison, &report)
    }
}
