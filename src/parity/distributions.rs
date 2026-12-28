use bad_econ_domain::{Good, GroupTarget, ObservationSnapshot};
use serde::{Deserialize, Serialize};
use std::fmt::{self, Display, Formatter};

pub struct Production {
    pub mix: f64,
    pub volume: f64,
    pub by_good: [f64; Good::COUNT],
}

impl Production {
    pub fn compare(actual: &[f64; Good::COUNT], expected: &[f64; Good::COUNT]) -> Self {
        let output = actual.iter().sum::<f64>();
        let reference = expected.iter().sum::<f64>();
        let mix = match (output, reference) {
            (0.0, 0.0) => 0.0,
            (0.0, _) | (_, 0.0) => 1.0,
            _ => {
                actual
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a / output - b / reference).abs())
                    .sum::<f64>()
                    / 2.0
            }
        };
        let by_good = std::array::from_fn(|i| match reference {
            0.0 => actual[i] / output.max(f64::MIN_POSITIVE),
            _ => (actual[i] - expected[i]).abs() / reference,
        });
        Self {
            mix,
            volume: by_good.iter().sum(),
            by_good,
        }
    }
}

pub fn cdf_gap(actual: &[f64; 64], expected: &[f64; 64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

pub(super) struct Distribution {
    closing_rows: Option<u64>,
    savings: [u64; 64],
    opening: [u64; Good::COUNT],
    output: [f64; Good::COUNT],
}

impl Distribution {
    pub(super) fn new() -> Self {
        Self {
            closing_rows: None,
            savings: [0; 64],
            opening: [0; Good::COUNT],
            output: [0.0; Good::COUNT],
        }
    }

    pub(super) fn observe(&mut self, snapshot: &ObservationSnapshot, day: u32, before: u32) {
        self.closing_rows = Some(snapshot.households);
        match day.cmp(&before) {
            std::cmp::Ordering::Less => (),
            std::cmp::Ordering::Equal => {
                self.opening = Good::ALL.map(|good| snapshot.produced[good])
            }
            std::cmp::Ordering::Greater => {
                self.savings
                    .iter_mut()
                    .zip(&snapshot.wealth_bins)
                    .for_each(|(total, count)| *total += count);
                self.output = Good::ALL
                    .map(|good| (snapshot.produced[good] - self.opening[good.index()]) as f64);
            }
        }
    }

    fn cumulative(&self) -> [f64; 64] {
        let people = self.savings.iter().sum::<u64>().max(1) as f64;
        let mut count = 0;
        self.savings.map(|n| {
            count += n;
            count as f64 / people
        })
    }

    pub(super) fn compare(&self, reference: &Self, groups: GroupTarget, seed: u64) -> Differences {
        let production = Production::compare(&self.output, &reference.output);
        Differences {
            groups,
            seed,
            closing_rows: self.closing_rows,
            savings: cdf_gap(&self.cumulative(), &reference.cumulative()),
            production_mix: production.mix,
            production_volume: production.volume,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Differences {
    pub(super) groups: GroupTarget,
    pub(super) seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) closing_rows: Option<u64>,
    savings: f64,
    production_mix: f64,
    production_volume: f64,
}

impl Differences {
    pub(super) fn maximum(&self) -> f64 {
        100.0
            * self
                .savings
                .max(self.production_mix)
                .max(self.production_volume)
    }
}

impl Display for Differences {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:>18}  seed {:>5}",
            super::label(self.groups),
            self.seed
        )?;
        if let Some(rows) = self.closing_rows {
            write!(f, "   final rows {rows:>9}")?;
        }
        write!(
            f,
            "   savings {:6.2}%   production mix {:6.2}%   volume {:6.2}%",
            self.savings * 100.0,
            self.production_mix * 100.0,
            self.production_volume * 100.0
        )
    }
}
