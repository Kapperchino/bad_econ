use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;

pub(super) const MAX_DIMENSION: usize = 65_535;
const MAX_MATRIX_CELLS: usize = 1_048_576;
const ENTRY_WORDS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Scale(NonZeroU32);

impl Scale {
    pub(super) const ONE: Self = Self(NonZeroU32::MIN);

    pub fn get(self) -> u32 {
        self.0.get()
    }

    pub(super) fn units(self) -> f32 {
        self.get() as f32
    }
}

impl TryFrom<u32> for Scale {
    type Error = anyhow::Error;

    fn try_from(scale: u32) -> Result<Self> {
        NonZeroU32::new(scale)
            .map(Self)
            .context("analytical scale must be positive")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coefficient {
    pub row: usize,
    pub column: usize,
    pub numerator: u32,
    pub denominator: u32,
}

impl Coefficient {
    pub(super) fn value(&self) -> f32 {
        self.numerator as f32 / self.denominator as f32
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "MatrixDefinition", rename(serialize = "MatrixDefinition"))]
pub struct SparseMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<Coefficient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixDefinition {
    rows: usize,
    columns: usize,
    entries: Vec<Coefficient>,
}

impl TryFrom<MatrixDefinition> for SparseMatrix {
    type Error = anyhow::Error;
    fn try_from(value: MatrixDefinition) -> Result<Self> {
        Self::new(value.rows, value.columns, value.entries)
    }
}

impl SparseMatrix {
    pub fn new(rows: usize, columns: usize, mut entries: Vec<Coefficient>) -> Result<Self> {
        let admitted = rows <= MAX_DIMENSION
            && columns <= MAX_DIMENSION
            && rows.saturating_mul(columns) <= MAX_MATRIX_CELLS
            && entries.len() <= u32::MAX as usize / ENTRY_WORDS
            && entries
                .iter()
                .all(|entry| entry.row < rows && entry.column < columns && entry.denominator > 0);
        admitted
            .then_some(())
            .context("invalid sparse matrix shape, coordinate, denominator, or capacity")?;
        entries.sort_by_key(|entry| (entry.row, entry.column));
        entries
            .windows(2)
            .all(|pair| (pair[0].row, pair[0].column) != (pair[1].row, pair[1].column))
            .then_some(Self {
                rows,
                columns,
                entries,
            })
            .context("sparse matrix has duplicate coordinates")
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn entries(&self) -> &[Coefficient] {
        &self.entries
    }

    pub fn transpose(&self) -> Self {
        let mut entries = self
            .entries
            .iter()
            .map(|entry| Coefficient {
                row: entry.column,
                column: entry.row,
                ..*entry
            })
            .collect::<Vec<_>>();
        entries.sort_by_key(|entry| (entry.row, entry.column));
        Self {
            rows: self.columns,
            columns: self.rows,
            entries,
        }
    }

    pub fn coupled(
        goods: &Self,
        labor: &Self,
        reproduction: &Self,
        training: &Self,
    ) -> Result<Self> {
        let n = goods.rows;
        let m = labor.rows;
        let shapes = goods.columns == n
            && labor.columns == n
            && reproduction.rows == n
            && reproduction.columns == m
            && training.rows == m
            && training.columns == m;
        shapes
            .then_some(())
            .context("coupled account block dimensions disagree")?;
        let entries = goods
            .entries
            .iter()
            .map(|entry| Coefficient {
                row: entry.column,
                column: entry.row,
                ..*entry
            })
            .chain(labor.entries.iter().map(|entry| Coefficient {
                row: entry.column,
                column: n + entry.row,
                ..*entry
            }))
            .chain(reproduction.entries.iter().map(|entry| Coefficient {
                row: n + entry.column,
                column: entry.row,
                ..*entry
            }))
            .chain(training.entries.iter().map(|entry| Coefficient {
                row: n + entry.column,
                column: n + entry.row,
                ..*entry
            }))
            .collect();
        Self::new(n + m, n + m, entries)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextVersion {
    pub techniques: u64,
    pub units: u64,
    pub classification: u64,
    pub access: u64,
    pub reproduction: u64,
    pub occupations: u64,
    pub reference_occupation: u64,
    pub research_catalogue: u64,
    pub capability_graph: u64,
    pub numerical_profile: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum Diagnostic<T> {
    Available(T),
    MissingData,
    Inapplicable,
    Inadmissible,
    UnresolvedAccuracy,
}

impl<T> Diagnostic<T> {
    pub(super) fn map<U>(self, convert: impl FnOnce(T) -> U) -> Diagnostic<U> {
        match self {
            Self::Available(value) => Diagnostic::Available(convert(value)),
            Self::MissingData => Diagnostic::MissingData,
            Self::Inapplicable => Diagnostic::Inapplicable,
            Self::Inadmissible => Diagnostic::Inadmissible,
            Self::UnresolvedAccuracy => Diagnostic::UnresolvedAccuracy,
        }
    }

    pub(super) fn try_and_then<'a, U>(
        &'a self,
        convert: impl FnOnce(&'a T) -> Result<Diagnostic<U>>,
    ) -> Result<Diagnostic<U>> {
        match self {
            Self::Available(value) => convert(value),
            Self::MissingData => Ok(Diagnostic::MissingData),
            Self::Inapplicable => Ok(Diagnostic::Inapplicable),
            Self::Inadmissible => Ok(Diagnostic::Inadmissible),
            Self::UnresolvedAccuracy => Ok(Diagnostic::UnresolvedAccuracy),
        }
    }

    pub(super) fn try_map<U>(
        &self,
        convert: impl FnOnce(&T) -> Result<U>,
    ) -> Result<Diagnostic<U>> {
        self.try_and_then(|value| convert(value).map(Diagnostic::Available))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Interval {
    pub lower: u64,
    pub upper: u64,
}

pub(super) struct TickEstimate(pub(super) f32);

impl TickEstimate {
    pub(super) fn new(value: f32) -> Result<Self> {
        (value.is_finite() && (0.0..u64::MAX as f32).contains(&value))
            .then_some(Self(value))
            .context("analytical estimate is outside the finite tick range")
    }

    pub(super) fn admit(ticks: u64) -> Result<u64> {
        Self::new(ticks as f32).map(|_| ticks)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ApproximateValues {
    pub values: Vec<Interval>,
    pub weighted_error: u64,
    pub iterations: u32,
    pub profile: &'static str,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(
    try_from = "ContractionDefinition",
    rename(serialize = "ContractionDefinition")
)]
pub struct Contraction {
    pub(super) numerator: u32,
    pub(super) denominator: u32,
    pub(super) weights: Vec<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractionDefinition {
    numerator: u32,
    denominator: u32,
    weights: Vec<u32>,
}
impl TryFrom<ContractionDefinition> for Contraction {
    type Error = anyhow::Error;
    fn try_from(value: ContractionDefinition) -> Result<Self> {
        Self::new(value.numerator, value.denominator, value.weights)
    }
}

impl Contraction {
    pub fn new(numerator: u32, denominator: u32, weights: Vec<u32>) -> Result<Self> {
        (numerator < denominator && weights.iter().all(|&weight| weight > 0))
            .then_some(Self {
                numerator,
                denominator,
                weights,
            })
            .context("contraction requires positive weights and 0 <= numerator < denominator")
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(try_from = "BudgetDefinition")]
pub struct SolveBudget {
    pub(super) iterations: u32,
    pub(super) weighted_tolerance: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BudgetDefinition {
    iterations: u32,
    weighted_tolerance: u64,
}
impl TryFrom<BudgetDefinition> for SolveBudget {
    type Error = anyhow::Error;
    fn try_from(value: BudgetDefinition) -> Result<Self> {
        Self::new(value.iterations, value.weighted_tolerance)
    }
}

impl SolveBudget {
    const MAX_ITERATIONS: u32 = 100_000;

    pub fn new(iterations: u32, weighted_tolerance: u64) -> Result<Self> {
        (iterations <= Self::MAX_ITERATIONS)
            .then_some(Self {
                iterations,
                weighted_tolerance,
            })
            .with_context(|| {
                format!(
                    "analytical iteration budget exceeds {}",
                    Self::MAX_ITERATIONS
                )
            })
    }

    pub fn iterations(self) -> u32 {
        self.iterations
    }
}
