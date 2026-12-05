mod accounts;
mod control;
mod kernels;
mod matrices;
mod request;
mod retained;
pub use retained::*;
mod sensitivity;
mod signed;
mod solver;
mod systems;
mod valuation;
pub use accounts::*;
pub use matrices::*;
pub use request::*;
pub use sensitivity::*;
pub use signed::*;
pub use valuation::*;

use super::{
    Device,
    gpu::tensor,
    reduction,
    storage::layout::MIN_BUFFER_WORDS,
    system::{System, Tiling},
};
use anyhow::{Context, Result};
use burn::tensor::DType;
use burn_wgpu::CubeTensor;
use control::{AnalyticControl, intervals, items, reduced, single};
use cubecl::{prelude::Scalar, std::tensor::TensorHandle};
use cubek::reduce::ReduceOperation;
use kernels::{AnalyticStatus, CertificateWords, FIELD, ITEM, ReciprocalStatus, WORD};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;
use systems::*;

pub const ANALYTICAL_PROFILE: &str = "CubekF32V2";
const MAX_DIMENSION: usize = 65_535;
const MAX_MATRIX_CELLS: usize = 1_048_576;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scale(NonZeroU32);

impl Scale {
    const ONE: Self = Self(NonZeroU32::MIN);

    fn get(self) -> u32 {
        self.0.get()
    }

    fn units(self) -> f32 {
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
    fn scaled(&self, scale: Scale) -> f32 {
        self.numerator as f32 / self.denominator as f32 * scale.units()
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
            && entries.len() <= u32::MAX as usize / kernels::ENTRY_WORDS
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
    fn try_and_then<'a, U>(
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

    fn try_map<U>(&self, convert: impl FnOnce(&T) -> Result<U>) -> Result<Diagnostic<U>> {
        self.try_and_then(|value| convert(value).map(Diagnostic::Available))
    }
}

impl AnalyticStatus {
    fn reported(word: u32) -> Self {
        Self::try_from(word).unwrap_or(Self::Unresolved)
    }

    fn certified<T>(self, value: T) -> Diagnostic<T> {
        match self {
            Self::Available => Diagnostic::Available(value),
            Self::Inadmissible => Diagnostic::Inadmissible,
            _ => Diagnostic::UnresolvedAccuracy,
        }
    }

    fn flagged<T>(self, value: T) -> Diagnostic<T> {
        match self {
            Self::Unflagged => Diagnostic::Available(value),
            Self::Inapplicable => Diagnostic::Inapplicable,
            _ => Diagnostic::UnresolvedAccuracy,
        }
    }
}

impl ReciprocalStatus {
    fn reported(word: u32) -> Self {
        Self::try_from(word).unwrap_or(Self::Unresolved)
    }

    fn diagnostic<T>(self, value: T) -> Diagnostic<T> {
        match self {
            Self::Defined => Diagnostic::Available(value),
            Self::Inapplicable => Diagnostic::Inapplicable,
            Self::Unresolved => Diagnostic::UnresolvedAccuracy,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Interval {
    pub lower: u64,
    pub upper: u64,
}

struct TickEstimate(f32);

impl TickEstimate {
    fn new(value: f32) -> Result<Self> {
        (value.is_finite() && (0.0..u64::MAX as f32).contains(&value))
            .then_some(Self(value))
            .context("analytical estimate is outside the finite tick range")
    }

    fn admit(ticks: u64) -> Result<u64> {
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
    numerator: u32,
    denominator: u32,
    weights: Vec<u32>,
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
    iterations: u32,
    weighted_tolerance: u64,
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

#[derive(Clone)]
pub struct DeviceVector {
    data: CubeTensor,
    length: usize,
}

impl DeviceVector {
    pub fn from_ticks(device: &Device, values: &[u64]) -> Result<Self> {
        (values.len() <= MAX_DIMENSION)
            .then_some(())
            .context("analytical vector exceeds dimension limit")?;
        let estimates = values
            .iter()
            .map(|&value| TickEstimate::new(value as f32).map(|estimate| estimate.0))
            .collect::<Result<Vec<_>>>()?;
        let bounds = [estimates.as_slice(), estimates.as_slice()].concat();
        Ok(Self {
            data: tensor::floats(device, [2, values.len()], &bounds),
            length: values.len(),
        })
    }

    fn basis(device: &Device, length: usize, index: usize, ticks: u64) -> Result<Self> {
        let values = (0..length)
            .map(|position| (position == index).then_some(ticks).unwrap_or(0))
            .collect::<Vec<_>>();
        Self::from_ticks(device, &values)
    }

    fn zeros(device: &Device, length: usize) -> Self {
        Self {
            data: tensor::floats(device, [2, length], &vec![0.0; length * 2]),
            length,
        }
    }

    fn empty(device: &Device, length: usize) -> Self {
        Self {
            data: tensor::empty(device, [2, length]),
            length,
        }
    }

    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn read(&self, device: &Device) -> Result<Vec<Interval>> {
        let bytes = device.client.read_one(self.data.handle.clone())?;
        let values = bytemuck::cast_slice::<u8, f32>(&bytes);
        (0..self.length)
            .map(|index| {
                let lower = values[index];
                let upper = values[self.length + index];
                (lower.is_finite()
                    && upper.is_finite()
                    && lower >= 0.0
                    && lower <= upper
                    && upper < u64::MAX as f32)
                    .then(|| Interval {
                        lower: lower.floor() as u64,
                        upper: upper.ceil() as u64,
                    })
                    .context("analytical result is outside the finite tick range")
            })
            .collect()
    }

    pub fn add(&self, device: &Device, other: &Self) -> Result<Self> {
        (self.length == other.length)
            .then_some(())
            .context("analytical vector dimensions disagree")?;
        let output = Self::empty(device, self.length);
        let control = AnalyticControl::new(device, self.length);
        Addition {
            left: &self.data,
            right: &other.data,
            output: &output.data,
            control: &control,
        }
        .launch(device);
        control.check(device)?;
        Ok(output)
    }

    pub fn dot(&self, device: &Device, other: &Self, scale: u32) -> Result<Self> {
        let scale = Scale::try_from(scale)?;
        (self.length == other.length)
            .then_some(())
            .context("dot product requires equal dimensions")?;
        let output = Self::empty(device, 1);
        let control = AnalyticControl::new(device, 1);
        let left = tensor::reshape(&self.data, [2, 1, self.length]);
        let right = tensor::reshape(&other.data, [2, self.length, 1]);
        let product = tensor::reshape(&output.data, [2, 1, 1]);
        tensor::matmul(device, &left, &right, &product)?;
        VectorRescaling::rescale(device, &output.data, &control, scale.units());
        control.check(device)?;
        Ok(output)
    }

    pub fn normalize(
        &self,
        device: &Device,
        reference: usize,
        scale: u32,
    ) -> Result<Diagnostic<Self>> {
        let scale = Scale::try_from(scale)?;
        (reference < self.length)
            .then_some(())
            .context("normalization requires an existing reference")?;
        let output = Self::empty(device, self.length);
        let control = AnalyticControl::new(device, self.length);
        VectorNormalization::launch_tiled(
            device,
            items(device, self.length).axis(WORD, 1),
            |binder| NormalizationTilesLaunch {
                values: intervals(binder, &self.data, ITEM, self.length),
                output: intervals(binder, &output.data, ITEM, self.length),
                status: control.status(binder),
                overflow: control.overflow(binder, self.length),
                length: self.length as u32,
                reference: reference as u32,
                scale: scale.get(),
            },
        );
        Ok(AnalyticStatus::reported(control.reported(device)?).flagged(output))
    }
}

pub struct DeviceOperator {
    matrix: DeviceMatrix,
    rows: usize,
    columns: usize,
}

impl DeviceOperator {
    pub fn new(device: &Device, matrix: &SparseMatrix) -> Self {
        Self {
            matrix: DeviceMatrix::upload(device, matrix, Scale::ONE),
            rows: matrix.rows,
            columns: matrix.columns,
        }
    }

    pub fn apply(&self, device: &Device, input: &DeviceVector) -> Result<DeviceVector> {
        self.matrix.apply(device, input)
    }

    fn certificate(
        &self,
        device: &Device,
        certificate: &Contraction,
        control: &AnalyticControl,
    ) -> Result<()> {
        let weights = DeviceVector::from_ticks(
            device,
            &certificate
                .weights
                .iter()
                .map(|&value| u64::from(value))
                .collect::<Vec<_>>(),
        )?;
        let product = DeviceVector::empty(device, self.rows);
        tensor::matmul(
            device,
            &self.matrix.data,
            &tensor::reshape(&weights.data, [2, self.columns, 1]),
            &tensor::reshape(&product.data, [2, self.rows, 1]),
        )?;
        VectorRescaling::rescale(device, &product.data, control, self.matrix.scale.units());
        let rows = device.empty((self.rows * CertificateWords::WORDS).max(CertificateWords::WORDS));
        CertificateRows::launch_tiled(
            device,
            items(device, self.rows).axis(FIELD, CertificateWords::WORDS),
            |binder| CertificateRowTilesLaunch {
                product: intervals(binder, &product.data, ITEM, self.rows),
                weights: intervals(binder, &weights.data, ITEM, self.rows),
                flags: binder.bind(&rows, &[ITEM, FIELD], &[self.rows, CertificateWords::WORDS]),
                rows: self.rows as u32,
                numerator: certificate.numerator,
                denominator: certificate.denominator,
            },
        );
        let input = TensorHandle::new_contiguous(
            [self.rows, CertificateWords::WORDS],
            rows.handle.clone(),
            u32::elem_type_native(),
        );
        let flags = reduced(
            device,
            reduction::reduce(
                device,
                &input,
                0,
                ReduceOperation::All,
                u32::elem_type_native(),
            )?,
            DType::U32,
        );
        CertificateStatus::launch_tiled(
            device,
            Tiling::over(ITEM, 1, 1).axis(WORD, CertificateWords::WORDS),
            |binder| CertificateStatusTilesLaunch {
                flags: binder.bind(&flags, &[WORD], &[CertificateWords::WORDS]),
                status: control.status(binder),
            },
        );
        Ok(())
    }

    pub fn step(
        &self,
        device: &Device,
        rhs: &DeviceVector,
        previous: &DeviceVector,
    ) -> Result<DeviceVector> {
        self.apply(device, previous)?.add(device, rhs)
    }

    pub fn solve(
        &self,
        device: &Device,
        rhs: &DeviceVector,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<DeviceSolution> {
        let initial = DeviceVector::zeros(device, self.rows);
        self.solve_from(device, rhs, &initial, certificate, budget)
    }

    pub fn solve_from(
        &self,
        device: &Device,
        rhs: &DeviceVector,
        initial: &DeviceVector,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<DeviceSolution> {
        let admitted = self.rows == self.columns
            && rhs.length == self.rows
            && initial.length == self.rows
            && certificate.weights.len() == self.rows;
        admitted
            .then_some(())
            .context("analytical solve dimensions are invalid")?;
        let weights = device.tensor(&minimum_buffer(certificate.weights.clone()));
        let control = AnalyticControl::new(device, self.rows);
        self.certificate(device, certificate, &control)?;
        let mut buffers = solver::IterationBuffers::new(device, initial);
        let iterations = match self.rows {
            0 => 0,
            _ => budget.iterations,
        };
        (0..iterations).try_for_each(|_| {
            buffers.step(device, self, rhs, &control)?;
            buffers.advance();
            Ok::<_, anyhow::Error>(())
        })?;
        buffers.step(device, self, rhs, &control)?;
        let residuals = tensor::empty(device, [self.rows]);
        SolutionResidual::launch_tiled(
            device,
            items(device, self.rows).axis(WORD, self.rows),
            |binder| ResidualTilesLaunch {
                product: intervals(binder, &buffers.next, ITEM, self.rows),
                estimate: intervals(binder, &buffers.current, ITEM, self.rows),
                weights: binder.bind(&weights, &[WORD], &[self.rows]),
                residuals: binder.bind_as::<f32>(&residuals, &[ITEM], &[self.rows]),
                rows: self.rows as u32,
            },
        );
        let residuals =
            TensorHandle::new_contiguous([self.rows], residuals.handle, f32::elem_type_native());
        let norm = reduced(
            device,
            reduction::reduce(
                device,
                &residuals,
                0,
                ReduceOperation::Max,
                f32::elem_type_native(),
            )?,
            DType::F32,
        );
        let error = tensor::empty(device, [1]);
        SolutionError::launch_tiled(device, single().axis(WORD, 1), |binder| {
            SolutionErrorTilesLaunch {
                norm: binder.bind_as::<f32>(&norm, &[WORD], &[1]),
                error: binder.bind_as::<f32>(&error, &[ITEM], &[1]),
                status: control.status(binder),
                overflow: control.overflow(binder, 1),
                numerator: certificate.numerator,
                denominator: certificate.denominator,
                tolerance: budget.weighted_tolerance as f32,
            }
        });
        let output = DeviceVector::empty(device, self.rows);
        SolutionBounds::launch_tiled(
            device,
            items(device, self.rows).axis(WORD, self.rows),
            |binder| SolutionBoundsTilesLaunch {
                estimate: intervals(binder, &buffers.current, ITEM, self.rows),
                weights: binder.bind(&weights, &[WORD], &[self.rows]),
                error: binder.bind_as::<f32>(&error, &[WORD], &[1]),
                output: intervals(binder, &output.data, ITEM, self.rows),
                status: control.status(binder),
                overflow: control.overflow(binder, self.rows),
                rows: self.rows as u32,
            },
        );
        control.check(device)?;
        Ok(DeviceSolution {
            values: output,
            control,
            error,
            iterations,
        })
    }
}

pub struct DeviceSolution {
    values: DeviceVector,
    control: AnalyticControl,
    error: CubeTensor,
    iterations: u32,
}

impl DeviceSolution {
    pub fn values(&self, device: &Device) -> Result<Diagnostic<&DeviceVector>> {
        Ok(AnalyticStatus::reported(self.control.reported(device)?).certified(&self.values))
    }

    pub fn read(&self, device: &Device) -> Result<Diagnostic<ApproximateValues>> {
        self.values(device)?.try_map(|values| {
            Ok(ApproximateValues {
                values: values.read(device)?,
                weighted_error: f32::from_bits(device.read(&self.error)?[0]).ceil() as u64,
                iterations: self.iterations,
                profile: ANALYTICAL_PROFILE,
            })
        })
    }
}

fn minimum_buffer(mut words: Vec<u32>) -> Vec<u32> {
    words.resize(words.len().max(MIN_BUFFER_WORDS), 0);
    words
}
