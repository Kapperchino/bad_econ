use super::ANALYTICAL_PROFILE;
use super::control::{AnalyticControl, intervals, items, reduced, single};
use super::kernels::CertificateWords;
use super::model::{
    ApproximateValues, Contraction, Diagnostic, Estimate, MAX_DIMENSION, Scale, SolveBudget,
    SparseMatrix, TickEstimate,
};
use super::solver::IterationBuffers;
use super::systems::{
    CertificateRowTiles, CertificateStatusTiles, NormalizationTiles, ReciprocalTiles,
    ResidualTiles, SolutionBoundsTiles, SolutionErrorTiles,
};
use super::systems::{
    CertificateRowTilesLaunch, CertificateStatusTilesLaunch, NormalizationTilesLaunch,
    ReciprocalTilesLaunch, ResidualTilesLaunch, SolutionBoundsTilesLaunch,
    SolutionErrorTilesLaunch, bound_solution, certify_rows, certify_status, invert_reference,
    launch_addition, launch_rescaling, measure_error, measure_residual, normalize_vector,
};
use anyhow::{Context, Result};
use bad_econ_compute::system::{CELL, FIELD, ITEM, WORD};
pub use bad_econ_compute::{
    Device, gpu::floats, parallel::reduction, storage::layout::MIN_BUFFER_WORDS, system::Tiling,
};
use bad_econ_core::system::dispatch;
use burn::tensor::DType;
use burn_wgpu::CubeTensor;
use cubecl::{prelude::Scalar, std::tensor::TensorHandle};
use cubek::reduce::ReduceOperation;

#[derive(Clone)]
pub struct DeviceVector {
    pub(super) data: CubeTensor,
    pub(super) length: usize,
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
            data: floats::upload(device, [2, values.len()], &bounds),
            length: values.len(),
        })
    }

    pub(super) fn basis(device: &Device, length: usize, index: usize, ticks: u64) -> Result<Self> {
        let mut values = vec![0; length];
        if let Some(value) = values.get_mut(index) {
            *value = ticks;
        }
        Self::from_ticks(device, &values)
    }

    fn zeros(device: &Device, length: usize) -> Self {
        Self {
            data: floats::upload(device, [2, length], &vec![0.0; length * 2]),
            length,
        }
    }

    pub(super) fn empty(device: &Device, length: usize) -> Self {
        Self {
            data: floats::empty(device, [2, length]),
            length,
        }
    }

    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn read(&self, device: &Device) -> Result<Vec<Estimate>> {
        let bytes = device.client.read_one(self.data.handle.clone())?;
        let values = bytemuck::cast_slice::<u8, f32>(&bytes);
        (0..self.length)
            .map(|index| {
                let low = values[index];
                let high = values[self.length + index];
                (low.is_finite()
                    && high.is_finite()
                    && low >= 0.0
                    && low <= high
                    && high < u64::MAX as f32)
                    .then(|| Estimate {
                        low: low.floor() as u64,
                        high: high.ceil() as u64,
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
        launch_addition(device, &self.data, &other.data, &output.data, &control);
        control.check(device)?;
        Ok(output)
    }

    pub fn dot(&self, device: &Device, other: &Self, scale: Scale) -> Result<Self> {
        (self.length == other.length)
            .then_some(())
            .context("dot product requires equal dimensions")?;
        let output = Self::empty(device, 1);
        let control = AnalyticControl::new(device, 1);
        let left = floats::reshape(&self.data, [2, 1, self.length]);
        let right = floats::reshape(&other.data, [2, self.length, 1]);
        let product = floats::reshape(&output.data, [2, 1, 1]);
        floats::matmul(device, &left, &right, &product)?;
        launch_rescaling(device, &output.data, &control, scale.units());
        control.check(device)?;
        Ok(output)
    }

    pub fn normalize(
        &self,
        device: &Device,
        reference: usize,
        scale: Scale,
    ) -> Result<Diagnostic<Self>> {
        (reference < self.length)
            .then_some(())
            .context("normalization requires an existing reference")?;
        let output = Self::empty(device, self.length);
        let control = AnalyticControl::new(device, self.length);
        dispatch::<_, NormalizationTiles>(
            device,
            normalize_vector,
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
        Ok(control.reported(device)?.diagnostic(output))
    }

    pub fn reciprocal_reference(
        &self,
        device: &Device,
        reference: usize,
        scale: Scale,
    ) -> Result<Diagnostic<Self>> {
        (reference < self.length)
            .then_some(())
            .context("reciprocal reference requires an existing index")?;
        let output = Self::empty(device, 1);
        let control = AnalyticControl::new(device, 1);
        dispatch::<_, ReciprocalTiles>(
            device,
            invert_reference,
            single().axis(CELL, self.length).axis(WORD, 1),
            |binder| ReciprocalTilesLaunch {
                values: intervals(binder, &self.data, CELL, self.length),
                output: intervals(binder, &output.data, ITEM, 1),
                status: control.status(binder),
                overflow: control.overflow(binder, 1),
                reference: reference as u32,
                scale: scale.get(),
            },
        );
        Ok(control.reported(device)?.diagnostic(output))
    }
}

pub struct DeviceOperator {
    pub(super) data: CubeTensor,
    pub(super) rows: usize,
    columns: usize,
}

impl DeviceOperator {
    pub fn new(device: &Device, matrix: &SparseMatrix) -> Self {
        let rows = matrix.rows();
        let columns = matrix.columns();
        let cells = rows * columns;
        let bounds = matrix
            .entries()
            .iter()
            .fold(vec![0.0; cells * 2], |mut bounds, entry| {
                let index = entry.row * columns + entry.column;
                let value = entry.value();
                bounds[index] = value;
                bounds[cells + index] = value;
                bounds
            });
        Self {
            data: floats::upload(device, [2, rows, columns], &bounds),
            rows,
            columns,
        }
    }

    pub fn apply(&self, device: &Device, vector: &DeviceVector) -> Result<DeviceVector> {
        (self.columns == vector.length)
            .then_some(())
            .context("matrix product dimensions disagree")?;
        let output = DeviceVector {
            data: floats::empty(device, [2, self.rows, 1]),
            length: self.rows,
        };
        let control = AnalyticControl::new(device, self.rows);
        let right = floats::reshape(&vector.data, [2, vector.length, 1]);
        floats::matmul(device, &self.data, &right, &output.data)?;
        launch_rescaling(device, &output.data, &control, Scale::ONE.units());
        control.check(device)?;
        Ok(output)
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
        floats::matmul(
            device,
            &self.data,
            &floats::reshape(&weights.data, [2, self.columns, 1]),
            &floats::reshape(&product.data, [2, self.rows, 1]),
        )?;
        launch_rescaling(device, &product.data, control, Scale::ONE.units());
        let rows = device.empty((self.rows * CertificateWords::WORDS).max(CertificateWords::WORDS));
        dispatch::<_, CertificateRowTiles>(
            device,
            certify_rows,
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
                reduction::Reduced::U32,
            )?,
            DType::U32,
        );
        dispatch::<_, CertificateStatusTiles>(
            device,
            certify_status,
            Tiling::over(ITEM, 1, 1).axis(WORD, CertificateWords::WORDS),
            |binder| CertificateStatusTilesLaunch {
                flags: binder.bind(&flags, &[WORD], &[CertificateWords::WORDS]),
                status: control.status(binder),
            },
        );
        Ok(())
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
        let mut buffers = IterationBuffers::new(device, initial);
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
        let residuals = floats::empty(device, [self.rows]);
        dispatch::<_, ResidualTiles>(
            device,
            measure_residual,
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
                reduction::Reduced::F32,
            )?,
            DType::F32,
        );
        let error = floats::empty(device, [1]);
        dispatch::<_, SolutionErrorTiles>(
            device,
            measure_error,
            single().axis(WORD, 1),
            |binder| SolutionErrorTilesLaunch {
                norm: binder.bind_as::<f32>(&norm, &[WORD], &[1]),
                error: binder.bind_as::<f32>(&error, &[ITEM], &[1]),
                status: control.status(binder),
                overflow: control.overflow(binder, 1),
                numerator: certificate.numerator,
                denominator: certificate.denominator,
                tolerance: budget.weighted_tolerance as f32,
            },
        );
        let output = DeviceVector::empty(device, self.rows);
        dispatch::<_, SolutionBoundsTiles>(
            device,
            bound_solution,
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
        Ok(self.control.reported(device)?.diagnostic(&self.values))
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
