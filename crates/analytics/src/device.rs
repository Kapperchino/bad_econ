use super::model::{
    Contraction, Diagnostic, Estimate, MAX_DIMENSION, Scale, SolveBudget, SparseMatrix,
    TickEstimate,
};
use super::solver::DeviceSolution;
use super::systems::{
    Contracting, Pivot, Scaling, add_operand, certify, invert, iterate, judge_divisor,
    judge_solution, measure_residual, normalize, rescale, widen,
};
use super::tables::*;
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    gpu::{floats, tensor},
};
use bad_econ_core::{
    play::Play,
    table::Table,
    world::{TableStore, World},
};
use burn_wgpu::CubeTensor;

#[derive(Clone)]
pub struct DeviceVector {
    data: CubeTensor,
    pub(super) length: usize,
}

impl DeviceVector {
    pub fn from_ticks(device: &Device, values: &[u64]) -> Result<Self> {
        (values.len() <= MAX_DIMENSION)
            .then_some(())
            .context("analytical vector exceeds dimension limit")?;
        let estimates = values
            .iter()
            .map(|&value| TickEstimate::new(value).map(|estimate| estimate.0))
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

    fn empty(device: &Device, length: usize) -> Self {
        Self {
            data: floats::empty(device, [2, length]),
            length,
        }
    }

    fn duplicate(&self, device: &Device) -> Self {
        let copied = Self::empty(device, self.length);
        match self.length {
            0 => {}
            _ => tensor::copy(device, &self.data, &copied.data),
        }
        copied
    }

    fn column(&self) -> CubeTensor {
        floats::reshape(&self.data, [2, self.length, 1])
    }

    pub(super) fn table<T: Table>(&self) -> TableStore {
        TableStore::laid_over::<T>(&self.data, self.length)
    }

    pub fn read(&self, device: &Device) -> Result<Vec<Estimate>> {
        let image = ImageMirror::from(self.table::<Image>().download(device)?);
        (0..self.length)
            .map(|row| {
                let low = image.lower(row);
                let high = image.upper(row);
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

    fn rescaled(self, device: &Device, scale: Scale) -> Result<Self> {
        let world = World::holding(device, [self.table::<Image>()]);
        Play::new(&world)
            .tune(Scaling {
                scale: scale.units(),
            })
            .run(rescale);
        world.check()?;
        Ok(self)
    }

    pub fn add(&self, device: &Device, other: &Self) -> Result<Self> {
        (self.length == other.length)
            .then_some(())
            .context("analytical vector dimensions disagree")?;
        let output = self.duplicate(device);
        let world = World::holding(device, [output.table::<Image>(), other.table::<Operand>()]);
        Play::new(&world).run(add_operand);
        world.check()?;
        Ok(output)
    }

    pub fn dot(&self, device: &Device, other: &Self, scale: Scale) -> Result<Self> {
        (self.length == other.length)
            .then_some(())
            .context("dot product requires equal dimensions")?;
        let output = Self::empty(device, 1);
        let row = floats::reshape(&self.data, [2, 1, self.length]);
        floats::matmul(device, &row, &other.column(), &output.column())?;
        output.rescaled(device, scale)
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
        let world = self.against(device, &output);
        Play::new(&world)
            .tune(Pivot::new(reference, scale))
            .run(judge_divisor)
            .run(normalize);
        Ok(match AnalyticStatus::reported(&world)? {
            AnalyticStatus::Available => Diagnostic::Available(output),
            _ => Diagnostic::UnresolvedAccuracy,
        })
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
        let world = self.against(device, &output);
        Play::new(&world)
            .tune(Pivot::new(reference, scale))
            .run(judge_divisor)
            .run(invert);
        Ok(AnalyticStatus::reported(&world)?.diagnostic(output))
    }

    fn against(&self, device: &Device, output: &Self) -> World {
        World::holding(
            device,
            [
                self.table::<Operand>(),
                output.table::<Image>(),
                TableStore::cleared::<Verdict>(device, 1),
            ],
        )
    }
}

pub struct DeviceOperator {
    data: CubeTensor,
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

    fn multiply(&self, device: &Device, vector: &DeviceVector, image: &DeviceVector) -> Result<()> {
        floats::matmul(device, &self.data, &vector.column(), &image.column())
    }

    pub fn apply(&self, device: &Device, vector: &DeviceVector) -> Result<DeviceVector> {
        (self.columns == vector.length)
            .then_some(())
            .context("matrix product dimensions disagree")?;
        let image = DeviceVector::empty(device, self.rows);
        self.multiply(device, vector, &image)?;
        image.rescaled(device, Scale::ONE)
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
        let weights = DeviceVector::from_ticks(device, &certificate.ticks())?;
        let unknown = initial.duplicate(device);
        let image = DeviceVector::empty(device, self.rows);
        let world = World::holding(
            device,
            [
                unknown.table::<Unknown>(),
                image.table::<Image>(),
                rhs.table::<Operand>(),
                certificate.equations(device),
                TableStore::cleared::<Verdict>(device, 1),
            ],
        );
        let play = Play::new(&world).tune(Contracting::new(certificate, budget));
        let iterations = match self.rows {
            0 => 0,
            _ => budget.iterations,
        };
        self.multiply(device, &weights, &image)?;
        play.run(certify);
        (0..iterations).try_for_each(|_| {
            self.multiply(device, &unknown, &image)?;
            play.run(iterate);
            Ok::<_, anyhow::Error>(())
        })?;
        self.multiply(device, &unknown, &image)?;
        play.run(add_operand)
            .run(measure_residual)
            .run(judge_solution)
            .run(widen);
        DeviceSolution::reported(&world, unknown, iterations)
    }
}
