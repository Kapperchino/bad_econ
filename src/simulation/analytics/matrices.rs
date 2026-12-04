use super::*;

#[derive(Clone)]
pub struct DeviceMatrix {
    pub(super) data: CubeTensor,
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) scale: Scale,
}

#[derive(Clone)]
pub struct Square<T>(T);

impl TryFrom<DeviceMatrix> for Square<DeviceMatrix> {
    type Error = anyhow::Error;

    fn try_from(matrix: DeviceMatrix) -> Result<Self> {
        match matrix.rows == matrix.columns {
            true => Ok(Self(matrix)),
            false => Err(anyhow!("analytical matrix must be square")),
        }
    }
}

impl<T> Square<T> {
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> std::ops::Deref for Square<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct UnitFactor {
    numerator: u32,
    denominator: u32,
}

impl UnitFactor {
    pub fn new(numerator: u32, denominator: u32) -> Result<Self> {
        match numerator > 0 && denominator > 0 {
            true => Ok(Self {
                numerator,
                denominator,
            }),
            false => Err(anyhow!(
                "unit factors require positive numerator and denominator"
            )),
        }
    }
}

impl DeviceMatrix {
    pub(super) fn empty(
        device: &Device,
        rows: usize,
        columns: usize,
        scale: Scale,
    ) -> Result<Self> {
        let cells = rows
            .checked_mul(columns)
            .context("analytical matrix size overflow")?;
        match cells <= MAX_MATRIX_CELLS && rows <= MAX_DIMENSION && columns <= MAX_DIMENSION {
            true => Ok(Self {
                data: tensor::empty(device, [2, rows, columns]),
                rows,
                columns,
                scale,
            }),
            false => Err(anyhow!("interval matrix exceeds its capacity")),
        }
    }

    pub fn new(device: &Device, matrix: &SparseMatrix, scale: u32) -> Result<Self> {
        Self::scaled(device, matrix, Scale::try_from(scale)?)
    }

    pub(super) fn scaled(device: &Device, matrix: &SparseMatrix, scale: Scale) -> Result<Self> {
        let estimates = matrix
            .entries
            .iter()
            .map(|entry| TickEstimate::new(entry.scaled(scale)).map(|estimate| estimate.0))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::from_values(device, matrix, scale, estimates))
    }

    pub(super) fn upload(device: &Device, matrix: &SparseMatrix, scale: Scale) -> Self {
        let values = matrix.entries.iter().map(|entry| entry.scaled(scale));
        Self::from_values(device, matrix, scale, values)
    }

    fn from_values(
        device: &Device,
        matrix: &SparseMatrix,
        scale: Scale,
        values: impl IntoIterator<Item = f32>,
    ) -> Self {
        let cells = matrix.rows * matrix.columns;
        let bounds = matrix.entries.iter().zip(values).fold(
            vec![0.0; cells * 2],
            |mut bounds, (entry, value)| {
                let index = entry.row * matrix.columns + entry.column;
                bounds[index] = value;
                bounds[cells + index] = value;
                bounds
            },
        );
        Self {
            data: tensor::floats(device, [2, matrix.rows, matrix.columns], &bounds),
            rows: matrix.rows,
            columns: matrix.columns,
            scale,
        }
    }

    pub(super) fn flattened(&self) -> DeviceVector {
        DeviceVector {
            data: self.data.clone(),
            length: self.rows * self.columns,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn scale(&self) -> u32 {
        self.scale.get()
    }

    pub fn read(&self, device: &Device) -> Result<Vec<Interval>> {
        self.flattened().read(device)
    }

    pub fn apply(&self, device: &Device, vector: &DeviceVector) -> Result<DeviceVector> {
        let right = Self {
            data: vector.data.clone(),
            rows: vector.length,
            columns: 1,
            scale: self.scale,
        };
        let product = self.product(device, &right)?;
        Ok(DeviceVector {
            data: product.data,
            length: product.rows,
        })
    }

    pub fn product(&self, device: &Device, right: &Self) -> Result<Self> {
        match self.columns == right.rows && self.scale == right.scale {
            false => Err(anyhow!("matrix product dimensions or scales disagree")),
            true => {
                let output = Self::empty(device, self.rows, right.columns, self.scale)?;
                let control = ControlBuffer::new(device);
                let left = tensor::reshape(&self.data, [2, self.rows, self.columns]);
                let right = tensor::reshape(&right.data, [2, right.rows, right.columns]);
                tensor::matmul(device, &left, &right, &output.data)?;
                VectorRescaling::launch_vectorized(
                    device,
                    &output.data,
                    control.tensor(),
                    self.scale.units(),
                );
                control.check(device)?;
                Ok(output)
            }
        }
    }

    pub fn add(&self, device: &Device, right: &Self) -> Result<Self> {
        match self.rows == right.rows && self.columns == right.columns && self.scale == right.scale
        {
            false => Err(anyhow!("matrix sum dimensions or scales disagree")),
            true => {
                let left = self.flattened();
                let right = right.flattened();
                Ok(Self {
                    data: left.add(device, &right)?.data,
                    rows: self.rows,
                    columns: self.columns,
                    scale: self.scale,
                })
            }
        }
    }

    pub fn transpose(&self, device: &Device) -> Result<Self> {
        let output = Self::empty(device, self.columns, self.rows, self.scale)?;
        if self.rows * self.columns > 0 {
            let input = TensorHandle::new(
                self.data.handle.clone(),
                [2, self.columns, self.rows],
                [self.rows * self.columns, 1, self.columns],
                f32::elem_type_native(),
            );
            cubecl::std::tensor::copy_into(
                &device.client,
                input.binding(),
                output.data.clone().binding(),
                f32::elem_type_native(),
            );
        }
        Ok(output)
    }

    pub fn scale_units(
        &self,
        device: &Device,
        rows: &[UnitFactor],
        columns: &[UnitFactor],
    ) -> Result<Self> {
        match rows.len() == self.rows && columns.len() == self.columns {
            false => Err(anyhow!("unit factors do not match matrix dimensions")),
            true => {
                let encode = |factors: &[UnitFactor]| {
                    minimum_buffer(
                        factors
                            .iter()
                            .flat_map(|factor| [factor.numerator, factor.denominator])
                            .collect(),
                    )
                };
                let row_factors = device.tensor(&encode(rows));
                let column_factors = device.tensor(&encode(columns));
                let output = Self::empty(device, self.rows, self.columns, self.scale)?;
                let control = ControlBuffer::new(device);
                MatrixUnits::launch_elements(
                    device,
                    self.rows * self.columns,
                    MatrixUnitsInputLaunch {
                        input: self.data.buffer_arg(),
                        row_factors: row_factors.buffer_arg(),
                        column_factors: column_factors.buffer_arg(),
                        output: output.data.buffer_arg(),
                        control: control.tensor().buffer_arg(),
                        rows: self.rows as u32,
                        columns: self.columns as u32,
                    },
                );
                control.check(device)?;
                Ok(output)
            }
        }
    }
}

impl DeviceOperator {
    pub fn inverse(
        &self,
        device: &Device,
        scale: u32,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<Diagnostic<Square<DeviceMatrix>>> {
        match self.rows == self.columns
            && certificate.weights.len() == self.rows
            && budget.iterations <= 100_000
        {
            true => Ok(()),
            false => Err(anyhow!(
                "analytical inverse dimensions or iteration budget are invalid"
            )),
        }?;
        let output = DeviceMatrix::empty(device, self.rows, self.columns, Scale::try_from(scale)?)?;
        let result = (0..self.columns).try_fold(Diagnostic::Available(()), |result, column| {
            let solution = self.solve(
                device,
                &DeviceVector::basis(device, self.rows, column, u64::from(scale))?,
                certificate,
                budget,
            )?;
            Ok::<_, anyhow::Error>(match solution.values(device)? {
                Diagnostic::Available(values) => {
                    MatrixColumn::launch_elements(
                        device,
                        self.rows,
                        MatrixColumnInputLaunch {
                            input: values.data.buffer_arg(),
                            output: output.data.buffer_arg(),
                            rows: self.rows as u32,
                            columns: self.columns as u32,
                            column: column as u32,
                        },
                    );
                    result
                }
                Diagnostic::Inadmissible => Diagnostic::Inadmissible,
                _ => Diagnostic::UnresolvedAccuracy,
            })
        })?;
        Ok(match result {
            Diagnostic::Available(()) => Diagnostic::Available(Square(output)),
            Diagnostic::Inadmissible => Diagnostic::Inadmissible,
            _ => Diagnostic::UnresolvedAccuracy,
        })
    }
}

pub struct BoundaryBlocks<'a> {
    pub retained_goods: &'a DeviceMatrix,
    pub retained_from_outside: &'a DeviceMatrix,
    pub outside_from_retained: &'a DeviceMatrix,
    pub outside_inverse: &'a DeviceMatrix,
    pub retained_labor: &'a DeviceMatrix,
    pub outside_labor: &'a DeviceMatrix,
    pub retained_reproduction: &'a DeviceMatrix,
    pub outside_reproduction: &'a DeviceMatrix,
    pub training: &'a DeviceMatrix,
}

pub struct BoundaryReduction {
    pub goods: DeviceMatrix,
    pub labor: DeviceMatrix,
    pub reproduction: DeviceMatrix,
    pub training: DeviceMatrix,
}

impl BoundaryReduction {
    pub fn new(device: &Device, blocks: BoundaryBlocks<'_>) -> Result<Self> {
        let outside_goods = blocks
            .outside_inverse
            .product(device, blocks.outside_from_retained)?;
        let outside_reproduction = blocks
            .outside_inverse
            .product(device, blocks.outside_reproduction)?;
        Ok(Self {
            goods: blocks.retained_goods.add(
                device,
                &blocks
                    .retained_from_outside
                    .product(device, &outside_goods)?,
            )?,
            labor: blocks.retained_labor.add(
                device,
                &blocks.outside_labor.product(device, &outside_goods)?,
            )?,
            reproduction: blocks.retained_reproduction.add(
                device,
                &blocks
                    .retained_from_outside
                    .product(device, &outside_reproduction)?,
            )?,
            training: blocks.training.add(
                device,
                &blocks
                    .outside_labor
                    .product(device, &outside_reproduction)?,
            )?,
        })
    }
}

pub struct InventoryFlows<'a> {
    pub opening: &'a DeviceVector,
    pub closing: &'a DeviceVector,
    pub production: &'a DeviceVector,
    pub final_demand: &'a DeviceVector,
    pub research_inputs: &'a DeviceVector,
    pub direct_research_hours: &'a DeviceVector,
}

pub struct InventoryAccount {
    pub physical_residual: DeviceSignedVector,
    pub actual_hours: DeviceVector,
    pub reconciled_hours: DeviceSignedVector,
}

impl InventoryAccount {
    pub fn new(
        device: &Device,
        goods: &DeviceOperator,
        direct_labor: &DeviceOperator,
        labor_requirements: &DeviceMatrix,
        flows: InventoryFlows<'_>,
    ) -> Result<Self> {
        let material_uses = goods
            .apply(device, flows.production)?
            .add(device, flows.final_demand)?
            .add(device, flows.research_inputs)?
            .add(device, flows.closing)?;
        let sources = flows.opening.add(device, flows.production)?;
        let requirement = flows
            .final_demand
            .add(device, flows.research_inputs)?
            .add(device, flows.closing)?;
        Ok(Self {
            physical_residual: DeviceSignedVector::difference(sources, material_uses)?,
            actual_hours: direct_labor
                .apply(device, flows.production)?
                .add(device, flows.direct_research_hours)?,
            reconciled_hours: DeviceSignedVector::difference(
                labor_requirements
                    .apply(device, &requirement)?
                    .add(device, flows.direct_research_hours)?,
                labor_requirements.apply(device, flows.opening)?,
            )?,
        })
    }
}
