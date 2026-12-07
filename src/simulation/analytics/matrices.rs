use super::*;

pub(super) struct DeviceMatrix {
    pub(super) data: CubeTensor,
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) scale: Scale,
}

impl DeviceMatrix {
    fn empty(device: &Device, rows: usize, columns: usize, scale: Scale) -> Result<Self> {
        let cells = rows
            .checked_mul(columns)
            .context("analytical matrix size overflow")?;
        (cells <= MAX_MATRIX_CELLS && rows <= MAX_DIMENSION && columns <= MAX_DIMENSION)
            .then(|| Self {
                data: floats::empty(device, [2, rows, columns]),
                rows,
                columns,
                scale,
            })
            .context("interval matrix exceeds its capacity")
    }

    pub(super) fn upload(device: &Device, matrix: &SparseMatrix, scale: Scale) -> Self {
        let cells = matrix.rows * matrix.columns;
        let bounds = matrix
            .entries
            .iter()
            .fold(vec![0.0; cells * 2], |mut bounds, entry| {
                let index = entry.row * matrix.columns + entry.column;
                let value = entry.scaled(scale);
                bounds[index] = value;
                bounds[cells + index] = value;
                bounds
            });
        Self {
            data: floats::upload(device, [2, matrix.rows, matrix.columns], &bounds),
            rows: matrix.rows,
            columns: matrix.columns,
            scale,
        }
    }

    pub(super) fn apply(&self, device: &Device, vector: &DeviceVector) -> Result<DeviceVector> {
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

    fn product(&self, device: &Device, right: &Self) -> Result<Self> {
        (self.columns == right.rows && self.scale == right.scale)
            .then_some(())
            .context("matrix product dimensions or scales disagree")?;
        let output = Self::empty(device, self.rows, right.columns, self.scale)?;
        let control = AnalyticControl::new(device, self.rows * right.columns);
        let left = floats::reshape(&self.data, [2, self.rows, self.columns]);
        let right = floats::reshape(&right.data, [2, right.rows, right.columns]);
        floats::matmul(device, &left, &right, &output.data)?;
        VectorRescaling::rescale(device, &output.data, &control, self.scale.units());
        control.check(device)?;
        Ok(output)
    }
}
