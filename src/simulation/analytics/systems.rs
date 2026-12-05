use super::control::{AnalyticControl, intervals, items};
use super::kernels::{
    AnalyticStatus, BOUNDS, Bounds, CertificateWords, ComparisonWords, ITEM, IntervalCell,
    IntervalCellMut, IntervalCells, RangeCheck, Rounding, SignedIntervalWords, StatusWord,
    ValueMut, WORD, divide_product, signed_difference, status_code, sum, value_word,
};
use crate::simulation::{
    Device,
    storage::tiles::{RowMut, Words},
    system::{Kernel, Partitioning, System},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

#[derive(CubeType, CubeLaunch)]
pub(super) struct RescaleTiles {
    values: TileTensor<'static>,
    overflow: TileTensor<'static>,
    scale: f32,
    count: u32,
}

pub(super) struct VectorRescaling;

impl VectorRescaling {
    pub(super) fn rescale(
        device: &Device,
        values: &CubeTensor,
        control: &AnalyticControl,
        scale: f32,
    ) {
        let count = values.meta.num_elements() / BOUNDS;
        if count > 0 {
            Self::launch_tiled(device, items(device, count), |binder| RescaleTilesLaunch {
                values: intervals(binder, values, ITEM, count),
                overflow: control.overflow(binder, count),
                scale,
                count: count as u32,
            });
        }
    }
}

#[cube]
impl Kernel for VectorRescaling {
    type Input = RescaleTiles;

    fn execute(mut input: RescaleTiles, space: &Partitioning) {
        let values = input.values.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(ITEM) as u32) < input.count {
                    let range = RangeCheck::of(overflow.at(&unit));
                    let value = IntervalCell::of(&values.at(&unit)).read();
                    IntervalCellMut::of(values.at(&unit)).store(Bounds {
                        lower: range.checked(value.lower / input.scale),
                        upper: range.checked(value.upper / input.scale),
                    });
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct AdditionTiles {
    left: TileTensor<'static>,
    right: TileTensor<'static>,
    output: TileTensor<'static>,
    overflow: TileTensor<'static>,
    count: u32,
}

pub(super) struct VectorAddition;

pub(super) struct Addition<'a> {
    pub left: &'a CubeTensor,
    pub right: &'a CubeTensor,
    pub output: &'a CubeTensor,
    pub control: &'a AnalyticControl,
}

impl Addition<'_> {
    pub(super) fn launch(&self, device: &Device) {
        let count = self.output.meta.num_elements() / BOUNDS;
        if count > 0 {
            VectorAddition::launch_tiled(device, items(device, count), |binder| {
                AdditionTilesLaunch {
                    left: intervals(binder, self.left, ITEM, count),
                    right: intervals(binder, self.right, ITEM, count),
                    output: intervals(binder, self.output, ITEM, count),
                    overflow: self.control.overflow(binder, count),
                    count: count as u32,
                }
            });
        }
    }
}

#[cube]
impl Kernel for VectorAddition {
    type Input = AdditionTiles;

    fn execute(mut input: AdditionTiles, space: &Partitioning) {
        let left = input.left.tile(space);
        let right = input.right.tile(space);
        let output = input.output.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(ITEM) as u32) < input.count {
                    let range = RangeCheck::of(overflow.at(&unit));
                    let augend = IntervalCell::of(&left.at(&unit)).read();
                    let addend = IntervalCell::of(&right.at(&unit)).read();
                    IntervalCellMut::of(output.at(&unit)).store(Bounds {
                        lower: sum(augend.lower, addend.lower, &range),
                        upper: sum(augend.upper, addend.upper, &range),
                    });
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct NormalizationTiles {
    pub(super) values: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) status: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) length: u32,
    pub(super) reference: u32,
    pub(super) scale: u32,
}

pub(super) struct VectorNormalization;

#[cube]
impl Kernel for VectorNormalization {
    type Input = NormalizationTiles;

    fn execute(mut input: NormalizationTiles, space: &Partitioning) {
        let values = input.values.tile(space);
        let output = input.output.tile_mut(space);
        let status = input.status.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(ITEM) as u32;
                if index < input.length {
                    let divisor = IntervalCells::of(&values, ITEM).read(input.reference);
                    let reference = index == input.reference;
                    if reference {
                        let mut word = StatusWord::of(&status);
                        word.set(select(
                            divisor.lower == 0.0,
                            status_code(AnalyticStatus::Unresolved),
                            status_code(AnalyticStatus::Unflagged),
                        ));
                    }
                    if divisor.lower > 0.0 {
                        let range = RangeCheck::of(overflow.at(&unit));
                        let value = IntervalCell::of(&values.at(&unit)).read();
                        let scale = input.scale as f32;
                        IntervalCellMut::of(output.at(&unit)).store(Bounds {
                            lower: select(
                                reference,
                                scale,
                                divide_product(value.lower, scale, divisor.upper, &range).lower,
                            ),
                            upper: select(
                                reference,
                                scale,
                                divide_product(value.upper, scale, divisor.lower, &range).upper,
                            ),
                        });
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct CertificateRowTiles {
    pub(super) product: TileTensor<'static>,
    pub(super) weights: TileTensor<'static>,
    pub(super) flags: TileTensor<'static>,
    pub(super) rows: u32,
    pub(super) numerator: u32,
    pub(super) denominator: u32,
}

pub(super) struct CertificateRows;

#[cube]
impl Kernel for CertificateRows {
    type Input = CertificateRowTiles;

    fn execute(mut input: CertificateRowTiles, space: &Partitioning) {
        let product = input.product.tile(space);
        let weights = input.weights.tile(space);
        let flags = input.flags.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(ITEM) as u32) < input.rows {
                    let value = IntervalCell::of(&product.at(&unit)).read();
                    let weight = IntervalCell::of(&weights.at(&unit)).read().lower;
                    let mut row = RowMut::of(flags.at(&unit));
                    row.set_number(
                        CertificateWords::CONTRACTING,
                        u32::cast_from(
                            (input.numerator as f32) < input.denominator as f32
                                && value.upper
                                    <= weight * input.numerator as f32 / input.denominator as f32,
                        ),
                    );
                    row.set_number(
                        CertificateWords::EXPANDING,
                        u32::cast_from(value.lower >= weight),
                    );
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct CertificateStatusTiles {
    pub(super) flags: TileTensor<'static>,
    pub(super) status: TileTensor<'static>,
}

pub(super) struct CertificateStatus;

#[cube]
impl Kernel for CertificateStatus {
    type Input = CertificateStatusTiles;

    fn execute(mut input: CertificateStatusTiles, space: &Partitioning) {
        let flags = Words::of(&input.flags.tile(space), WORD);
        let status = input.status.tile_mut(space);
        for group in space {
            for unit in &group {
                if unit.origin(ITEM) == 0 {
                    let mut word = StatusWord::of(&status);
                    word.set(select(
                        flags.get(CertificateWords::CONTRACTING as u32) != 0,
                        status_code(AnalyticStatus::Available),
                        select(
                            flags.get(CertificateWords::EXPANDING as u32) != 0,
                            status_code(AnalyticStatus::Inadmissible),
                            status_code(AnalyticStatus::Unresolved),
                        ),
                    ));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ResidualTiles {
    pub(super) product: TileTensor<'static>,
    pub(super) estimate: TileTensor<'static>,
    pub(super) weights: TileTensor<'static>,
    pub(super) residuals: TileTensor<'static>,
    pub(super) rows: u32,
}

pub(super) struct SolutionResidual;

#[cube]
impl Kernel for SolutionResidual {
    type Input = ResidualTiles;

    fn execute(mut input: ResidualTiles, space: &Partitioning) {
        let product = input.product.tile(space);
        let estimate = input.estimate.tile(space);
        let weights = Words::of(&input.weights.tile(space), WORD);
        let residuals = input.residuals.tile_mut(space);
        for group in space {
            for unit in &group {
                let row = unit.origin(ITEM) as u32;
                if row < input.rows {
                    let product = IntervalCell::of(&product.at(&unit)).read();
                    let approximate = IntervalCell::of(&estimate.at(&unit)).read();
                    ValueMut::of(residuals.at(&unit)).set(
                        max(
                            f32::abs(product.lower - approximate.lower),
                            f32::abs(product.upper - approximate.upper),
                        ) / weights.get(row) as f32,
                    );
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SolutionErrorTiles {
    pub(super) norm: TileTensor<'static>,
    pub(super) error: TileTensor<'static>,
    pub(super) status: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) numerator: u32,
    pub(super) denominator: u32,
    pub(super) tolerance: f32,
}

pub(super) struct SolutionError;

#[cube]
impl Kernel for SolutionError {
    type Input = SolutionErrorTiles;

    fn execute(mut input: SolutionErrorTiles, space: &Partitioning) {
        let norm = input.norm.tile(space);
        let error = input.error.tile_mut(space);
        let status = input.status.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                if unit.origin(ITEM) == 0 {
                    let range = RangeCheck::of(overflow.at(&unit));
                    let bound = range.checked(
                        max(value_word(&norm, 0u32), 0.0) * input.denominator as f32
                            / (input.denominator - input.numerator) as f32,
                    );
                    ValueMut::of(error.at(&unit)).set(bound);
                    let mut word = StatusWord::of(&status);
                    let reported = word.analytic();
                    word.set(select(
                        reported.is(AnalyticStatus::Available) && bound > input.tolerance,
                        status_code(AnalyticStatus::Unresolved),
                        reported.bits(),
                    ));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SolutionBoundsTiles {
    pub(super) estimate: TileTensor<'static>,
    pub(super) weights: TileTensor<'static>,
    pub(super) error: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) status: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) rows: u32,
}

pub(super) struct SolutionBounds;

#[cube]
impl Kernel for SolutionBounds {
    type Input = SolutionBoundsTiles;

    fn execute(mut input: SolutionBoundsTiles, space: &Partitioning) {
        let estimate = input.estimate.tile(space);
        let weights = Words::of(&input.weights.tile(space), WORD);
        let error = input.error.tile(space);
        let output = input.output.tile_mut(space);
        let status = StatusWord::of(&input.status.tile(space));
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                let row = unit.origin(ITEM) as u32;
                if row < input.rows && status.analytic().is(AnalyticStatus::Available) {
                    let range = RangeCheck::of(overflow.at(&unit));
                    let bound = range.checked(value_word(&error, 0u32) * weights.get(row) as f32);
                    let value = IntervalCell::of(&estimate.at(&unit)).read();
                    IntervalCellMut::of(output.at(&unit)).store(Bounds {
                        lower: max(value.lower - bound, 0.0),
                        upper: sum(value.upper, bound, &range),
                    });
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ComparisonTiles {
    pub(super) requirement: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) status: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) living_low: u32,
    pub(super) living_high: u32,
    pub(super) scale: u32,
}

pub(super) struct ValueComparison;

#[cube]
impl Kernel for ValueComparison {
    type Input = ComparisonTiles;

    fn execute(mut input: ComparisonTiles, space: &Partitioning) {
        let requirement = input.requirement.tile(space);
        let output = input.output.tile_mut(space);
        let status = input.status.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                if unit.origin(ITEM) == 0 {
                    let living = (u64::cast_from(input.living_low)
                        | (u64::cast_from(input.living_high) << 32))
                        as f32;
                    let value = IntervalCell::of(&requirement.at(&unit)).read();
                    let range = RangeCheck::of(overflow.at(&unit));
                    let mut row = RowMut::of(output.at(&unit));
                    signed_difference(
                        &mut row,
                        comptime!(ComparisonWords::SURPLUS + SignedIntervalWords::LOWER),
                        living,
                        value.upper,
                        Rounding::Lower,
                        &range,
                    );
                    signed_difference(
                        &mut row,
                        comptime!(ComparisonWords::SURPLUS + SignedIntervalWords::UPPER),
                        living,
                        value.lower,
                        Rounding::Upper,
                        &range,
                    );
                    let mut word = StatusWord::of(&status);
                    word.set(select(
                        value.lower == 0.0,
                        select(
                            value.upper == 0.0,
                            status_code(AnalyticStatus::Inapplicable),
                            status_code(AnalyticStatus::Unresolved),
                        ),
                        status_code(AnalyticStatus::Unflagged),
                    ));
                    if value.lower > 0.0 {
                        signed_difference(
                            &mut row,
                            comptime!(ComparisonWords::RATE + SignedIntervalWords::LOWER),
                            living * input.scale as f32 / value.upper,
                            input.scale as f32,
                            Rounding::Lower,
                            &range,
                        );
                        signed_difference(
                            &mut row,
                            comptime!(ComparisonWords::RATE + SignedIntervalWords::UPPER),
                            living * input.scale as f32 / value.lower,
                            input.scale as f32,
                            Rounding::Upper,
                            &range,
                        );
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct MatrixUnitTiles {
    pub(super) values: TileTensor<'static>,
    pub(super) row_factors: TileTensor<'static>,
    pub(super) column_factors: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) rows: u32,
    pub(super) columns: u32,
}

pub(super) struct MatrixUnits;

#[cube]
impl Kernel for MatrixUnits {
    type Input = MatrixUnitTiles;

    fn execute(mut input: MatrixUnitTiles, space: &Partitioning) {
        let values = input.values.tile(space);
        let row_factors = Words::of(&input.row_factors.tile(space), WORD);
        let column_factors = Words::of(&input.column_factors.tile(space), WORD);
        let output = input.output.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(ITEM) as u32;
                if index < input.rows * input.columns {
                    let row = index / input.columns;
                    let column = index % input.columns;
                    let factor = row_factors.get(row * 2) as f32
                        / row_factors.get(row * 2 + 1) as f32
                        * column_factors.get(column * 2) as f32
                        / column_factors.get(column * 2 + 1) as f32;
                    let range = RangeCheck::of(overflow.at(&unit));
                    let value = IntervalCell::of(&values.at(&unit)).read();
                    IntervalCellMut::of(output.at(&unit)).store(Bounds {
                        lower: range.checked(value.lower * factor),
                        upper: range.checked(value.upper * factor),
                    });
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct MatrixColumnTiles {
    pub(super) values: TileTensor<'static>,
    pub(super) matrix: TileTensor<'static>,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) column: u32,
}

pub(super) struct MatrixColumn;

#[cube]
impl Kernel for MatrixColumn {
    type Input = MatrixColumnTiles;

    fn execute(mut input: MatrixColumnTiles, space: &Partitioning) {
        let values = input.values.tile(space);
        let mut matrix = IntervalCells::of(&input.matrix.tile_mut(space), super::kernels::CELL);
        for group in space {
            for unit in &group {
                let row = unit.origin(ITEM) as u32;
                if row < input.rows {
                    matrix.store(
                        row * input.columns + input.column,
                        IntervalCell::of(&values.at(&unit)).read(),
                    );
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SignedReadTiles {
    pub(super) positive: TileTensor<'static>,
    pub(super) negative: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) length: u32,
}

pub(super) struct SignedVectorRead;

#[cube]
impl Kernel for SignedVectorRead {
    type Input = SignedReadTiles;

    fn execute(mut input: SignedReadTiles, space: &Partitioning) {
        let positive = input.positive.tile(space);
        let negative = input.negative.tile(space);
        let output = input.output.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(ITEM) as u32) < input.length {
                    let credit = IntervalCell::of(&positive.at(&unit)).read();
                    let debit = IntervalCell::of(&negative.at(&unit)).read();
                    let range = RangeCheck::of(overflow.at(&unit));
                    let mut row = RowMut::of(output.at(&unit));
                    signed_difference(
                        &mut row,
                        SignedIntervalWords::LOWER,
                        credit.lower,
                        debit.upper,
                        Rounding::Lower,
                        &range,
                    );
                    signed_difference(
                        &mut row,
                        SignedIntervalWords::UPPER,
                        credit.upper,
                        debit.lower,
                        Rounding::Upper,
                        &range,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::{gpu::tensor, runtime::profiling::DeviceTimer};
    use anyhow::Result;

    #[test]
    #[ignore = "GPU addition benchmark"]
    fn benchmark_f32_addition_on_gpu() -> Result<()> {
        let repeats = 64;
        for workgroup in [32, 64, 256] {
            let device = crate::simulation::tests::device(workgroup)?;
            for length in [524_288, 524_289] {
                let values = (0..length * BOUNDS)
                    .map(|i| (i % 251) as f32)
                    .collect::<Vec<_>>();
                let left = tensor::floats(&device, [BOUNDS, length], &values);
                let right = tensor::floats(&device, [BOUNDS, length], &vec![1.0; length * BOUNDS]);
                let output = tensor::empty(&device, [BOUNDS, length]);
                let control = AnalyticControl::new(&device, length);
                let addition = Addition {
                    left: &left,
                    right: &right,
                    output: &output,
                    control: &control,
                };
                device.write(&output, &vec![f32::NAN.to_bits(); length * BOUNDS]);
                addition.launch(&device);
                device.sync()?;
                let timer = DeviceTimer::device(&device)?;
                for _ in 0..repeats {
                    addition.launch(&device);
                }
                let span = timer.stop(&device)?.expect("running GPU timer");
                let method = span.method();
                let elapsed = span.elapsed().expect("timed GPU additions");
                eprintln!(
                    "ADD length={length} workgroup={workgroup} timing={method} ms={:.4}",
                    elapsed.as_secs_f64() * 1000.0 / f64::from(repeats)
                );
                let actual = device.client.read_one(output.handle.clone())?;
                assert!(
                    bytemuck::cast_slice::<_, f32>(&actual)[..length * BOUNDS]
                        .iter()
                        .zip(&values)
                        .all(|(&actual, &left)| actual == left + 1.0)
                );
                control.check(&device)?;
            }
        }
        Ok(())
    }
}
