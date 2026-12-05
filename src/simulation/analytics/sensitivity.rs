use super::kernels::{
    AnalyticStatus, Bounds, CELL, ITEM, IntervalCell, IntervalCellMut, IntervalCells, RangeCheck,
    StatusWord, WORD, scaled, status_code, sum, value_word,
};
use super::*;
use crate::simulation::{
    storage::tiles::Words,
    system::{Kernel, Partitioning},
};
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

pub struct LaborDirection<'a> {
    pub goods: &'a DeviceSignedMatrix,
    pub direct_labor: &'a DeviceSignedMatrix,
}

pub struct ReproductionDirection<'a> {
    pub labor: &'a DeviceMatrix,
    pub reproduction: &'a DeviceMatrix,
    pub labor_change: &'a DeviceSignedMatrix,
    pub reproduction_change: &'a DeviceSignedMatrix,
    pub training_change: &'a DeviceSignedMatrix,
}

#[derive(Clone, Copy, Debug)]
pub struct CoefficientDirection {
    pub input: usize,
    pub output: usize,
}

pub struct Sensitivity;

impl Sensitivity {
    pub fn inverse(
        device: &Device,
        inverse: &Square<DeviceMatrix>,
        goods_change: &DeviceSignedMatrix,
    ) -> Result<DeviceSignedMatrix> {
        goods_change
            .left_product(device, inverse)?
            .right_product(device, inverse)
    }

    pub fn labor(
        device: &Device,
        labor: &DeviceMatrix,
        inverse: &Square<DeviceMatrix>,
        direction: LaborDirection<'_>,
    ) -> Result<DeviceSignedMatrix> {
        direction
            .direct_labor
            .add(device, &direction.goods.left_product(device, labor)?)?
            .right_product(device, inverse)
    }

    pub fn coefficient(
        device: &Device,
        labor: &DeviceMatrix,
        inverse: &Square<DeviceMatrix>,
        direction: CoefficientDirection,
    ) -> Result<DeviceMatrix> {
        let matrix = SparseMatrix::new(
            inverse.rows,
            inverse.columns,
            vec![Coefficient {
                row: direction.input,
                column: direction.output,
                numerator: 1,
                denominator: 1,
            }],
        )?;
        labor
            .product(device, &DeviceMatrix::scaled(device, &matrix, labor.scale)?)?
            .product(device, inverse)
    }

    pub fn reproduction(
        device: &Device,
        direction: ReproductionDirection<'_>,
    ) -> Result<DeviceSignedMatrix> {
        (direction.reproduction.columns == direction.labor.rows)
            .then_some(())
            .context("reproduction derivative requires a square result")?;
        direction
            .labor_change
            .right_product(device, direction.reproduction)?
            .add(
                device,
                &direction
                    .reproduction_change
                    .left_product(device, direction.labor)?,
            )?
            .add(device, direction.training_change)
    }

    pub fn conversion(
        device: &Device,
        transpose_inverse: &Square<DeviceMatrix>,
        beta: &DeviceVector,
        reproduction_change: &DeviceSignedMatrix,
    ) -> Result<DeviceSignedVector> {
        (beta.length == transpose_inverse.rows)
            .then_some(())
            .context("conversion derivative requires beta matching the inverse")?;
        reproduction_change
            .transpose(device)?
            .apply(device, beta)?
            .apply(device, transpose_inverse)
    }

    pub fn normalized(
        device: &Device,
        beta: &DeviceVector,
        beta_change: &DeviceSignedVector,
        reference: usize,
        scale: u32,
    ) -> Result<Diagnostic<DeviceSignedVector>> {
        let scale = Scale::try_from(scale)?;
        (reference < beta.length && beta.length == beta_change.positive.length)
            .then_some(())
            .context("normalized derivative dimensions or reference disagree")?;
        let length = beta.length;
        let positive = DeviceVector::empty(device, length);
        let negative = DeviceVector::empty(device, length);
        let control = AnalyticControl::new(device, length);
        NormalizedDerivative::launch_tiled(device, items(device, length).axis(WORD, 1), |binder| {
            DerivativeTilesLaunch {
                beta: intervals(binder, &beta.data, ITEM, length),
                change_positive: intervals(binder, &beta_change.positive.data, ITEM, length),
                change_negative: intervals(binder, &beta_change.negative.data, ITEM, length),
                positive_output: intervals(binder, &positive.data, ITEM, length),
                negative_output: intervals(binder, &negative.data, ITEM, length),
                status: control.status(binder),
                overflow: control.overflow(binder, length),
                length: length as u32,
                reference: reference as u32,
                scale: scale.get(),
            }
        });
        let status = AnalyticStatus::reported(control.reported(device)?);
        Ok(status.flagged(DeviceSignedVector::difference(positive, negative)?))
    }

    pub fn scalar_values(
        device: &Device,
        labor: &DeviceMatrix,
        weights: &DeviceVector,
        labor_change: &DeviceSignedMatrix,
        weight_change: &DeviceSignedVector,
    ) -> Result<DeviceSignedVector> {
        labor_change.transpose(device)?.apply(device, weights)?.add(
            device,
            &weight_change.apply(device, &labor.transpose(device)?)?,
        )
    }
}

struct NeumannSeries {
    partial: DeviceMatrix,
    term: DeviceMatrix,
}

impl NeumannSeries {
    fn extended(
        self,
        device: &Device,
        goods: &DeviceMatrix,
        retained: u32,
        terms: NeumannTerms,
    ) -> Result<Self> {
        let partial = self.partial.add(device, &self.term)?;
        let term = if retained + 1 < terms.0 {
            self.term.product(device, goods)?
        } else {
            self.term
        };
        Ok(Self { partial, term })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NeumannTerms(u32);

impl NeumannTerms {
    pub fn new(terms: u32) -> Result<Self> {
        (terms <= 4096)
            .then_some(Self(terms))
            .context("Neumann truncation exceeds 4096 retained terms")
    }

    pub fn count(self) -> u32 {
        self.0
    }
}

pub struct LaborTruncation {
    partial: DeviceMatrix,
    enclosure: DeviceMatrix,
    weighted_tail: DeviceVector,
    terms: NeumannTerms,
}

#[derive(Clone, Debug)]
pub struct TruncationReport {
    pub rows: usize,
    pub columns: usize,
    pub scale: u32,
    pub partial: Vec<Interval>,
    pub enclosure: Vec<Interval>,
    pub weighted_tail: u64,
    pub terms: u32,
    pub profile: &'static str,
}

pub struct SignedLaborTruncation {
    partial: DeviceSignedMatrix,
    enclosure: DeviceSignedMatrix,
    weighted_tail: DeviceVector,
    terms: NeumannTerms,
}

#[derive(Clone, Debug)]
pub struct SignedTruncationReport {
    pub rows: usize,
    pub columns: usize,
    pub scale: u32,
    pub partial: Vec<SignedInterval>,
    pub enclosure: Vec<SignedInterval>,
    pub weighted_tail: u64,
    pub terms: u32,
    pub profile: &'static str,
}

impl SignedLaborTruncation {
    pub fn new(
        device: &Device,
        goods: &SparseMatrix,
        labor: &DeviceSignedMatrix,
        contraction: &Contraction,
        terms: NeumannTerms,
    ) -> Result<Diagnostic<Self>> {
        let positive = LaborTruncation::new(device, goods, &labor.positive, contraction, terms)?;
        let negative = LaborTruncation::new(device, goods, &labor.negative, contraction, terms)?;
        Ok(match (positive, negative) {
            (Diagnostic::Available(positive), Diagnostic::Available(negative)) => {
                Diagnostic::Available(Self {
                    partial: DeviceSignedMatrix::difference(positive.partial, negative.partial)?,
                    enclosure: DeviceSignedMatrix::difference(
                        positive.enclosure,
                        negative.enclosure,
                    )?,
                    weighted_tail: positive
                        .weighted_tail
                        .add(device, &negative.weighted_tail)?,
                    terms,
                })
            }
            (Diagnostic::Inadmissible, _) | (_, Diagnostic::Inadmissible) => {
                Diagnostic::Inadmissible
            }
            _ => Diagnostic::UnresolvedAccuracy,
        })
    }

    pub fn partial(&self) -> &DeviceSignedMatrix {
        &self.partial
    }

    pub fn enclosure(&self) -> &DeviceSignedMatrix {
        &self.enclosure
    }

    pub fn read(&self, device: &Device) -> Result<SignedTruncationReport> {
        Ok(SignedTruncationReport {
            rows: self.partial.rows(),
            columns: self.partial.columns(),
            scale: self.partial.scale(),
            partial: self.partial.read(device)?,
            enclosure: self.enclosure.read(device)?,
            weighted_tail: self.weighted_tail.read(device)?[0].upper,
            terms: self.terms.0,
            profile: ANALYTICAL_PROFILE,
        })
    }
}

impl LaborTruncation {
    pub fn new(
        device: &Device,
        goods: &SparseMatrix,
        labor: &DeviceMatrix,
        contraction: &Contraction,
        terms: NeumannTerms,
    ) -> Result<Diagnostic<Self>> {
        let admitted = goods.rows == goods.columns
            && labor.columns == goods.rows
            && contraction.weights.len() == goods.rows;
        admitted
            .then_some(())
            .context("labor truncation dimensions or witness disagree")?;
        let sparse = DeviceOperator::new(device, goods);
        let weights = device.tensor(&minimum_buffer(contraction.weights.clone()));
        let cells = labor.rows * labor.columns;
        let control = AnalyticControl::new(device, goods.rows.max(cells));
        sparse.certificate(device, contraction, &control)?;
        match AnalyticStatus::reported(control.reported(device)?) {
            AnalyticStatus::Available => {
                let goods = DeviceMatrix::scaled(device, goods, labor.scale)?;
                let partial = DeviceMatrix::scaled(
                    device,
                    &SparseMatrix::new(labor.rows, labor.columns, Vec::new())?,
                    labor.scale,
                )?;
                let series = (0..terms.0).try_fold(
                    NeumannSeries {
                        partial,
                        term: labor.clone(),
                    },
                    |series, retained| series.extended(device, &goods, retained, terms),
                )?;
                let partial = series.partial;
                let weighted = tensor::empty(device, [2, labor.rows, labor.columns]);
                let weighted_tail = DeviceVector::empty(device, 1);
                WeightedValues::launch_tiled(
                    device,
                    items(device, cells).axis(WORD, labor.columns),
                    |binder| WeightedTilesLaunch {
                        labor: intervals(binder, &labor.data, ITEM, cells),
                        weights: binder.bind(&weights, &[WORD], &[labor.columns]),
                        output: intervals(binder, &weighted, ITEM, cells),
                        cells: cells as u32,
                        columns: labor.columns as u32,
                    },
                );
                let weighted = TensorHandle::new_contiguous(
                    [2, labor.rows, labor.columns],
                    weighted.handle,
                    f32::elem_type_native(),
                );
                let norms = reduction::reduce(
                    device,
                    &weighted,
                    2,
                    ReduceOperation::Sum,
                    f32::elem_type_native(),
                )?;
                let norms = TensorHandle::new_contiguous(
                    [labor.rows * 2],
                    norms.handle,
                    f32::elem_type_native(),
                );
                let norm = reduced(
                    device,
                    reduction::reduce(
                        device,
                        &norms,
                        0,
                        ReduceOperation::Max,
                        f32::elem_type_native(),
                    )?,
                    DType::F32,
                );
                TailBound::launch_tiled(device, single().axis(WORD, 1), |binder| {
                    TailBoundTilesLaunch {
                        norm: binder.bind_as::<f32>(&norm, &[WORD], &[1]),
                        output: intervals(binder, &weighted_tail.data, ITEM, 1),
                        overflow: control.overflow(binder, 1),
                        numerator: contraction.numerator,
                        denominator: contraction.denominator,
                        terms: terms.0,
                    }
                });
                let enclosure =
                    DeviceMatrix::empty(device, labor.rows, labor.columns, labor.scale)?;
                TailEnclosure::launch_tiled(
                    device,
                    items(device, cells).axis(CELL, 1).axis(WORD, labor.columns),
                    |binder| EnclosureTilesLaunch {
                        partial: intervals(binder, &partial.data, ITEM, cells),
                        tail: intervals(binder, &weighted_tail.data, CELL, 1),
                        weights: binder.bind(&weights, &[WORD], &[labor.columns]),
                        output: intervals(binder, &enclosure.data, ITEM, cells),
                        overflow: control.overflow(binder, cells),
                        cells: cells as u32,
                        columns: labor.columns as u32,
                    },
                );
                control.check(device)?;
                Ok(Diagnostic::Available(Self {
                    partial,
                    enclosure,
                    weighted_tail,
                    terms,
                }))
            }
            AnalyticStatus::Inadmissible => Ok(Diagnostic::Inadmissible),
            _ => Ok(Diagnostic::UnresolvedAccuracy),
        }
    }

    pub fn partial(&self) -> &DeviceMatrix {
        &self.partial
    }

    pub fn enclosure(&self) -> &DeviceMatrix {
        &self.enclosure
    }

    pub fn read(&self, device: &Device) -> Result<TruncationReport> {
        Ok(TruncationReport {
            rows: self.partial.rows,
            columns: self.partial.columns,
            scale: self.partial.scale(),
            partial: self.partial.read(device)?,
            enclosure: self.enclosure.read(device)?,
            weighted_tail: self.weighted_tail.read(device)?[0].upper,
            terms: self.terms.0,
            profile: ANALYTICAL_PROFILE,
        })
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct DerivativeTiles {
    pub(super) beta: TileTensor<'static>,
    pub(super) change_positive: TileTensor<'static>,
    pub(super) change_negative: TileTensor<'static>,
    pub(super) positive_output: TileTensor<'static>,
    pub(super) negative_output: TileTensor<'static>,
    pub(super) status: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) length: u32,
    pub(super) reference: u32,
    pub(super) scale: u32,
}

pub(super) struct NormalizedDerivative;

#[cube]
impl Kernel for NormalizedDerivative {
    type Input = DerivativeTiles;

    fn execute(mut input: DerivativeTiles, space: &Partitioning) {
        let beta = input.beta.tile(space);
        let change_positive = input.change_positive.tile(space);
        let change_negative = input.change_negative.tile(space);
        let positive_output = input.positive_output.tile_mut(space);
        let negative_output = input.negative_output.tile_mut(space);
        let status = input.status.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(ITEM) as u32;
                if index < input.length {
                    let divisor = IntervalCells::of(&beta, ITEM).read(input.reference);
                    if index == input.reference {
                        let mut word = StatusWord::of(&status);
                        word.set(select(
                            divisor.lower == 0.0,
                            status_code(AnalyticStatus::Unresolved),
                            status_code(AnalyticStatus::Unflagged),
                        ));
                        IntervalCellMut::of(positive_output.at(&unit)).store(Bounds::zero());
                        IntervalCellMut::of(negative_output.at(&unit)).store(Bounds::zero());
                    }
                    if index != input.reference && !(divisor.lower == 0.0) {
                        let range = RangeCheck::of(overflow.at(&unit));
                        let alpha = IntervalCell::of(&beta.at(&unit)).read().quotient(
                            &divisor,
                            input.scale,
                            &range,
                        );
                        let dp = IntervalCell::of(&change_positive.at(&unit))
                            .read()
                            .quotient(&divisor, input.scale, &range);
                        let dn = IntervalCell::of(&change_negative.at(&unit))
                            .read()
                            .quotient(&divisor, input.scale, &range);
                        let cp = alpha.product_quotient(
                            IntervalCells::of(&change_negative, ITEM).read(input.reference),
                            &divisor,
                            &range,
                        );
                        let cn = alpha.product_quotient(
                            IntervalCells::of(&change_positive, ITEM).read(input.reference),
                            &divisor,
                            &range,
                        );
                        IntervalCellMut::of(positive_output.at(&unit)).store(Bounds {
                            lower: sum(dp.lower, cp.lower, &range),
                            upper: sum(dp.upper, cp.upper, &range),
                        });
                        IntervalCellMut::of(negative_output.at(&unit)).store(Bounds {
                            lower: sum(dn.lower, cn.lower, &range),
                            upper: sum(dn.upper, cn.upper, &range),
                        });
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct WeightedTiles {
    pub(super) labor: TileTensor<'static>,
    pub(super) weights: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) cells: u32,
    pub(super) columns: u32,
}

pub(super) struct WeightedValues;

#[cube]
impl Kernel for WeightedValues {
    type Input = WeightedTiles;

    fn execute(mut input: WeightedTiles, space: &Partitioning) {
        let labor = input.labor.tile(space);
        let weights = Words::of(&input.weights.tile(space), WORD);
        let output = input.output.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(ITEM) as u32;
                if index < input.cells {
                    let weighted = IntervalCell::of(&labor.at(&unit)).read().upper
                        * weights.get(index % input.columns) as f32;
                    IntervalCellMut::of(output.at(&unit)).store(Bounds {
                        lower: weighted,
                        upper: weighted,
                    });
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct TailBoundTiles {
    pub(super) norm: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) numerator: u32,
    pub(super) denominator: u32,
    pub(super) terms: u32,
}

pub(super) struct TailBound;

#[cube]
impl Kernel for TailBound {
    type Input = TailBoundTiles;

    fn execute(mut input: TailBoundTiles, space: &Partitioning) {
        let norm = input.norm.tile(space);
        let output = input.output.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                if unit.origin(ITEM) == 0 {
                    let range = RangeCheck::of(overflow.at(&unit));
                    let mut bound = range.checked(max(value_word(&norm, 0u32), 0.0));
                    for _term in 0..input.terms {
                        bound = scaled(bound, input.numerator, input.denominator, &range).upper;
                    }
                    bound = scaled(
                        bound,
                        input.denominator,
                        input.denominator - input.numerator,
                        &range,
                    )
                    .upper;
                    IntervalCellMut::of(output.at(&unit)).store(Bounds {
                        lower: 0.0,
                        upper: bound,
                    });
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct EnclosureTiles {
    pub(super) partial: TileTensor<'static>,
    pub(super) tail: TileTensor<'static>,
    pub(super) weights: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) overflow: TileTensor<'static>,
    pub(super) cells: u32,
    pub(super) columns: u32,
}

pub(super) struct TailEnclosure;

#[cube]
impl Kernel for TailEnclosure {
    type Input = EnclosureTiles;

    fn execute(mut input: EnclosureTiles, space: &Partitioning) {
        let partial = input.partial.tile(space);
        let tail = IntervalCells::of(&input.tail.tile(space), CELL);
        let weights = Words::of(&input.weights.tile(space), WORD);
        let output = input.output.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(ITEM) as u32;
                if index < input.cells {
                    let range = RangeCheck::of(overflow.at(&unit));
                    let value = IntervalCell::of(&partial.at(&unit)).read();
                    let bound = scaled(
                        tail.read(0u32).upper,
                        1u32,
                        weights.get(index % input.columns),
                        &range,
                    )
                    .upper;
                    IntervalCellMut::of(output.at(&unit)).store(Bounds {
                        lower: value.lower,
                        upper: sum(value.upper, bound, &range),
                    });
                }
            }
        }
    }
}
