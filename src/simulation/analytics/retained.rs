use super::kernels::CELL;
use super::*;

impl DeviceVector {
    pub fn scale_units(&self, device: &Device, factors: &[UnitFactor]) -> Result<Self> {
        let matrix = DeviceMatrix {
            data: self.data.clone(),
            rows: self.length,
            columns: 1,
            scale: Scale::ONE,
        };
        Ok(Self {
            data: matrix
                .scale_units(device, factors, &[UnitFactor::new(1, 1)?])?
                .data,
            length: self.length,
        })
    }

    pub fn reciprocal_reference(
        &self,
        device: &Device,
        reference: usize,
        scale: u32,
    ) -> Result<Diagnostic<Self>> {
        let scale = Scale::try_from(scale)?;
        (reference < self.length)
            .then_some(())
            .context("reciprocal reference requires an existing index")?;
        let output = Self::empty(device, 1);
        let control = AnalyticControl::new(device, 1);
        retained_kernels::ReciprocalReference::launch_tiled(
            device,
            single().axis(CELL, self.length).axis(WORD, 1),
            |binder| retained_kernels::ReciprocalTilesLaunch {
                values: intervals(binder, &self.data, CELL, self.length),
                output: intervals(binder, &output.data, ITEM, 1),
                status: control.status(binder),
                overflow: control.overflow(binder, 1),
                reference: reference as u32,
                scale: scale.get(),
            },
        );
        Ok(ReciprocalStatus::reported(control.reported(device)?).diagnostic(output))
    }
}

pub struct InventoryRegime<'a> {
    pub context: ContextVersion,
    pub goods: &'a DeviceOperator,
    pub direct_labor: &'a DeviceOperator,
    pub labor_requirements: &'a DeviceMatrix,
}

pub struct InventoryStage<'a> {
    pub context: ContextVersion,
    pub closing: &'a DeviceVector,
    pub production: &'a DeviceVector,
    pub final_demand: &'a DeviceVector,
    pub research_inputs: &'a DeviceVector,
    pub direct_research_hours: &'a DeviceVector,
}

pub struct InventoryHorizon {
    pub context: ContextVersion,
    pub stages: usize,
    pub physical_residuals: Vec<DeviceSignedVector>,
    pub actual_hours: DeviceVector,
    pub final_and_project_hours: DeviceVector,
    pub accumulated_stock_adjustment: DeviceSignedVector,
    pub terminal_stock_adjustment: DeviceSignedVector,
    pub reconciled_hours: DeviceSignedVector,
    pub reconciliation_residual: DeviceSignedVector,
}

impl InventoryHorizon {
    pub fn new(
        device: &Device,
        regime: InventoryRegime<'_>,
        opening: &DeviceVector,
        stages: &[InventoryStage<'_>],
    ) -> Result<Self> {
        let n = regime.goods.rows;
        let m = regime.direct_labor.rows;
        let admitted = regime.goods.columns == n
            && regime.direct_labor.columns == n
            && regime.labor_requirements.rows == m
            && regime.labor_requirements.columns == n
            && opening.length == n
            && stages.len() <= 4096
            && stages.iter().all(|stage| stage.context == regime.context);
        admitted.then_some(()).context(
            "inventory horizon requires one context, matching dimensions, and at most 4096 stages",
        )?;
        let totals = stages.iter().try_fold(
            HorizonTotals::opening(device, opening, m, stages.len()),
            |totals, stage| totals.with_stage(device, &regime, stage),
        )?;
        let terminal = regime.labor_requirements.apply(device, totals.current)?;
        let initial = regime.labor_requirements.apply(device, opening)?;
        let output_hours = totals.final_and_project_hours.add(device, &terminal)?;
        let reconciled_hours =
            DeviceSignedVector::difference(output_hours.clone(), initial.clone())?;
        let reconciliation_residual = DeviceSignedVector::difference(
            totals.actual_hours.add(device, &initial)?,
            output_hours,
        )?;
        Ok(Self {
            context: regime.context,
            stages: stages.len(),
            physical_residuals: totals.physical_residuals,
            actual_hours: totals.actual_hours,
            final_and_project_hours: totals.final_and_project_hours,
            accumulated_stock_adjustment: DeviceSignedVector::difference(
                totals.positive_adjustment,
                totals.negative_adjustment,
            )?,
            terminal_stock_adjustment: DeviceSignedVector::difference(terminal, initial)?,
            reconciled_hours,
            reconciliation_residual,
        })
    }
}

struct HorizonTotals<'a> {
    current: &'a DeviceVector,
    actual_hours: DeviceVector,
    final_and_project_hours: DeviceVector,
    positive_adjustment: DeviceVector,
    negative_adjustment: DeviceVector,
    physical_residuals: Vec<DeviceSignedVector>,
}

impl<'a> HorizonTotals<'a> {
    fn opening(device: &Device, opening: &'a DeviceVector, hours: usize, stages: usize) -> Self {
        let zero = DeviceVector::zeros(device, hours);
        Self {
            current: opening,
            actual_hours: zero.clone(),
            final_and_project_hours: zero.clone(),
            positive_adjustment: zero.clone(),
            negative_adjustment: zero,
            physical_residuals: Vec::with_capacity(stages),
        }
    }

    fn with_stage(
        mut self,
        device: &Device,
        regime: &InventoryRegime<'_>,
        stage: &InventoryStage<'a>,
    ) -> Result<Self> {
        let account = InventoryAccount::new(
            device,
            regime.goods,
            regime.direct_labor,
            regime.labor_requirements,
            InventoryFlows {
                opening: self.current,
                closing: stage.closing,
                production: stage.production,
                final_demand: stage.final_demand,
                research_inputs: stage.research_inputs,
                direct_research_hours: stage.direct_research_hours,
            },
        )?;
        let actual_hours = self.actual_hours.add(device, &account.actual_hours)?;
        let final_and_project_hours = self.final_and_project_hours.add(
            device,
            &regime
                .labor_requirements
                .apply(
                    device,
                    &stage.final_demand.add(device, stage.research_inputs)?,
                )?
                .add(device, stage.direct_research_hours)?,
        )?;
        let positive_adjustment = self.positive_adjustment.add(
            device,
            &regime.labor_requirements.apply(device, stage.closing)?,
        )?;
        let negative_adjustment = self
            .negative_adjustment
            .add(device, &account.reconciled_hours.negative)?;
        self.physical_residuals.push(account.physical_residual);
        Ok(Self {
            current: stage.closing,
            actual_hours,
            final_and_project_hours,
            positive_adjustment,
            negative_adjustment,
            physical_residuals: self.physical_residuals,
        })
    }
}

pub struct BoundaryDemand<'a> {
    pub retained: &'a DeviceVector,
    pub outside: &'a DeviceVector,
    pub retained_labor: &'a DeviceMatrix,
    pub outside_direct_labor: &'a DeviceMatrix,
    pub outside_inverse: &'a DeviceMatrix,
    pub retained_from_outside: &'a DeviceMatrix,
}

pub struct BoundaryDemandAccount {
    pub outside_requirements: DeviceVector,
    pub effective_retained_demand: DeviceVector,
    pub outside_direct_hours: DeviceVector,
    pub total_hours: DeviceVector,
}

impl BoundaryDemandAccount {
    pub fn new(device: &Device, demand: BoundaryDemand<'_>) -> Result<Self> {
        let outside_requirements = demand.outside_inverse.apply(device, demand.outside)?;
        let effective_retained_demand = demand.retained.add(
            device,
            &demand
                .retained_from_outside
                .apply(device, &outside_requirements)?,
        )?;
        let outside_direct_hours = demand
            .outside_direct_labor
            .apply(device, &outside_requirements)?;
        let total_hours = demand
            .retained_labor
            .apply(device, &effective_retained_demand)?
            .add(device, &outside_direct_hours)?;
        Ok(Self {
            outside_requirements,
            effective_retained_demand,
            outside_direct_hours,
            total_hours,
        })
    }
}

pub struct AugmentedBlocks<'a> {
    pub goods_inverse: &'a Square<DeviceMatrix>,
    pub reproduction: &'a DeviceMatrix,
    pub direct_labor: &'a DeviceMatrix,
    pub reproduction_inverse: &'a Square<DeviceMatrix>,
}

pub struct AugmentedInverse {
    pub goods_from_goods: DeviceMatrix,
    pub goods_from_labor: DeviceMatrix,
    pub labor_from_goods: DeviceMatrix,
    pub labor_from_labor: DeviceMatrix,
}

pub struct AugmentedRequirements {
    pub goods: DeviceVector,
    pub labor: DeviceVector,
}

impl AugmentedInverse {
    pub fn new(device: &Device, blocks: AugmentedBlocks<'_>) -> Result<Self> {
        let labor = blocks.direct_labor.product(device, blocks.goods_inverse)?;
        let goods_from_labor = blocks
            .goods_inverse
            .product(device, blocks.reproduction)?
            .product(device, blocks.reproduction_inverse)?;
        Ok(Self {
            goods_from_goods: blocks
                .goods_inverse
                .add(device, &goods_from_labor.product(device, &labor)?)?,
            goods_from_labor,
            labor_from_goods: blocks.reproduction_inverse.product(device, &labor)?,
            labor_from_labor: blocks.reproduction_inverse.clone().into_inner(),
        })
    }

    pub fn apply(
        &self,
        device: &Device,
        goods: &DeviceVector,
        labor: &DeviceVector,
    ) -> Result<AugmentedRequirements> {
        Ok(AugmentedRequirements {
            goods: self
                .goods_from_goods
                .apply(device, goods)?
                .add(device, &self.goods_from_labor.apply(device, labor)?)?,
            labor: self
                .labor_from_goods
                .apply(device, goods)?
                .add(device, &self.labor_from_labor.apply(device, labor)?)?,
        })
    }
}

mod retained_kernels {
    use super::super::kernels::{
        Bounds, CELL, ITEM, IntervalCellMut, IntervalCells, RangeCheck, ReciprocalStatus,
        StatusWord, divide_product,
    };
    use crate::simulation::system::Partitioning;
    use crate::simulation::{storage::codes::code_word, system::Kernel};
    use cubecl::prelude::*;
    use cubecl::tile::TileTensor;

    #[derive(CubeType, CubeLaunch)]
    pub(super) struct ReciprocalTiles {
        pub(super) values: TileTensor<'static>,
        pub(super) output: TileTensor<'static>,
        pub(super) status: TileTensor<'static>,
        pub(super) overflow: TileTensor<'static>,
        pub(super) reference: u32,
        pub(super) scale: u32,
    }

    pub(super) struct ReciprocalReference;

    #[cube]
    impl Kernel for ReciprocalReference {
        type Input = ReciprocalTiles;

        fn execute(mut input: ReciprocalTiles, space: &Partitioning) {
            let values = input.values.tile(space);
            let output = input.output.tile_mut(space);
            let status = input.status.tile_mut(space);
            let overflow = input.overflow.tile_mut(space);
            for group in space {
                for unit in &group {
                    if unit.origin(ITEM) == 0 {
                        let divisor = IntervalCells::of(&values, CELL).read(input.reference);
                        let mut word = StatusWord::of(&status);
                        word.set(select(
                            divisor.upper == 0.0,
                            code_word::<ReciprocalStatus>(ReciprocalStatus::Inapplicable),
                            select(
                                divisor.lower == 0.0,
                                code_word::<ReciprocalStatus>(ReciprocalStatus::Unresolved),
                                code_word::<ReciprocalStatus>(ReciprocalStatus::Defined),
                            ),
                        ));
                        if !(divisor.lower == 0.0) {
                            let range = RangeCheck::of(overflow.at(&unit));
                            let units = input.scale as f32;
                            IntervalCellMut::of(output.at(&unit)).store(Bounds {
                                lower: divide_product(units, units, divisor.upper, &range).lower,
                                upper: divide_product(units, units, divisor.lower, &range).upper,
                            });
                        }
                    }
                }
            }
        }
    }
}
