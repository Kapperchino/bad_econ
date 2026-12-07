use super::kernels::CELL;
use super::*;

impl DeviceVector {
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
