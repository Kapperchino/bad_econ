use crate::system::{StandIn, StandIns, Unit};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::system::{CONFIG_LABEL, FrameArg};

pub trait Parameters: FrameArg<RuntimeArg: 'static> + Copy + Send + Sync {
    fn launch(self) -> Self::RuntimeArg;
}

pub fn stand_ins<P: Parameters>(standing: P::CompilationArg) -> StandIns {
    StandIns::Known(vec![StandIn::new::<P>(CONFIG_LABEL, standing)])
}

pub fn fetch<P: Parameters>(unit: &Unit<'_>) -> P::ExpandType {
    unit.arguments
        .read::<P>(CONFIG_LABEL)
        .capture(unit.scope, Capture::Alias)
}
