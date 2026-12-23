use super::{
    Arguments, ConfigId, Input, LaneMode, Launched, MembersExpand, Place, Stage, StreamBindings,
    System, SystemBody, SystemHandle, SystemSpec, Tiling, Unit,
};
use crate::Device;
use cubecl::prelude::*;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Dispatched<S> {
    pub system: S,
    pub lane_mode: LaneMode,
}

impl<S: System> SystemBody for Dispatched<S> {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
        let spec = SystemSpec::shared(&self.system);
        Unit {
            scope,
            arguments,
            streams: &StreamBindings::default(),
            place: Place::__expand_of(scope, members, spec.lanes.under(self.lane_mode)),
            lane_mode: self.lane_mode,
            spec: &spec,
        }
        .expand(&self.system);
    }

    fn label(&self) -> &'static str {
        SystemSpec::shared(&self.system).name
    }
}

pub fn dispatch<S: Launched>(device: &Device, system: S, tiling: Tiling, input: Input<S>) {
    let lanes = SystemSpec::shared(&system).lanes;
    let tiling = tiling.fitted(device, lanes);
    let lane_mode = lanes.mode(device);
    Stage::holding(
        [SystemHandle::new(Dispatched { system, lane_mode })],
        [ConfigId::argument::<S::Input>(input)],
    )
    .launch(device, tiling);
}
