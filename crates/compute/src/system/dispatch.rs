use super::{
    Arguments, ConfigId, Input, LaneMode, Launched, MembersExpand, Place, PlaceExpand, Stage,
    StreamBindings, System, SystemBody, SystemHandle, SystemSpec, Tiling, Unit,
};
use crate::Device;
use cubecl::prelude::*;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Dispatched<S> {
    system: S,
    lane_mode: LaneMode,
}

impl SystemHandle {
    pub(super) fn teamed<S: System>(system: S, lane_mode: LaneMode) -> Self {
        Self::new(Dispatched { system, lane_mode })
    }
}

impl<S: System> Dispatched<S> {
    fn expand_at(&self, scope: &Scope, arguments: &Arguments, place: PlaceExpand) {
        Unit {
            scope,
            arguments,
            streams: &StreamBindings::default(),
            place,
            lane_mode: self.lane_mode,
            spec: &SystemSpec::shared(&self.system),
        }
        .expand(&self.system);
    }
}

impl<S: System> SystemBody for Dispatched<S> {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
        let lanes = SystemSpec::shared(&self.system).lanes.under(self.lane_mode);
        let place = Place::__expand_of(scope, members, lanes);
        self.expand_at(scope, arguments, place);
    }

    fn label(&self) -> &'static str {
        SystemSpec::shared(&self.system).name
    }
}

pub fn dispatch<S: Launched>(device: &Device, system: S, tiling: Tiling, input: Input<S>) {
    let lanes = SystemSpec::shared(&system).lanes;
    let tiling = tiling.fitted(device, lanes);
    Stage::new([SystemHandle::teamed(system, lanes.mode(device))])
        .bind(ConfigId::argument::<S::Input>(input))
        .launch(device, tiling);
}
