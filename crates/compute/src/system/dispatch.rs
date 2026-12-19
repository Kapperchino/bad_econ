use super::{
    Arguments, ConfigId, LaneMode, MembersExpand, Place, PlaceExpand, Stage, StreamBindings,
    System, SystemBody, SystemHandle, SystemSpec, Tiling, Unit, declared,
};
use crate::Device;
use cubecl::prelude::*;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Dispatched<S> {
    system: S,
    lane_mode: LaneMode,
    discovery: Option<u32>,
}

impl SystemHandle {
    pub(super) fn teamed<S: System>(system: S, lane_mode: LaneMode) -> Self {
        Self::new(Dispatched {
            system,
            lane_mode,
            discovery: declared::discovery_session(),
        })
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

pub fn dispatch<S: System, C: LaunchArg>(
    device: &Device,
    system: S,
    tiling: Tiling,
    input: impl FnOnce() -> C::RuntimeArg,
) where
    C::RuntimeArg: 'static,
{
    let lanes = SystemSpec::shared(&system).lanes;
    let tiling = tiling.fitted(device, lanes);
    Stage::new([SystemHandle::teamed(system, lanes.mode(device))])
        .bind(ConfigId::argument::<C>(input()))
        .launch(device, tiling);
}
