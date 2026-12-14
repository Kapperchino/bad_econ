use super::{
    Arguments, Binder, ConfigId, Form, LaneMode, Lanes, MembersExpand, PartitioningExpand, Place,
    Spread, Stage, StreamBindings, System, SystemBody, SystemHandle, SystemSpec, Tiling, Unit,
    declared,
};
use crate::Device;
use cubecl::prelude::*;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Dispatched<S> {
    system: S,
    discovery: Option<u32>,
}

impl<S: System> Dispatched<S> {
    fn expand_at(&self, scope: &Scope, arguments: &Arguments, spread: Spread<'_>) {
        Unit {
            scope,
            arguments,
            streams: &StreamBindings::default(),
            spread,
            lane_mode: LaneMode::Shared,
            spec: &SystemSpec::shared(&self.system),
        }
        .expand(&self.system);
    }
}

impl<S: System> SystemBody for Dispatched<S> {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
        let place = Place::__expand_of(scope, members, Lanes::Single);
        self.expand_at(scope, arguments, Spread::Thread(place));
    }

    fn expand_whole(&self, scope: &Scope, arguments: &Arguments, space: &PartitioningExpand) {
        self.expand_at(scope, arguments, Spread::Whole(space));
    }
}

pub fn dispatch<S: System, C: LaunchArg>(
    device: &Device,
    system: S,
    tiling: Tiling,
    input: impl FnOnce(&Binder<'_>) -> C::RuntimeArg,
) where
    C::RuntimeArg: 'static,
{
    let stage = Stage::new([SystemHandle::new(Dispatched {
        system,
        discovery: declared::discovery_session(),
    })]);
    let bind = |binder: &Binder<'_>| vec![ConfigId::argument::<C>(input(binder))];
    match S::FORM {
        Form::Raw => stage.launch_whole(device, tiling, bind),
        Form::Threads | Form::Rows => stage.launch_threads(device, tiling, bind),
    }
}
