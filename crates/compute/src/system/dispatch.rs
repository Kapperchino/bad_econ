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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Compiler {
    CubeCl,
    Naga,
}

pub fn dispatch<S: Launched>(device: &Device, system: S, tiling: Tiling, input: Input<S>) {
    launch(device, system, tiling, input);
}

pub(crate) fn launch<S: Launched>(
    device: &Device,
    system: S,
    tiling: Tiling,
    mut input: Input<S>,
) -> Compiler {
    let spec = SystemSpec::shared(&system);
    let lanes = spec.lanes;
    let tiling = tiling.fitted(device, lanes);
    let shader = tiling
        .shader_width(device)
        .and_then(|width| S::shader(&mut input, width));
    match shader {
        Some(shader) => {
            shader.launch(device, &tiling, spec.name);
            Compiler::Naga
        }
        None => {
            Stage::holding(
                [SystemHandle::new(Dispatched {
                    system,
                    lane_mode: lanes.mode(device),
                })],
                [ConfigId::argument::<S::Input>(input)],
            )
            .launch(device, tiling);
            Compiler::CubeCl
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        storage::tiles::Words,
        system,
        system::{AsBufferArg, Config, Members},
        testing::device,
    };
    use anyhow::Result;

    #[derive(CubeType, CubeLaunch)]
    struct VisitInput {
        visits: Words,
        groups: u32,
        parts: u32,
    }

    #[system(threads)]
    fn note_visits(input: Config<VisitInput>, members: Members) {
        let mut input = input.value;
        let invited = members.group < input.groups && members.part < input.parts;
        input.visits.set(select(invited, 0u32, 1u32), 1u32);
    }

    #[test]
    fn a_launch_rounded_up_to_a_grid_runs_only_its_own_groups_on_gpu() -> Result<()> {
        let device = device(64)?;
        for (groups, parts) in [(1u32, 1u32), (65_537, 1), (200_001, 1), (32_769, 3)] {
            let visits = device.tensor(&[0; 2]);
            dispatch(
                &device,
                note_visits,
                Tiling::over(groups as usize * 64, 64).parts(parts),
                VisitInputLaunch {
                    visits: visits.buffer_arg(),
                    groups,
                    parts,
                },
            );
            assert_eq!(
                device.read(&visits)?,
                [1, 0],
                "{groups} groups of {parts} parts"
            );
        }
        Ok(())
    }
}
