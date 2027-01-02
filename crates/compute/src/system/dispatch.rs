use super::{
    Arguments, ConfigId, Input, LaneMode, Launched, MembersExpand, Place, Stage, StreamBindings,
    System, SystemBody, SystemHandle, SystemSpec, Tiling, Unit,
};
use crate::Device;
use bad_econ_compute::kernel::prelude::*;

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
    General,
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
        .shader_target(device)
        .and_then(|target| S::shader(&mut input, target));
    match shader {
        Some(shader) => {
            shader.launch(device, &tiling, || spec.name.to_owned());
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
            Compiler::General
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

    #[derive(KernelType, KernelArgs)]
    struct Backwards {
        data: Words,
    }

    #[crate::calculation]
    impl Backwards {
        fn get(&self, index: u32) -> u32 {
            self.data.get(3u32 - index)
        }
    }

    #[derive(KernelType, KernelArgs)]
    struct Reverse {
        source: Backwards,
        output: Words,
        length: u32,
    }

    #[system(threads)]
    fn reverse(input: Config<Reverse>, members: Members) {
        let mut input = input.value;
        if members.item < input.length {
            input
                .output
                .set(members.item, input.source.get(members.item));
        }
    }

    #[test]
    fn naga_inference_checks_the_buffer_type_before_lowering_get_on_gpu() -> Result<()> {
        let device = device(64)?;
        let data = device.tensor(&[1, 2, 3, 4]);
        let output = device.tensor(&[0; 4]);
        let args = ReverseLaunch {
            source: BackwardsLaunch {
                data: data.buffer_arg(),
            },
            output: output.buffer_arg(),
            length: 4,
        };
        assert_eq!(
            launch(&device, reverse, Tiling::items(4), args),
            Compiler::General
        );
        assert_eq!(device.read(&output)?, [4, 3, 2, 1]);
        Ok(())
    }

    #[derive(KernelType, KernelArgs)]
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
