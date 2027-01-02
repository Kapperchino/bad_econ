use super::Members;
use super::{
    Arguments, BoundArgument, Lanes, MembersExpand, SystemHandle, Tiling,
    argument::{CompiledArgument, Frame},
    program::{
        Fusing, Pace, Roster, RosterExpand, RosterLaunch, part_members, thread_members,
        walk_instances, walk_program,
    },
    tiling::{Invited, Stay},
};
use crate::runtime::Grid;
use crate::{Device, gpu::profiling::Workload, kernel::prelude::*};
use std::rc::Rc;

const USUAL_ARGUMENTS: usize = 32;

pub struct Stage {
    arguments: Vec<BoundArgument>,
    systems: Vec<SystemHandle>,
    seating: Option<Seating>,
}

pub(super) struct Seating {
    pub roster: RosterLaunch,
    pub first: u32,
    pub stride: u32,
    pub width: u32,
    pub fusing: Fusing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fit {
    Launched,
    Crowded,
}

#[derive(Hash, Eq, PartialEq)]
pub(crate) struct StageKey {
    plan: StagePlan,
    walk: Walk,
}
#[derive(Hash, Eq, PartialEq)]
enum Walk {
    Instances(Pace),
    Program {
        roster: <Roster as LaunchArg>::CompilationArg,
        pace: Pace,
    },
    Tiles {
        invited: <Invited as LaunchArg>::CompilationArg,
        stay: Stay,
    },
}
impl StageKey {
    pub(crate) fn label(&self) -> String {
        label(&self.plan.systems)
    }
    pub(crate) fn expand(&self, builder: &mut KernelBuilder, width: u32) {
        let stage = StageInput::expand(&self.plan, builder);
        match &self.walk {
            Walk::Instances(pace) => walk_instances::expand(&builder.scope, stage, pace.clone()),
            Walk::Program { roster, pace } => {
                let rows = Roster::expand(roster, builder);
                walk_program::expand(&builder.scope, stage, rows, width, pace.clone());
            }
            Walk::Tiles { invited, stay } => {
                let range = Invited::expand(invited, builder);
                walk_tiles::expand(&builder.scope, stage, range, width, *stay);
            }
        }
    }
}

impl Stage {
    pub fn holding(
        systems: impl IntoIterator<Item = SystemHandle>,
        arguments: impl IntoIterator<Item = BoundArgument>,
    ) -> Self {
        let held = Vec::with_capacity(USUAL_ARGUMENTS);
        Self {
            arguments: arguments.into_iter().fold(
                held,
                |mut held: Vec<BoundArgument>, argument| {
                    let known = held.iter().any(|held| held.key() == argument.key());
                    held.extend((!known).then_some(argument));
                    held
                },
            ),
            systems: systems.into_iter().collect(),
            seating: None,
        }
    }

    pub(super) fn launch_instances(
        self,
        device: &Device,
        workload: Workload,
        seating: Seating,
        pace: Pace,
    ) -> Fit {
        let client = &device.client;
        let width = seating.width;
        let notice = device.meter.notice(|| label(&self.systems));
        let stage = Self {
            seating: Some(seating),
            ..self
        };
        let mut launcher = KernelLauncher::acquire();
        let plan = StageInput::register(stage, &mut launcher);
        match plan.buffers() <= client.properties().hardware.max_bindings as usize {
            true => {
                let count = group_count(device, workload.groups, width);
                device.meter.measure(device, notice, workload, || {
                    launcher.launch(
                        client,
                        count,
                        width,
                        StageKey {
                            plan,
                            walk: Walk::Instances(pace),
                        },
                    );
                });
                Fit::Launched
            }
            false => {
                launcher.recycle();
                Fit::Crowded
            }
        }
    }

    pub(super) fn launch_program(
        self,
        device: &Device,
        workload: Workload,
        count: Grid,
        roster: RosterLaunch,
        width: u32,
        pace: Pace,
    ) {
        let notice = device.meter.notice(|| label(&self.systems));
        device.meter.measure(device, notice, workload, || {
            let mut launcher = KernelLauncher::acquire();
            let plan = StageInput::register(self, &mut launcher);
            let roster = Roster::register(roster, &mut launcher);
            launcher.launch(
                &device.client,
                count,
                width,
                StageKey {
                    plan,
                    walk: Walk::Program { roster, pace },
                },
            );
        });
    }

    pub fn launch(self, device: &Device, tiling: Tiling) {
        let tiling = tiling.fitted(device, Lanes::Single);
        let workload = tiling.workload();
        let notice = device.meter.notice(|| label(&self.systems));
        let stay = tiling.stay();
        let width = tiling.width();
        let launch = || {
            let mut launcher = KernelLauncher::acquire();
            let plan = StageInput::register(self, &mut launcher);
            let invited = Invited::register(tiling.invited(), &mut launcher);
            launcher.launch(
                &device.client,
                tiling.grid(),
                width,
                StageKey {
                    plan,
                    walk: Walk::Tiles { invited, stay },
                },
            );
        };
        device.meter.measure(device, notice, workload, launch);
    }
}

fn label(systems: &[SystemHandle]) -> String {
    systems
        .iter()
        .map(SystemHandle::label)
        .collect::<Vec<_>>()
        .join(" + ")
}

pub(super) fn group_count(_: &Device, groups: usize, _: u32) -> Grid {
    Grid::over(groups)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SeatingPlan {
    roster: <Roster as LaunchArg>::CompilationArg,
    first: <u32 as LaunchArg>::CompilationArg,
    stride: u32,
    width: u32,
    fusing: Fusing,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StagePlan {
    seating: Option<SeatingPlan>,
    arguments: Vec<CompiledArgument>,
    systems: Vec<SystemHandle>,
}

impl StagePlan {
    fn buffers(&self) -> usize {
        self.seating.iter().len()
            + self
                .arguments
                .iter()
                .map(CompiledArgument::buffers)
                .sum::<usize>()
    }
}

struct Seat {
    roster: RosterExpand,
    members: MembersExpand,
    frame: Frame,
}

pub struct StageInput;

#[derive(Clone)]
pub struct StageInputExpand {
    arguments: Rc<Arguments>,
    systems: Rc<[SystemHandle]>,
    seat: Option<Rc<Seat>>,
}

impl StageInputExpand {
    fn __expand_run_method(&self, scope: &Scope, members: &MembersExpand) {
        self.systems
            .iter()
            .for_each(|system| system.expand(scope, &self.arguments, members));
    }

    fn seat(&self) -> &Seat {
        self.seat.as_deref().expect("the stage seats its threads")
    }

    pub(super) fn __expand_seated_method(&self, _scope: &Scope) -> MembersExpand {
        self.seat().members.clone()
    }

    pub(super) fn __expand_roster_method(&self, _scope: &Scope) -> &RosterExpand {
        &self.seat().roster
    }

    pub(super) fn __expand_settle_method(&self, scope: &Scope) {
        let frame = &self.seat().frame;
        if frame.writes_shared(scope) {
            scope.refusal.replace(Some(format!(
                "instances of {} write a buffer that other instances use",
                label(&self.systems)
            )));
        }
    }

    pub(super) fn __expand_release_shared_method(&self, scope: &Scope) {
        scope.release_shared();
    }

    pub(super) fn __expand_run_step_method(
        &self,
        scope: &Scope,
        members: &MembersExpand,
        at: usize,
    ) {
        self.systems[at].expand(scope, &self.arguments, members);
    }
}

impl KernelType for StageInput {
    type ExpandType = StageInputExpand;
}

impl Symbol for StageInputExpand {
    fn capture(&self, _: &Scope, _: Capture) -> Self {
        self.clone()
    }
}

impl LaunchArg for StageInput {
    type RuntimeArg = Stage;
    type CompilationArg = StagePlan;

    fn register(stage: Stage, launcher: &mut KernelLauncher) -> StagePlan {
        StagePlan {
            seating: stage.seating.map(|seating| SeatingPlan {
                roster: Roster::register(seating.roster, launcher),
                first: <u32 as LaunchArg>::register(seating.first, launcher),
                stride: seating.stride,
                width: seating.width,
                fusing: seating.fusing,
            }),
            arguments: stage.arguments.into_iter().fold(
                Vec::with_capacity(USUAL_ARGUMENTS),
                |mut held, argument| {
                    held.extend(argument.fitted(&held, launcher));
                    held
                },
            ),
            systems: stage.systems,
        }
    }

    fn expand(plan: &StagePlan, builder: &mut KernelBuilder) -> StageInputExpand {
        let seat = plan.seating.as_ref().map(|seating| {
            let roster = Roster::expand(&seating.roster, builder);
            let first = <u32 as LaunchArg>::expand(&seating.first, builder);
            let scope = &builder.scope;
            let members = match seating.fusing {
                Fusing::Fused => part_members::expand(scope, seating.width),
                Fusing::Spread => roster
                    .__expand_seat_method(scope, &thread_members::expand(scope, seating.width)),
            };
            let table = roster
                .tables
                .__expand_index_method(scope, 0usize.into_expand(scope));
            let frame = Frame::new(scope, table.clone(), first, members.part, seating.stride);
            Rc::new(Seat {
                roster,
                members,
                frame,
            })
        });
        StageInputExpand {
            arguments: Rc::new(Arguments::expand(
                &plan.arguments,
                builder,
                seat.as_ref().map(|seat| &seat.frame),
            )),
            systems: plan.systems.clone().into(),
            seat,
        }
    }
}

#[device_fn]
fn walk_tiles(input: StageInput, range: Invited, #[comptime] width: u32, #[comptime] stay: Stay) {
    let mut group = WORKGROUP_INDEX;
    let limit = range.groups * range.parts;
    match comptime!(stay) {
        Stay::Once => {
            if group < limit {
                let index = group % range.groups;
                let members = Members {
                    unit: UNIT_POS,
                    width,
                    item: index * width + UNIT_POS,
                    group: index,
                    part: group / range.groups,
                };
                input.run(&members);
            }
        }
        Stay::Repeating => {
            while group < limit {
                let members = Members {
                    unit: UNIT_POS,
                    width,
                    item: group * width + UNIT_POS,
                    group,
                    part: 0u32,
                };
                input.run(&members);
                sync_group();
                group += GRID_SIZE;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        storage::tiles::Words,
        system::{AsBufferArg, SystemBody},
        testing::device,
    };
    use anyhow::Result;

    const ROWS: usize = 1000;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Step {
        Add(u32),
        Square,
    }

    #[device_fn]
    fn add(words: &mut Words, row: u32, #[comptime] amount: u32) {
        if row < words.len() {
            let value = words.get(row);
            words.set(row, value + amount);
        }
    }

    #[device_fn]
    fn square(words: &mut Words, row: u32) {
        if row < words.len() {
            let value = words.get(row);
            words.set(row, value * value);
        }
    }

    impl SystemBody for Step {
        fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
            let mut words = arguments.write::<Words>("rows");
            match self {
                Self::Add(amount) => add::expand(scope, &mut words, members.item, *amount),
                Self::Square => square::expand(scope, &mut words, members.item),
            }
        }
    }

    fn run(stages: &[&[Step]]) -> Result<Vec<u32>> {
        let device = device(64)?;
        let words = device.tensor(&(0..ROWS as u32).collect::<Vec<_>>());
        stages.iter().for_each(|steps| {
            let rows = BoundArgument::new::<Words>("rows", words.buffer_arg());
            Stage::holding(steps.iter().copied().map(SystemHandle::new), [rows])
                .launch(&device, Tiling::whole(ROWS, device.workgroup()));
        });
        device.read(&words)
    }

    #[test]
    fn fused_systems_match_separate_launches_in_order_on_gpu() -> Result<()> {
        let expected = |update: fn(u32) -> u32| (0..ROWS as u32).map(update).collect::<Vec<_>>();
        let separate = run(&[&[Step::Add(3)], &[Step::Square], &[Step::Add(1)]])?;
        assert_eq!(separate, expected(|row| (row + 3) * (row + 3) + 1));
        assert_eq!(
            run(&[&[Step::Add(3), Step::Square, Step::Add(1)]])?,
            separate
        );
        assert_eq!(
            run(&[&[Step::Square, Step::Add(3), Step::Add(1)]])?,
            expected(|row| row * row + 4)
        );
        Ok(())
    }
}
