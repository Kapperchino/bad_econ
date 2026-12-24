use super::{
    Arguments, BoundArgument, Lanes, Members, MembersExpand, SystemHandle, Tiling,
    argument::{CompiledArgument, Frame},
    program::{
        Fusing, Pace, Roster, RosterExpand, RosterLaunch, part_members, thread_members,
        walk_instances, walk_program,
    },
    tiling::{Attendance, Invited, Partitioning, Route, Stay, active_walk},
};
use crate::Device;
use cubecl::{
    ir::{
        AddressSpace, AddressType,
        dialect::{general::FreeOp, memory::DeclareVariableOp},
        prelude::{OneResultInterface, Op, Value, visit_all_ops_of_type},
        settings::{ExecutionMode, KernelSettings},
    },
    prelude::*,
    tile::Region,
    unexpanded,
};
use std::{cell::RefCell, rc::Rc};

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
        groups: usize,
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
        let mut settings = KernelSettings::new(
            CubeDim::new_1d(width).into(),
            ExecutionMode::Checked,
            AddressType::U32,
        );
        let mut launcher = KernelLauncher::new(settings.clone());
        launcher.with_scope(|scope| scope.device_properties(client.properties_shared()));
        let plan = StageInput::register(stage, &mut launcher);
        settings.narrow_bindings = launcher.settings.narrow_bindings;
        match plan.buffers() <= client.properties().hardware.max_bindings as usize {
            true => {
                let kernel = walk_instances::WalkInstances::new(
                    settings,
                    client.properties_shared(),
                    client.target_properties_shared(),
                    plan,
                    pace,
                );
                let count = group_count(device, groups, width);
                device.meter.measure(device, notice, groups, || {
                    launcher.launch(count, kernel, client);
                });
                Fit::Launched
            }
            false => {
                launcher.discard();
                Fit::Crowded
            }
        }
    }

    pub(super) fn launch_program(
        self,
        device: &Device,
        groups: usize,
        roster: RosterLaunch,
        width: u32,
        pace: Pace,
    ) {
        let count = group_count(device, groups, width);
        let notice = device.meter.notice(|| label(&self.systems));
        device.meter.measure(device, notice, groups, || {
            walk_program::launch(
                &device.client,
                count,
                CubeDim::new_1d(width),
                self,
                roster,
                width,
                pace,
            );
        });
    }

    pub fn launch(self, device: &Device, tiling: Tiling) {
        let tiling = tiling.fitted(device, Lanes::Single);
        let groups = tiling.groups();
        let route = tiling.route(device);
        let launcher = tiling.launcher(device, &route);
        let notice = device.meter.notice(|| label(&self.systems));
        let stay = tiling.stay();
        let count = launcher.cube_count();
        let turnout = tiling.turnout(&count);
        let launch = || match route {
            Route::Levels | Route::Counted(_) => walk_tiles::launch(
                &device.client,
                count,
                launcher.cube_dim(),
                self,
                launcher.partitioning_arg(),
                turnout.invited,
                turnout.attendance,
                stay,
            ),
            Route::Bounded { counts, offset } => walk_counted_tiles::launch(
                &device.client,
                count,
                launcher.cube_dim(),
                self,
                launcher.partitioning_arg(),
                counts,
                offset,
                stay,
            ),
        };
        device.meter.measure(device, notice, groups, launch);
    }
}

fn label(systems: &[SystemHandle]) -> String {
    systems
        .iter()
        .map(SystemHandle::label)
        .collect::<Vec<_>>()
        .join(" + ")
}

fn group_count(device: &Device, groups: usize, width: u32) -> CubeCount {
    match u16::try_from(groups) {
        Ok(groups) => CubeCount::Static(u32::from(groups), 1, 1),
        Err(_) => Tiling::whole(groups * width as usize, width)
            .launcher(device, &Route::Levels)
            .cube_count(),
    }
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

impl StageInput {
    fn run(&self, _members: &Members) {
        unexpanded!()
    }

    pub(super) fn run_step(&self, _members: &Members, _at: usize) {
        unexpanded!()
    }

    pub(super) fn release_shared(&self) {
        unexpanded!()
    }

    pub(super) fn seated(&self) -> Members {
        unexpanded!()
    }

    pub(super) fn roster(&self) -> &Roster {
        unexpanded!()
    }

    pub(super) fn settle(&self) {
        unexpanded!()
    }
}

#[derive(Clone)]
pub struct StageInputExpand {
    arguments: Rc<Arguments>,
    systems: Rc<[SystemHandle]>,
    released: Rc<RefCell<Vec<Value>>>,
    seat: Option<Rc<Seat>>,
}

fn shared_declarations(scope: &Scope) -> Vec<DeclareVariableOp> {
    let mut declarations = Vec::new();
    visit_all_ops_of_type::<DeclareVariableOp, _>(
        scope.ctx(),
        &mut declarations,
        scope.state().entry_func.get_operation(),
        |ctx, declarations, declaration| {
            if declaration.addr_space(ctx).0 == AddressSpace::Shared {
                declarations.push(declaration);
            }
        },
    );
    declarations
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
        assert!(
            !frame.writes_shared(scope),
            "instances of {} write a buffer that other instances use",
            label(&self.systems)
        );
        frame.settle(scope);
    }

    pub(super) fn __expand_release_shared_method(&self, scope: &Scope) {
        let entry = scope.state().entry_func.get_entry_block(scope.ctx());
        let mut released = self.released.borrow_mut();
        shared_declarations(scope)
            .into_iter()
            .for_each(|declaration| {
                let memory = declaration.get_result(scope.ctx());
                if !released.contains(&memory) {
                    let operation = declaration.get_operation();
                    operation.unlink(scope.ctx());
                    match released.last().and_then(Value::defining_op) {
                        Some(last) => operation.insert_after(scope.ctx(), last),
                        None => operation.insert_at_front(entry, scope.ctx()),
                    }
                    scope.register(&FreeOp::new(scope.ctx_mut(), memory));
                    released.push(memory);
                }
            });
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

impl CubeType for StageInput {
    type ExpandType = StageInputExpand;
}

impl IntoExpand for StageInputExpand {
    type Expand = Self;

    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}

impl ExpandTypeClone for StageInputExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl PlaceExpand for StageInputExpand {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }

    fn read_place(self, _: &Scope) -> Self {
        self
    }
}

impl CubeDebug for StageInputExpand {}

impl AsRefExpand for StageInputExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for StageInputExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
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
            released: Rc::default(),
            seat,
        }
    }
}

#[cube]
fn walk_group(input: &StageInput, space: &Partitioning, group: &Region, #[comptime] stay: Stay) {
    for unit in group {
        input.run(&Members::of(space, &unit));
    }
    match comptime!(stay) {
        Stay::Once => {}
        Stay::Repeating => sync_cube(),
    }
}

#[cube(launch)]
fn walk_tiles(
    input: StageInput,
    space: Partitioning,
    invited: Invited,
    #[comptime] attendance: Attendance,
    #[comptime] stay: Stay,
) {
    for group in &space {
        match comptime!(attendance) {
            Attendance::Exact => walk_group(&input, &space, &group, stay),
            Attendance::Rounded => {
                if invited.has(&space, &group) {
                    walk_group(&input, &space, &group, stay);
                }
            }
        }
    }
}

#[cube(launch)]
fn walk_counted_tiles(
    input: StageInput,
    space: Partitioning,
    counts: &[u32],
    offset: u32,
    #[comptime] stay: Stay,
) {
    let active = counts[offset as usize] * counts[offset as usize + 1];
    for group in active_walk(&space, active) {
        walk_group(&input, &space, &group, stay);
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

    #[cube]
    fn add(words: &mut Words, row: u32, #[comptime] amount: u32) {
        if row < words.len() {
            let value = words.get(row);
            words.set(row, value + amount);
        }
    }

    #[cube]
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
