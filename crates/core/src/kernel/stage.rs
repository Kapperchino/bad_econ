use super::{
    argument::{Arguments, BoundArgument, CompiledArgument},
    system::SystemHandle,
};
use bad_econ_compute::{
    Device,
    system::{
        Binder, Kernel, Members, MembersExpand, Partitioning, PartitioningExpand, System, Tiling,
    },
};
use cubecl::{prelude::*, unexpanded};
use std::rc::Rc;

pub struct Stage {
    arguments: Vec<BoundArgument>,
    systems: Vec<SystemHandle>,
}

impl Stage {
    pub fn new(systems: impl IntoIterator<Item = SystemHandle>) -> Self {
        Self {
            arguments: Vec::new(),
            systems: systems.into_iter().collect(),
        }
    }

    pub fn bind(mut self, argument: BoundArgument) -> Self {
        let bound = self
            .arguments
            .iter()
            .any(|bound| bound.key() == argument.key());
        self.arguments.extend((!bound).then_some(argument));
        self
    }

    pub fn launch(self, device: &Device, tiling: Tiling) {
        StageKernel::launch_tiled(device, tiling, |_| self);
    }

    pub fn launch_threads(
        self,
        device: &Device,
        tiling: Tiling,
        bind: impl FnOnce(&Binder<'_>) -> Vec<BoundArgument>,
    ) {
        StageKernel::launch_tiled(device, tiling, |binder| {
            bind(binder).into_iter().fold(self, Self::bind)
        });
    }

    pub fn launch_whole(
        self,
        device: &Device,
        tiling: Tiling,
        bind: impl FnOnce(&Binder<'_>) -> Vec<BoundArgument>,
    ) {
        WholeKernel::launch_tiled(device, tiling, |binder| {
            bind(binder).into_iter().fold(self, Self::bind)
        });
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StagePlan {
    arguments: Vec<CompiledArgument>,
    systems: Vec<SystemHandle>,
}

pub struct StageInput;

impl StageInput {
    fn run(&self, _members: &Members) {
        unexpanded!()
    }

    fn run_whole(&self, _space: &Partitioning) {
        unexpanded!()
    }
}

#[derive(Clone)]
pub struct StageInputExpand {
    arguments: Rc<Arguments>,
    systems: Rc<[SystemHandle]>,
}

impl StageInputExpand {
    fn __expand_run_method(&self, scope: &Scope, members: &MembersExpand) {
        self.systems
            .iter()
            .for_each(|system| system.expand(scope, &self.arguments, members));
    }

    fn __expand_run_whole_method(&self, scope: &Scope, space: &PartitioningExpand) {
        self.systems
            .iter()
            .for_each(|system| system.expand_whole(scope, &self.arguments, space));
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
            arguments: stage
                .arguments
                .into_iter()
                .map(|argument| argument.register(launcher))
                .collect(),
            systems: stage.systems,
        }
    }

    fn expand(plan: &StagePlan, builder: &mut KernelBuilder) -> StageInputExpand {
        StageInputExpand {
            arguments: Rc::new(Arguments::expand(&plan.arguments, builder)),
            systems: plan.systems.clone().into(),
        }
    }
}

struct WholeKernel;

#[cube]
impl Kernel for WholeKernel {
    type Input = StageInput;

    fn execute(input: StageInput, space: &Partitioning) {
        input.run_whole(space);
    }
}

struct StageKernel;

#[cube]
impl Kernel for StageKernel {
    type Input = StageInput;

    fn execute(input: StageInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                input.run(&members);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::SystemBody;
    use anyhow::Result;
    use bad_econ_compute::{
        storage::tiles::Words,
        system::{AsBufferArg, ITEMS},
        testing::device,
    };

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
            Stage::new(steps.iter().copied().map(SystemHandle::new))
                .bind(BoundArgument::new::<Words>("rows", words.buffer_arg()))
                .launch(&device, Tiling::whole(ITEMS, ROWS, device.workgroup()));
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
