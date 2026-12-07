use crate::domain::codes::word_codes;
use crate::simulation::system::Members;
use crate::simulation::{
    gpu::device::MAX_WORKGROUP_SIZE,
    storage::{
        flags::KernelFaults,
        words::{Ticks, plus},
    },
};
use cubecl::prelude::*;

#[cube]
pub(in crate::simulation) trait TreeStorage: CubeType {
    fn merge(&mut self, destination: usize, source: usize);
}

pub(in crate::simulation) struct WorkgroupTree;

#[cube]
impl WorkgroupTree {
    pub fn planes<T: CubePrimitive>() -> Shared<[T]> {
        let hardware = comptime::hardware_properties().comptime();
        Shared::<[T]>::new_slice(comptime!(
            MAX_WORKGROUP_SIZE.div_ceil(hardware.plane_size_min.max(1)) as usize
        ))
    }

    pub fn lanes<T: CubePrimitive>(value: T, members: &Members) -> Shared<[T]> {
        let mut lanes = Shared::<[T]>::new_slice(MAX_WORKGROUP_SIZE as usize);
        lanes[members.unit as usize] = value;
        lanes
    }

    pub fn reduce<S: TreeStorage>(storage: &mut S, members: &Members) {
        sync_cube();
        let lane = members.unit as usize;
        #[unroll]
        for level in 0..comptime!(MAX_WORKGROUP_SIZE.ilog2()) {
            let stride = members.width >> (level + 1);
            if members.unit < stride {
                storage.merge(lane, lane + stride as usize);
            }
            if stride > 0 {
                sync_cube();
            }
        }
    }

    pub fn inclusive_scan<S: TreeStorage>(storage: &mut S, members: &Members) {
        sync_cube();
        let mut stride = 1u32;
        while stride < members.width {
            let end = (members.unit + 1) * stride * 2 - 1;
            if end < members.width {
                storage.merge(end as usize, (end - stride) as usize);
            }
            sync_cube();
            stride *= 2;
        }
        stride = members.width / 4;
        while stride > 0 {
            let end = (members.unit + 1) * stride * 2 - 1;
            if end + stride < members.width {
                storage.merge((end + stride) as usize, end as usize);
            }
            sync_cube();
            stride /= 2;
        }
    }
}

word_codes! {
    #[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
    pub(in crate::simulation) enum Reduction {
        Sum = 0,
        Minimum = 1 => MINIMUM_WORD,
        Maximum = 2 => MAXIMUM_WORD,
    }
}

#[cube]
pub(in crate::simulation) fn combine<T: Numeric>(
    a: T,
    b: T,
    #[comptime] operation: Reduction,
) -> T {
    match operation {
        Reduction::Sum => a + b,
        Reduction::Minimum => min(a, b),
        Reduction::Maximum => max(a, b),
    }
}

#[derive(CubeType)]
struct WorkgroupValues<T: Numeric> {
    lanes: Shared<[T]>,
    #[cube(comptime)]
    operation: Reduction,
}

#[cube]
impl<T: Numeric> WorkgroupValues<T> {
    fn new(value: T, #[comptime] operation: Reduction, members: &Members) -> Self {
        WorkgroupValues::<T> {
            lanes: WorkgroupTree::lanes::<T>(value, members),
            operation,
        }
    }
}

#[cube]
impl<T: Numeric> TreeStorage for WorkgroupValues<T> {
    fn merge(&mut self, destination: usize, source: usize) {
        self.lanes[destination] = combine::<T>(
            self.lanes[destination],
            self.lanes[source],
            comptime!(self.operation),
        );
    }
}

#[cube]
pub(in crate::simulation) fn reduce<T: Numeric>(
    value: T,
    #[comptime] operation: Reduction,
    members: &Members,
) -> T {
    let mut values = WorkgroupValues::new(value, operation, members);
    WorkgroupTree::reduce::<WorkgroupValues<T>>(&mut values, members);
    let result = values.lanes[0];
    sync_cube();
    result
}

#[derive(CubeType)]
pub(in crate::simulation) struct PrefixSum<T: CubePrimitive = u32> {
    pub inclusive: T,
    pub total: T,
}

#[cube]
pub(in crate::simulation) fn prefix_sum<T: Numeric>(value: T, members: &Members) -> PrefixSum<T> {
    let mut values = WorkgroupValues::new(value, comptime!(Reduction::Sum), members);
    WorkgroupTree::inclusive_scan::<WorkgroupValues<T>>(&mut values, members);
    let result = PrefixSum::<T> {
        inclusive: values.lanes[members.unit as usize],
        total: values.lanes[members.width as usize - 1],
    };
    sync_cube();
    result
}

#[derive(CubeType)]
pub(in crate::simulation) struct WideSum {
    pub value: u64,
    pub overflow: u32,
}

#[derive(CubeType)]
pub(in crate::simulation) struct WideSumTree {
    pub values: Shared<[u64]>,
    pub flags: Shared<[u32]>,
}

#[cube]
impl WideSumTree {
    pub fn new(value: u64, flags: u32, members: &Members) -> Self {
        WideSumTree {
            values: WorkgroupTree::lanes::<u64>(value, members),
            flags: WorkgroupTree::lanes::<u32>(flags, members),
        }
    }
}

#[cube]
impl TreeStorage for WideSumTree {
    fn merge(&mut self, destination: usize, source: usize) {
        let previous = self.values[destination];
        let sum = previous + self.values[source];
        self.flags[destination] |= self.flags[source] | u32::cast_from(sum < previous);
        self.values[destination] = sum;
    }
}

#[cube]
pub(in crate::simulation) fn sum_wide(value: u64, members: &Members) -> WideSum {
    let mut tree = WideSumTree::new(value, 0, members);
    WorkgroupTree::reduce::<WideSumTree>(&mut tree, members);
    let result = WideSum {
        value: tree.values[0],
        overflow: tree.flags[0],
    };
    sync_cube();
    result
}

#[derive(CubeType)]
pub(in crate::simulation) struct TickTree {
    pub values: Shared<[Ticks]>,
    pub faults: KernelFaults,
}

#[cube]
impl TreeStorage for TickTree {
    fn merge(&mut self, destination: usize, source: usize) {
        let sum = plus(self.values[destination], self.values[source]);
        self.values[destination] = sum.value;
        self.faults.insert(sum.faults);
    }
}

#[cube]
impl TickTree {
    pub fn new(value: Ticks, members: &Members) -> Self {
        TickTree {
            values: WorkgroupTree::lanes::<Ticks>(value, members),
            faults: KernelFaults::none(),
        }
    }
}
