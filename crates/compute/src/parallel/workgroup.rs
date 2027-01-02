use crate::system::Members;
use crate::{
    gpu::device::MAX_WORKGROUP_SIZE,
    storage::{
        flags::KernelFaults,
        words::{Ticks, plus},
    },
};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_words::codes::word_codes;

#[device_fn]
pub trait TreeStorage: KernelType {
    fn merge(&mut self, destination: usize, source: usize);
}

pub struct WorkgroupTree;

#[device_fn]
impl WorkgroupTree {
    pub fn planes<T: ShaderPrimitive>() -> Shared<[T]> {
        let hardware = comptime::hardware_properties().comptime();
        Shared::<[T]>::new_slice(comptime!(
            MAX_WORKGROUP_SIZE.div_ceil(hardware.plane_size_min.max(1)) as usize
        ))
    }

    pub fn lanes<T: ShaderPrimitive>(value: T, members: &Members) -> Shared<[T]> {
        let mut lanes = Shared::<[T]>::new_slice(MAX_WORKGROUP_SIZE as usize);
        lanes[members.unit as usize] = value;
        lanes
    }

    pub fn reduce<S: TreeStorage>(storage: &mut S, members: &Members) {
        sync_group();
        let lane = members.unit as usize;
        #[unroll]
        for level in 0..comptime!(MAX_WORKGROUP_SIZE.ilog2()) {
            let stride = members.width >> (level + 1);
            if members.unit < stride {
                storage.merge(lane, lane + stride as usize);
            }
            if stride > 0 {
                sync_group();
            }
        }
    }

    pub fn inclusive_scan<S: TreeStorage>(storage: &mut S, members: &Members) {
        sync_group();
        let mut stride = 1u32;
        while stride < members.width {
            let end = (members.unit + 1) * stride * 2 - 1;
            if end < members.width {
                storage.merge(end as usize, (end - stride) as usize);
            }
            sync_group();
            stride *= 2;
        }
        stride = members.width / 4;
        while stride > 0 {
            let end = (members.unit + 1) * stride * 2 - 1;
            if end + stride < members.width {
                storage.merge((end + stride) as usize, end as usize);
            }
            sync_group();
            stride /= 2;
        }
    }
}

word_codes! {
    #[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
    pub enum Reduction {
        Sum = 0,
        Minimum = 1 => MINIMUM_WORD,
        Maximum = 2 => MAXIMUM_WORD,
    }
}

#[device_fn]
pub(crate) fn combine<T: Numeric>(a: T, b: T, #[comptime] operation: Reduction) -> T {
    match operation {
        Reduction::Sum => a + b,
        Reduction::Minimum => min(a, b),
        Reduction::Maximum => max(a, b),
    }
}

#[derive(KernelType)]
struct WorkgroupValues<T: Numeric> {
    lanes: Shared<[T]>,
    #[fixed]
    operation: Reduction,
}

#[device_fn]
impl<T: Numeric> WorkgroupValues<T> {
    fn new(value: T, #[comptime] operation: Reduction, members: &Members) -> Self {
        WorkgroupValues::<T> {
            lanes: WorkgroupTree::lanes::<T>(value, members),
            operation,
        }
    }
}

#[device_fn]
impl<T: Numeric> TreeStorage for WorkgroupValues<T> {
    fn merge(&mut self, destination: usize, source: usize) {
        self.lanes[destination] = combine::<T>(
            self.lanes[destination],
            self.lanes[source],
            comptime!(self.operation),
        );
    }
}

#[device_fn]
pub fn reduce<T: Numeric>(value: T, #[comptime] operation: Reduction, members: &Members) -> T {
    let mut values = WorkgroupValues::new(value, operation, members);
    WorkgroupTree::reduce::<WorkgroupValues<T>>(&mut values, members);
    let result = values.lanes[0];
    sync_group();
    result
}

#[derive(KernelType)]
pub struct PrefixSum<T: ShaderPrimitive = u32> {
    pub inclusive: T,
    pub total: T,
}

#[device_fn]
pub fn prefix_sum<T: Numeric>(value: T, members: &Members) -> PrefixSum<T> {
    let mut values = WorkgroupValues::new(value, comptime!(Reduction::Sum), members);
    WorkgroupTree::inclusive_scan::<WorkgroupValues<T>>(&mut values, members);
    let result = PrefixSum::<T> {
        inclusive: values.lanes[members.unit as usize],
        total: values.lanes[members.width as usize - 1],
    };
    sync_group();
    result
}

#[derive(KernelType)]
pub struct TickTree {
    pub values: Shared<[Ticks]>,
    pub faults: KernelFaults,
}

#[device_fn]
impl TreeStorage for TickTree {
    fn merge(&mut self, destination: usize, source: usize) {
        let sum = plus(self.values[destination], self.values[source]);
        self.values[destination] = sum.value;
        self.faults.insert(sum.faults);
    }
}

#[device_fn]
impl TickTree {
    pub fn new(value: Ticks, members: &Members) -> Self {
        TickTree {
            values: WorkgroupTree::lanes::<Ticks>(value, members),
            faults: KernelFaults::none(),
        }
    }
}
