use super::system::Partitioning;
use cubecl::prelude::*;

#[cube]
pub trait GpuPass<Input: CubeType>: Send + Sync + 'static {
    type Output: CubeType;

    fn execute(input: Input, space: &Partitioning) -> Self::Output;
}
