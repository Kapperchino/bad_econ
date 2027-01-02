extern crate self as bad_econ_compute;

pub mod gpu;
pub mod memo;
pub mod parallel;
pub mod storage;
pub mod system;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod threads;

pub use bad_econ_macros::{device_calculation as calculation, device_system as system};
pub use gpu::{capabilities, device::Device, memory::MemoryBudget};

pub use gpu::buffer::GpuBuffer;
pub mod kernel;
pub mod runtime;
