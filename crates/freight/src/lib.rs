pub mod prelude;
pub mod transport {
    pub use bad_econ_cartage as cartage;
    pub use bad_econ_world::transport::*;
    pub mod railway;
}

pub use bad_econ_world::{
    buffers, columns, configuration, dispatch, firms, flags, parameters, scratch, spatial,
    subsystem, world,
};
pub use prelude::*;
pub use transport::railway::Railways;

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
