mod haulage;
mod road;
mod roads;

pub use road::*;
pub use roads::Roads;

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
