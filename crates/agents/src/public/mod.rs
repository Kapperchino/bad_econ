pub mod census;
pub mod earner;
pub mod medicine;
pub mod roll;
pub mod treasury;

use bad_econ_compute::system::SystemSet;

fn systems() -> SystemSet {
    SystemSet::within(module_path!())
}
