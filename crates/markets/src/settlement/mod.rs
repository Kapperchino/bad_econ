pub use bad_econ_world::columns::{
    INPUT_SLOTS, InputGoods, input_cost_field, input_good_field, input_ticks_field,
};

pub mod batch;
pub mod clearing;
pub(crate) mod events;
pub mod groups;
pub(crate) mod withholding;

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
