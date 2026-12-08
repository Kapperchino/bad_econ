use crate::*;
use bad_econ_compute::storage::rows::word_layout;

word_layout!(
    pub struct DispatchGroups {
        x: u32 => X,
        y: u32 => Y,
        z: u32 => Z,
    }
);

#[cube]
pub fn active(control: &[u32]) -> u32 {
    control[CONSTRUCTED_EVENTS_WORD]
}
