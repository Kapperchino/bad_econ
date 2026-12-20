pub mod records;
pub mod request;

use bad_econ_domain::demography::PersonIdentity;

pub struct HouseholdFormation {
    pub parent: usize,
    pub household: usize,
    pub person: PersonIdentity,
}
