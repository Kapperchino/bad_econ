use crate::*;
use bad_econ_domain::{
    CommercialAccount,
    enterprise::{CommercialNetworks, EnterpriseState},
};

pub mod brokerage;
pub mod desks;
pub mod relationships;
pub mod visits;

pub(crate) use desks::capacity;
pub use desks::open_desks;
pub use relationships::{AddressBook, Connection, Trade};
