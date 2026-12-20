extern crate self as bad_econ_core;

pub mod fault;
pub mod filter;
pub mod gift;
pub mod index;
pub mod list;
pub mod memory;
pub mod near;
pub mod operator;
pub mod overall;
pub mod parameters;
pub mod pipeline;
pub mod play;
pub mod policy;
pub mod prelude;
pub mod schedule;
pub mod state;
pub mod stream;
pub mod system;
pub mod table;
pub mod tally;
pub mod world;

pub use bad_econ_compute::storage::words::Ticks;
pub use bad_econ_macros::{extension, filter, parameters, record, relation, states, system, table};
