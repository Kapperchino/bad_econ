#[macro_export]
macro_rules! enumerated {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($(#[$variant_meta:meta])* $variant:ident $(= $value:expr)?),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis enum $name {
            $($(#[$variant_meta])* $variant $(= $value)?),+
        }

        impl $name {
            pub const ALL: [Self; [$($name::$variant),+].len()] = [$($name::$variant),+];
        }
    };
}

pub mod arithmetic;
pub mod cli;
pub mod domain;
pub mod ledger;
pub mod runtime;
#[cfg(feature = "compute")]
pub mod simulation;
#[cfg(feature = "viewer")]
pub mod viewer;

#[cfg(test)]
extern crate self as bad_econ;
#[cfg(test)]
#[path = "../tests/integration.rs"]
mod tests;
