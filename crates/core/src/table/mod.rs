macro_rules! phantom_copy {
    ($value:ident, $expand:ident) => {
        impl<T: 'static> Clone for $value<T> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<T: 'static> Copy for $value<T> {}

        impl<T: 'static> Clone for $expand<T> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<T: 'static> Copy for $expand<T> {}
    };
}
pub(crate) use phantom_copy;

mod cells;
mod column;
mod flags;
mod key;
mod lattice;
mod layout;
mod mirror;
mod part;
mod reference;
mod schema;
#[cfg(test)]
mod tests;
mod vector;

pub use bad_econ_compute::{
    storage::words::{narrowed, native},
    system::{ColumnId, Domain, KeyCount},
};
pub use cells::{
    Cells, CellsExpand, Holding, Marking, PastInput, PastInputExpand, PastInputLaunch, Pick,
    PickExpand, Storage, Strand, StrandExpand, TableInput, TableInputExpand, TableInputLaunch,
};
pub use column::{Amount, Column, ColumnLoad, Measure};
pub use flags::{DirtyRows, Flags, FlagsExpand};
pub use key::{At, AtExpand, Extents, Key, KeySet, Subset};
pub use lattice::{Lattice, LatticeExpand, LatticeShape, Reaching, Surrounding};
pub(crate) use layout::span_word;
pub use layout::{ColumnSpan, TableLayout, Unlisted, Width, amount_at, cell_word, set_amount_at};
pub use mirror::Mirror;
pub use part::{
    SeatingInput, SeatingInputExpand, SeatingInputLaunch, SeatingTerms, SeatingTermsLaunch,
    SeatsExhausted,
};
pub use reference::{Cell, Link, LinksTo, Ref, RefExpand, Unique};
pub use schema::{
    ColumnSchema, Extension, Identity, LinkSchema, Opening, PartSchema, RelationSchema, Removal,
    Run, Share, Table, TableName, TableSchema, column_of,
};
pub use vector::{Spot, SpotExpand, Vec2, Vec2Expand, Vec3, Vec3Expand};

pub trait ColumnMarker: 'static {
    type Table: TableName;
    type Value: Column;
    const ID: ColumnId;
}

#[macro_export]
macro_rules! write_role {
    ($visibility:vis $role:ident, $($column:path),+ $(,)?) => {
        $visibility enum $role {}
        $(
            impl $crate::table::Reads<$column> for $role {}
            impl $crate::table::Writes<$column> for $role {}
        )+
    };
}

pub trait Reads<C> {}

pub trait Writes<C>: Reads<C> {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Traced;

impl<C> Reads<C> for Traced {}

impl<C> Writes<C> for Traced {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Reading;

impl<C> Reads<C> for Reading {}
