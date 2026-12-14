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
mod key;
mod layout;
mod mirror;
mod reference;
mod schema;

pub use bad_econ_compute::system::{ColumnId, Domain, KeyCount};
pub use cells::{
    Cells, CellsExpand, Holding, Storage, TableInput, TableInputExpand, TableInputLaunch,
};
pub use column::{Column, ColumnLoad};
pub use key::{At, AtExpand, Extents, Key};
pub use layout::{ColumnSpan, TableLayout};
pub use mirror::Mirror;
pub use reference::{Cell, Link, LinksTo, Ref, Unique};
pub use schema::{
    ColumnSchema, Extension, Identity, LinkSchema, Opening, RelationSchema, Removal, Table,
    TableName, TableSchema,
};

pub trait ColumnMarker: 'static {
    type Table: TableName;
    type Value: Column;
    const ID: ColumnId;
}

pub trait Reads<C> {}

pub trait Writes<C>: Reads<C> {}
