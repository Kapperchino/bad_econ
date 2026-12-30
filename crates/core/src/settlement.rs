mod plan;

pub use plan::{
    Closed, ListedRows, Open, Ordered, PackedRows, Pending, Plan, Transition, collectively, order,
    step,
};

use crate::{system::System, table::TableName};
use std::marker::PhantomData;

#[doc(hidden)]
pub trait Port: cubecl::prelude::CubeType {
    type Binding: crate::system::SystemParam<ExpandType = Self::ExpandType>;
}

pub trait Route: 'static {
    type Source;
    type Destination;
    type By: TableName;
}

#[doc(hidden)]
pub trait Sends<R: Route>: System {
    type Rows;
}

#[doc(hidden)]
pub trait Receives<R: Route>: System {
    type Rows;
}

#[must_use]
pub struct Debit<R: Route, S: System> {
    pub(crate) system: S,
    route: PhantomData<R>,
}

impl<R: Route, S: Sends<R, Rows = R::Source>> Debit<R, S> {
    #[doc(hidden)]
    pub fn new(system: S) -> Self {
        Self {
            system,
            route: PhantomData,
        }
    }
}

#[must_use]
pub struct Credit<R: Route, S: System> {
    pub(crate) system: S,
    route: PhantomData<R>,
}

impl<R: Route, S: Receives<R, Rows = R::Destination>> Credit<R, S> {
    #[doc(hidden)]
    pub fn new(system: S) -> Self {
        Self {
            system,
            route: PhantomData,
        }
    }
}
