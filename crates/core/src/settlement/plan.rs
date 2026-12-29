use crate::{
    list::List,
    play::Play,
    stream::FieldMarker,
    system::System,
    table::{LinksTo, TableName},
};
use std::marker::PhantomData;

pub enum Open {}
pub enum Closed {}
pub struct Pending<Mode, L, Key>(PhantomData<(Mode, L, Key)>);
pub struct Ordered<Mode, L, Key>(PhantomData<(Mode, L, Key)>);

#[must_use]
pub struct Plan<From, To, F> {
    execute: F,
    states: PhantomData<fn(From) -> To>,
}

#[doc(hidden)]
pub trait Transition<From, To>: System {}

#[doc(hidden)]
pub fn step<From, To>(system: impl Transition<From, To>) -> Plan<From, To, impl FnOnce(&Play<'_>)> {
    Plan {
        execute: move |day: &Play<'_>| {
            day.run(system);
        },
        states: PhantomData,
    }
}

impl<From, To, F: FnOnce(&Play<'_>)> Plan<From, To, F> {
    pub fn then<Next, G: FnOnce(&Play<'_>)>(
        self,
        next: Plan<To, Next, G>,
    ) -> Plan<From, Next, impl FnOnce(&Play<'_>)> {
        Plan {
            execute: move |day: &Play<'_>| {
                (self.execute)(day);
                (next.execute)(day);
            },
            states: PhantomData,
        }
    }
}

impl<From, Mode, L, Key, F> Plan<From, Pending<Mode, L, Key>, F>
where
    F: FnOnce(&Play<'_>),
    L: List,
    Key: FieldMarker<Record = L::Row, Value: LinksTo<Target: TableName>>,
{
    pub fn line_up(self) -> Plan<From, Ordered<Mode, L, Key>, impl FnOnce(&Play<'_>)> {
        Plan {
            execute: move |day: &Play<'_>| {
                (self.execute)(day);
                day.line_up::<L, Key>();
            },
            states: PhantomData,
        }
    }
}

impl<F: FnOnce(&Play<'_>)> Plan<Open, Closed, F> {
    pub fn run(self, day: &Play<'_>) {
        (self.execute)(day);
    }
}
