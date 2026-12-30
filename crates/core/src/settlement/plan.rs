use crate::{
    list::List,
    play::{Play, Plays},
    stream::FieldMarker,
    system::System,
    table::{LinksTo, TableName},
};
use std::marker::PhantomData;

pub enum Open {}
pub enum Closed {}
pub struct ListedRows<L>(PhantomData<L>);
pub struct PackedRows<L>(PhantomData<L>);
pub struct Pending<Mode, L, Key>(PhantomData<(Mode, L, Key)>);
pub struct Ordered<Mode, L, Key>(PhantomData<(Mode, L, Key)>);

pub type BoxedPlan<'a, From, To> = Plan<From, To, Box<dyn FnOnce(&Play<'_>) + 'a>>;

#[must_use]
pub struct Plan<From, To, F> {
    pub(super) execute: F,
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

pub struct Collective<'p, 'w, From> {
    days: Plays<'p, 'w>,
    state: PhantomData<From>,
}

impl<'p, 'w, From> Collective<'p, 'w, From> {
    pub(super) fn new(days: Plays<'p, 'w>) -> Self {
        Self {
            days,
            state: PhantomData,
        }
    }
}

#[doc(hidden)]
pub fn collectively<'p, 'w, From, To>(
    group: Collective<'p, 'w, From>,
    system: impl Transition<From, To>,
) -> Plan<Collective<'p, 'w, From>, To, impl FnOnce(&Play<'_>)> {
    Plan {
        execute: move |_: &Play<'_>| {
            group.days.run(system);
        },
        states: PhantomData,
    }
}

pub fn order<L, Key>() -> Plan<Open, Ordered<Open, L, Key>, impl FnOnce(&Play<'_>)>
where
    L: List,
    Key: FieldMarker<Record = L::Row, Value: LinksTo<Target: TableName>>,
{
    Plan {
        execute: |day: &Play<'_>| {
            day.line_up::<L, Key>();
        },
        states: PhantomData,
    }
}

impl<From, L: List, F: FnOnce(&Play<'_>)> Plan<From, ListedRows<L>, F> {
    pub fn pack(self) -> Plan<From, PackedRows<L>, impl FnOnce(&Play<'_>)> {
        Plan {
            execute: move |day: &Play<'_>| {
                (self.execute)(day);
                day.pack::<L>();
            },
            states: PhantomData,
        }
    }
}

impl<From, To, F: FnOnce(&Play<'_>)> Plan<From, To, F> {
    pub fn boxed<'a>(self) -> BoxedPlan<'a, From, To>
    where
        F: 'a,
    {
        Plan {
            execute: Box::new(self.execute),
            states: PhantomData,
        }
    }

    pub fn then_each<'w, Next, G: FnOnce(&Play<'_>), D: std::borrow::Borrow<Play<'w>>>(
        self,
        first: (D, Plan<To, Next, G>),
        rest: impl IntoIterator<Item = (D, Plan<To, Next, G>)>,
    ) -> Plan<From, Next, impl FnOnce(&Play<'_>)> {
        Plan {
            execute: move |day: &Play<'_>| {
                (self.execute)(day);
                for (target, step) in std::iter::once(first).chain(rest) {
                    (step.execute)(target.borrow());
                }
            },
            states: PhantomData,
        }
    }

    pub fn also(self, visit: impl FnOnce(&Play<'_>)) -> Plan<From, To, impl FnOnce(&Play<'_>)> {
        Plan {
            execute: move |day: &Play<'_>| {
                (self.execute)(day);
                visit(day);
            },
            states: PhantomData,
        }
    }

    pub fn after<G: FnOnce(&Play<'_>)>(
        self,
        prior: Option<Plan<From, From, G>>,
    ) -> Plan<From, To, impl FnOnce(&Play<'_>)> {
        Plan {
            execute: move |day: &Play<'_>| {
                if let Some(step) = prior {
                    (step.execute)(day);
                }
                (self.execute)(day);
            },
            states: PhantomData,
        }
    }

    pub fn optionally<G: FnOnce(&Play<'_>)>(
        self,
        step: Option<Plan<To, To, G>>,
    ) -> Plan<From, To, impl FnOnce(&Play<'_>)> {
        self.also(move |day| {
            if let Some(next) = step {
                (next.execute)(day);
            }
        })
    }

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
