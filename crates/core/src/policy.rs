use crate::table::{ColumnId, TableSchema};
use std::{
    any::type_name,
    collections::{BTreeMap, BTreeSet},
};

pub trait Period: 'static {
    const DAYS: u32;
}

pub struct Daily;
impl Period for Daily {
    const DAYS: u32 = 1;
}

pub trait Quantity: 'static {
    const NAME: &'static str;
}

pub trait Metric: 'static {
    const NAME: &'static str;
}

pub trait Policy: 'static {
    const CONSERVED: bool = false;
    const RESETS: bool = false;

    fn register(column: ColumnId, plan: &mut PolicyPlan);
}

pub struct Reset<P> {
    _period: std::marker::PhantomData<P>,
}

pub struct Conserved<Q> {
    _quantity: std::marker::PhantomData<Q>,
}

pub struct Produces<Q> {
    _quantity: std::marker::PhantomData<Q>,
}

pub struct Consumes<Q> {
    _quantity: std::marker::PhantomData<Q>,
}

pub struct Observed<M> {
    _metric: std::marker::PhantomData<M>,
}

pub struct Never;

pub struct Snapshot<S> {
    _state: std::marker::PhantomData<S>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduledReset {
    pub column: ColumnId,
    pub days: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuantityColumns {
    pub held: Vec<ColumnId>,
    pub produced: Vec<ColumnId>,
    pub consumed: Vec<ColumnId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PolicyPlan {
    pub resets: Vec<ScheduledReset>,
    pub conserved: BTreeMap<&'static str, QuantityColumns>,
    pub observed: BTreeMap<&'static str, ColumnId>,
    pub transient: Vec<ColumnId>,
}

impl PolicyPlan {
    pub fn tallied(&self) -> BTreeSet<ColumnId> {
        self.conserved
            .values()
            .flat_map(|columns| [&columns.held, &columns.produced, &columns.consumed])
            .flatten()
            .chain(self.observed.values())
            .copied()
            .collect()
    }

    pub fn of<'a>(schemas: impl IntoIterator<Item = &'a TableSchema>) -> Self {
        let mut plan = Self::default();
        schemas
            .into_iter()
            .flat_map(|schema| &schema.columns)
            .for_each(|column| {
                column
                    .policies
                    .iter()
                    .for_each(|policy| policy.apply(column.id, &mut plan))
            });
        plan
    }
}

impl<P: Period> Policy for Reset<P> {
    const RESETS: bool = true;

    fn register(column: ColumnId, plan: &mut PolicyPlan) {
        plan.resets.push(ScheduledReset {
            column,
            days: P::DAYS,
        });
    }
}

impl<Q: Quantity> Policy for Conserved<Q> {
    const CONSERVED: bool = true;

    fn register(column: ColumnId, plan: &mut PolicyPlan) {
        plan.conserved.entry(Q::NAME).or_default().held.push(column);
    }
}

impl<Q: Quantity> Policy for Produces<Q> {
    fn register(column: ColumnId, plan: &mut PolicyPlan) {
        plan.conserved
            .entry(Q::NAME)
            .or_default()
            .produced
            .push(column);
    }
}

impl<Q: Quantity> Policy for Consumes<Q> {
    fn register(column: ColumnId, plan: &mut PolicyPlan) {
        plan.conserved
            .entry(Q::NAME)
            .or_default()
            .consumed
            .push(column);
    }
}

impl<M: Metric> Policy for Observed<M> {
    fn register(column: ColumnId, plan: &mut PolicyPlan) {
        let previous = plan.observed.insert(M::NAME, column);
        assert!(
            previous.is_none(),
            "metric {} observes two columns",
            M::NAME
        );
    }
}

impl Policy for Snapshot<Never> {
    fn register(column: ColumnId, plan: &mut PolicyPlan) {
        plan.transient.push(column);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PolicyEntry {
    name: &'static str,
    register: fn(ColumnId, &mut PolicyPlan),
}

impl PolicyEntry {
    pub fn of<P: Policy>() -> Self {
        Self {
            name: type_name::<P>(),
            register: P::register,
        }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn apply(&self, column: ColumnId, plan: &mut PolicyPlan) {
        (self.register)(column, plan);
    }
}
