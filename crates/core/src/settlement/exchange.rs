use super::{Collective, Exchange, Plan};
use crate::{
    list::Listed,
    operator::MatchedTrades,
    parameters,
    parameters::Parameters,
    play::Play,
    stream::{Record, StreamStore},
    system::System,
    table::TableName,
};
use anyhow::{Context, Result};
use cubecl::prelude::KernelBuilder;
use std::{collections::BTreeSet, marker::PhantomData, ptr};

pub struct Issued<E>(PhantomData<E>);
pub struct Paid<E>(PhantomData<E>);

#[doc(hidden)]
pub trait Issues<E: Exchange>: System {
    type Rows;
}

#[doc(hidden)]
pub trait ReceivesSales<E: Exchange>: System {
    type Rows;
}

#[must_use]
pub struct Issue<E: Exchange, S> {
    system: S,
    exchange: PhantomData<E>,
}

#[must_use]
pub struct Sales<E: Exchange, S> {
    system: S,
    exchange: PhantomData<E>,
}

impl<E: Exchange, S: Issues<E, Rows = Listed<E::Source>>> Issue<E, S> {
    #[doc(hidden)]
    pub fn new(system: S) -> Self {
        Self {
            system,
            exchange: PhantomData,
        }
    }
}

impl<E: Exchange, S: System> Issue<E, S> {
    pub fn pair<C: System>(self, sales: Sales<E, C>) -> Batch<E, S, C> {
        Batch { issue: self, sales }
    }
}

impl<E: Exchange, S: ReceivesSales<E, Rows = E::Seller>> Sales<E, S> {
    #[doc(hidden)]
    pub fn new(system: S) -> Self {
        Self {
            system,
            exchange: PhantomData,
        }
    }
}

pub enum Service {
    Shared,
    Individual,
}

pub struct Desk<'p, 'w, M> {
    pub day: &'p Play<'w>,
    pub trades: MatchedTrades,
    pub first_buyer: u32,
    pub item: M,
    pub service: Service,
}

#[parameters]
pub(super) struct AccountMap {
    accounts: u32,
    first_seller: u32,
    sellers: u32,
    first_buyer: u32,
    buyers: u32,
}

impl AccountMap {
    fn of<E: Exchange, M>(desk: &Desk<'_, '_, M>) -> Result<Self> {
        let world = desk.day.world();
        let sellers = world.table(E::Seller::NAME);
        let accounts = world.table(E::Account::NAME).rows;
        let first = desk.first_buyer as usize;
        let count = u32::try_from(desk.trades.rows().capacity)?;
        let words = StreamStore::raw_words(E::Row::WORDS, count.max(1) as usize);
        u32::try_from(words).context("invoice words exceed the device address space")?;
        u32::try_from(accounts)?
            .checked_mul(2)
            .context("account tallies exceed the device address space")?;
        match (
            sellers.origin.checked_add(sellers.rows),
            first.checked_add(desk.trades.buyers),
        ) {
            (Some(end), Some(past)) if end <= accounts && past <= accounts => Ok(Self {
                accounts: accounts.try_into()?,
                first_seller: sellers.origin.try_into()?,
                sellers: sellers.rows.try_into()?,
                first_buyer: desk.first_buyer,
                buyers: desk.trades.buyers.try_into()?,
            }),
            _ => Err(anyhow::anyhow!("market rows exceed their account table")),
        }
    }
}

pub struct Grouped<'a, 'p, 'w, E: Exchange, M> {
    pub first: &'a Desk<'p, 'w, M>,
    pub rest: &'a [&'a Desk<'p, 'w, M>],
    pub days: Collective<'p, 'w, Issued<E>>,
}

#[must_use]
pub struct Batch<E: Exchange, S, C> {
    issue: Issue<E, S>,
    sales: Sales<E, C>,
}

impl<E: Exchange, S: System, C: System> Batch<E, S, C> {
    pub fn settle<'p, 'w: 'p, M, R, G, I>(
        self,
        desks: Vec<Desk<'p, 'w, M>>,
        inspect: impl FnOnce() -> Result<R>,
        shared: impl FnOnce(
            Grouped<'_, 'p, 'w, E, M>,
        ) -> Plan<Collective<'p, 'w, Issued<E>>, Paid<E>, G>,
        individual: impl Fn(&M) -> Plan<Issued<E>, Paid<E>, I>,
    ) -> Result<R>
    where
        G: FnOnce(&Play<'_>),
        I: FnOnce(&Play<'_>),
    {
        let mut seen = BTreeSet::new();
        desks
            .iter()
            .all(|desk| !desk.day.issued::<E>() && seen.insert(ptr::from_ref(desk.day)))
            .then_some(())
            .context("a settlement batch repeats a play")?;
        let mappings = desks
            .iter()
            .map(AccountMap::of::<E, M>)
            .collect::<Result<Vec<_>>>()?;
        for (desk, mapping) in desks.iter().zip(mappings) {
            desk.day.mark_issued::<E>();
            desk.day.lend::<AccountMap>(move || mapping.launch());
            desk.day.hand_over::<E::Source>(desk.trades.rows());
        }
        Play::together(desks.iter().map(|desk| desk.day)).run(self.issue.system);
        let inspected = inspect()?;
        let together = desks
            .iter()
            .filter(|desk| matches!(desk.service, Service::Shared))
            .collect::<Vec<_>>();
        if let Some((&first, rest)) = together.split_first() {
            let days = Collective::new(Play::together(together.iter().map(|desk| desk.day)));
            let debit = shared(Grouped { first, rest, days });
            (debit.execute)(first.day);
        }
        for desk in desks {
            if let Service::Individual = desk.service {
                let debit = individual(&desk.item);
                (debit.execute)(desk.day);
            }
            desk.day.run(self.sales.system.clone());
        }
        Ok(inspected)
    }
}
