use super::{firm_reserve, shares::SHARE_UNITS};
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    storage::{codes::code_word, flags::KernelFaults, layout::LOW_WORD, words::*},
};
use bad_econ_core::{
    Ticks,
    fault::{ArithmeticOverflow, ArithmeticUnderflow, Faults},
    index::Partition,
    system, table,
    table::Ref,
    world::TableStore,
};
use bad_econ_domain::{
    Identity, Statute,
    enterprise::{EstateStatus, Ownership},
    legislation::SETTING_SCALE,
};
use bad_econ_world::{
    host::{Books, InvalidCoordinate, raise},
    policy::POLICY_SCALE,
    tables::{Actor, ActorRow, Actors, actor},
};
use cubecl::prelude::*;
use std::collections::HashMap;

#[table]
pub struct Share {
    firm: Ref<Actor>,
    holder: Ref<Actor>,
    units: u32,
    payment: Ticks,
}

enum IdentityIndex<'a> {
    Ordered(&'a [Identity]),
    Unordered(HashMap<Identity, usize>),
}

impl<'a> IdentityIndex<'a> {
    fn new(identities: &'a [Identity]) -> Self {
        match identities.is_sorted() {
            true => Self::Ordered(identities),
            false => Self::Unordered(
                identities
                    .iter()
                    .enumerate()
                    .map(|(index, &identity)| (identity, index))
                    .collect(),
            ),
        }
    }

    fn actor(&self, identity: Identity) -> Option<usize> {
        match self {
            Self::Ordered(identities) => identities.binary_search(&identity).ok(),
            Self::Unordered(identities) => identities.get(&identity).copied(),
        }
    }
}

struct ShareAccount {
    firm: u32,
    holder: u32,
    units: u32,
}

#[derive(Clone)]
pub struct OwnershipRuntime {
    shares: TableStore,
}

impl OwnershipRuntime {
    pub fn new<'a>(
        device: &Device,
        identities: &[Identity],
        ownership: impl IntoIterator<Item = &'a Ownership>,
    ) -> Result<Self> {
        let actors = IdentityIndex::new(identities);
        let accounts = ownership
            .into_iter()
            .flat_map(|ownership| {
                ownership
                    .shares
                    .iter()
                    .map(move |share| (ownership.firm, share))
            })
            .map(|(firm, share)| {
                Ok(ShareAccount {
                    firm: u32::try_from(actors.actor(firm).context("missing ownership firm")?)?,
                    holder: u32::try_from(
                        actors
                            .actor(share.household)
                            .context("missing shareholder")?,
                    )?,
                    units: share.units,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            shares: TableStore::filled::<Share, ShareMirror, _>(
                device,
                &accounts,
                |shares, row, account| {
                    shares.set_firm(row, account.firm);
                    shares.set_holder(row, account.holder);
                    shares.set_units(row, account.units);
                },
            ),
        })
    }

    pub fn tables(&self) -> [TableStore; 1] {
        [self.shares.clone()]
    }
}

#[system(over = Share)]
#[access(
    reads(
        firm,
        holder,
        units,
        Actor::business_closing_cash,
        Actor::business_opening_cash,
        Actor::cash,
        Actor::estate_settled,
        Actor::operating_reserve
    ),
    writes(payment),
    faults(ArithmeticOverflow, InvalidCoordinate)
)]
pub fn declare_dividends(mut row: ShareRow, books: Books, actors: Actors, mut faults: Faults) {
    let firm = actors.at(row.firm());
    let mut raised = KernelFaults::none();
    let reserve = firm_reserve(
        &books.config,
        books.actors.kind(firm.id().row()),
        firm.operating_reserve(),
    );
    let profit = positive(firm.business_closing_cash(), firm.business_opening_cash());
    let distributed = ratio(
        minimum(profit, positive(firm.cash(), reserve)),
        books.config.distribution_rate,
        POLICY_SCALE,
    )
    .accumulate(&mut raised);
    let payment = ratio(distributed, row.units(), SHARE_UNITS).accumulate(&mut raised);
    let estate = actors.at(row.holder()).estate_settled().extract(LOW_WORD);
    row.set_payment(select(
        estate == code_word::<EstateStatus>(EstateStatus::Unclaimed),
        zero(),
        payment,
    ));
    raise(&mut faults, raised);
}

#[system(over = Actor)]
#[access(
    reads(Share::payment),
    writes(cash),
    index(Partition<share::holder>, Partition<share::firm>),
    faults(ArithmeticOverflow, ArithmeticUnderflow)
)]
pub fn distribute_dividends(
    mut row: ActorRow,
    shares: Shares,
    received: Partition<share::holder>,
    issued: Partition<share::firm>,
) {
    let actor = row.id().row();
    for at in 0..received.count(actor) {
        row.add_cash(shares.at(received.nth(actor, at)).payment());
    }
    for at in 0..issued.count(actor) {
        row.sub_cash(shares.at(issued.nth(actor, at)).payment());
    }
}

#[system(over = Actor)]
#[access(
    reads(business_opening_cash),
    writes(business_closing_cash, cash, public_funds, public_revenue),
    faults(ArithmeticOverflow, ArithmeticUnderflow)
)]
pub fn levy_corporate_tax(mut row: ActorRow, books: Books, mut faults: Faults) {
    let firm = row.id().row();
    let mut raised = KernelFaults::none();
    let closing = row.business_closing_cash();
    let profit = positive(closing, row.business_opening_cash());
    let due = ratio(
        profit,
        books.config.statutes.setting(Statute::CorporateTax),
        SETTING_SCALE,
    )
    .accumulate(&mut raised);
    let tax = select(
        books.actors.kind(firm).is_household(),
        zero(),
        minimum(due, row.cash()),
    );
    row.sub_cash(tax);
    row.add_public_funds(tax);
    row.add_public_revenue(tax);
    row.set_business_closing_cash(minus(closing, tax));
    raise(&mut faults, raised);
}
