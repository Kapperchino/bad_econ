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
use bad_econ_world::kinds::{Kind, KindExpand};
use bad_econ_world::posting::Payment as CashPayment;
use bad_econ_world::{
    configuration::EconomyConfig,
    host::{InvalidCoordinate, raise},
    policy::POLICY_SCALE,
    tables::{Actor, ActorRow, Actors, Profiles, actor, profile},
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

pub fn shares<'a>(
    device: &Device,
    identities: &[Identity],
    ownership: impl IntoIterator<Item = &'a Ownership>,
) -> Result<TableStore> {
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
    Ok(TableStore::filled::<Share, ShareMirror, _>(
        device,
        &accounts,
        |shares, row, account| {
            shares.set_firm(row, account.firm);
            shares.set_holder(row, account.holder);
            shares.set_units(row, account.units);
        },
    ))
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
        Actor::operating_reserve,
        Profile::establishments,
        Profile::kind
    ),
    writes(payment),
    faults(ArithmeticOverflow, InvalidCoordinate)
)]
pub fn declare_dividends(
    mut row: ShareRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut faults: Faults,
) {
    let firm = actors.at(row.firm());
    let mut raised = KernelFaults::none();
    let profile = profiles.at(Ref::beside(firm.id()));
    let reserve = firm_reserve(
        &config,
        profile.kind(),
        profile.firms(),
        firm.operating_reserve(),
    );
    let profit = positive(firm.business_closing_cash(), firm.business_opening_cash());
    let distributed = ratio(
        minimum(profit, positive(firm.cash(), reserve)),
        config.distribution_rate,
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
pub fn distribute_dividends(
    mut row: ActorRow,
    shares: Shares,
    received: Partition<share::holder>,
    issued: Partition<share::firm>,
) {
    let actor = row.id().row();
    for at in 0..received.count(actor) {
        CashPayment::of(shares.at(received.nth(actor, at)).payment()).credit(&mut row);
    }
    for at in 0..issued.count(actor) {
        CashPayment::of(shares.at(issued.nth(actor, at)).payment()).debit(&mut row);
    }
}

#[system(over = Actor)]
#[access(
    reads(business_opening_cash, Profile::kind),
    writes(business_closing_cash, cash, public_funds, public_revenue),
    faults(ArithmeticOverflow, ArithmeticUnderflow)
)]
pub fn levy_corporate_tax(
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut faults: Faults,
) {
    let mut raised = KernelFaults::none();
    let closing = row.business_closing_cash();
    let profit = positive(closing, row.business_opening_cash());
    let due = ratio(
        profit,
        config.statutes.setting(Statute::CorporateTax),
        SETTING_SCALE,
    )
    .accumulate(&mut raised);
    let tax = select(
        profiles.at(Ref::beside(row.id())).kind().is_household(),
        zero(),
        minimum(due, row.cash()),
    );
    bad_econ_world::posting::tax(&mut row, tax);
    row.set_business_closing_cash(minus(closing, tax));
    raise(&mut faults, raised);
}
