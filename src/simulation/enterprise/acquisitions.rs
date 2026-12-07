use super::{assets::SiteBook, reserve_floor, shares::ProRata};
use crate::simulation::registry::request::{Request, RequestWord};
use crate::{
    arithmetic::add,
    domain::{
        AssignedRow, Field, Identity, Row, Scenario, State,
        company::{AcquisitionScope, BusinessLine, Company, CompanySize, OwnerStubbornness},
        enterprise::{EnterpriseModel, EnterpriseState, Ownership},
    },
};
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct CompanyFounders(BTreeMap<Identity, Identity>);

impl CompanyFounders {
    pub fn company(&self, site: Identity) -> Identity {
        self.0.get(&site).copied().unwrap_or(site)
    }
}

impl From<BTreeMap<Identity, Identity>> for CompanyFounders {
    fn from(founders: BTreeMap<Identity, Identity>) -> Self {
        Self(founders)
    }
}

fn closed(state: &State, site: usize) -> bool {
    state.get(Field::EnterpriseStatus, site) == u64::from(EnterpriseState::Closed)
}

struct TargetValue {
    assets: i128,
    profit: i128,
}

impl TargetValue {
    fn new(state: &State, sites: &[usize]) -> Self {
        sites.iter().fold(
            Self {
                assets: 0,
                profit: 0,
            },
            |value, &site| {
                let capacity = match closed(state, site) {
                    true => 0,
                    false => i128::from(state.actors.at(site).capacity),
                };
                Self {
                    assets: value.assets + SiteBook::read(state, site).acquisition_assets(capacity),
                    profit: value.profit
                        + (i128::from(state.get(Field::BusinessClosingCash, site))
                            - i128::from(state.get(Field::BusinessOpeningCash, site))),
                }
            },
        )
    }

    fn agreed_price(&self, available: u64, stubbornness: OwnerStubbornness) -> Option<u64> {
        let assets = self.assets.max(1);
        let bid = i128::from(available).min(assets + self.profit.max(0) * 7);
        let ask = (assets * i128::from(1500 + stubbornness.per_mille()) / 2000 + self.profit * 30)
            .max(assets / 2)
            .max(1);
        (bid >= ask).then_some(bid as u64)
    }
}

#[derive(Default)]
struct Holdings {
    sites: Vec<usize>,
    size: CompanySize,
    lines: BTreeSet<BusinessLine>,
}

impl Holdings {
    fn add(&mut self, state: &State, site: usize) {
        self.sites.push(site);
        if !closed(state, site) {
            let actor = state.actors.at(site);
            let line = state
                .code::<EnterpriseModel>(site)
                .and_then(|model| BusinessLine::from_site(actor.kind, model))
                .expect("audited enterprise");
            self.size.count_site(actor.capacity);
            self.lines.insert(line);
        }
    }

    fn permits(&self, target: &Self) -> bool {
        match self.size.acquisition_scope() {
            AcquisitionScope::ExistingLines => target.lines.is_subset(&self.lines),
            AcquisitionScope::MayDiversify => true,
        }
    }
}

struct CompanyIndex {
    actors: BTreeMap<Identity, usize>,
    ownership: BTreeMap<Identity, usize>,
    founders: CompanyFounders,
    holdings: BTreeMap<Identity, Holdings>,
}

impl CompanyIndex {
    fn new(state: &State) -> Self {
        let founders = CompanyFounders::from(state.company_founders());
        let holdings = state.actors.firm_indices().fold(
            BTreeMap::<_, Holdings>::new(),
            |mut holdings, row| {
                holdings
                    .entry(founders.company(state.actors.at(row).identity))
                    .or_default()
                    .add(state, row);
                holdings
            },
        );
        Self {
            actors: state
                .actors
                .iter()
                .enumerate()
                .map(|(row, actor)| (actor.identity, row))
                .collect(),
            ownership: state
                .ownership
                .iter()
                .enumerate()
                .map(|(row, issued)| (issued.firm, row))
                .collect(),
            founders,
            holdings,
        }
    }

    fn founder(&self, state: &State, site: usize) -> Identity {
        self.founders.company(state.actors.at(site).identity)
    }

    fn issued<'a>(&self, state: &'a State, company: Identity) -> &'a Ownership {
        &state.ownership[self.ownership[&company]]
    }
}

struct Purchase {
    buyer: Identity,
    seller: Identity,
    bidder: usize,
    manager: Row,
    price: u64,
}

impl Purchase {
    fn negotiate(
        state: &State,
        scenario: &Scenario,
        index: &CompanyIndex,
        traded: &BTreeSet<Identity>,
        bidder: usize,
        target: usize,
    ) -> Option<Self> {
        let buyer = index.founder(state, bidder);
        let seller = index.founder(state, target);
        let manager = state.actors.at(index.actors[&buyer]).owner;
        let owners = &index.issued(state, seller).shares;
        let status = state.code::<EnterpriseState>(target).ok()?;
        let eligible = buyer != seller
            && !traded.contains(&buyer)
            && !traded.contains(&seller)
            && index.holdings[&buyer].permits(&index.holdings[&seller])
            && state.get(Field::EnterpriseStatus, bidder) == u64::from(EnterpriseState::Operating)
            && matches!(
                status,
                EnterpriseState::Operating | EnterpriseState::Dormant
            )
            && state.get(Field::LivingMembers, manager.0) > 0
            && state.actors.at(index.actors[&seller]).owner != manager
            && owners
                .iter()
                .all(|share| state.get(Field::LivingMembers, index.actors[&share.household]) > 0)
            && index.issued(state, buyer).shares != *owners;
        eligible.then_some(())?;
        let reserve = state
            .get(Field::OperatingReserve, bidder)
            .max(reserve_floor(
                state.actors.kind(bidder),
                scenario.config().reserve,
            ));
        let available = state.get(Field::Cash, bidder).saturating_sub(reserve);
        let stubbornness = owners
            .iter()
            .map(|owner| OwnerStubbornness::from_seed(scenario.config().seed, owner.household))
            .max()?;
        let price = TargetValue::new(state, &index.holdings[&seller].sites)
            .agreed_price(available, stubbornness)?;
        Some(Self {
            buyer,
            seller,
            bidder,
            manager,
            price,
        })
    }

    fn complete(
        &self,
        state: &mut State,
        index: &CompanyIndex,
        global_row: &impl Fn(usize) -> usize,
    ) -> Result<Company> {
        state.set(
            Field::Cash,
            self.bidder,
            state.get(Field::Cash, self.bidder) - self.price,
        );
        let sellers = index.issued(state, self.seller).shares.clone();
        ProRata::new(&sellers)
            .cumulative_floor(self.price)
            .try_for_each(|payment| {
                let receiver = index.actors[&payment.household];
                state.set(
                    Field::Cash,
                    receiver,
                    add(state.get(Field::Cash, receiver), payment.amount)?,
                );
                anyhow::Ok(())
            })?;
        let shares = index.issued(state, self.buyer).shares.clone();
        for &site in &index.holdings[&self.seller].sites {
            let mut actor = state.actors.at(site);
            let Row(former) = actor.owner;
            if state.assigned(Field::InvestmentFirm, former).row() == Some(global_row(site)) {
                state.set(Field::InvestmentFirm, former, AssignedRow::NONE.word());
            }
            actor.owner = self.manager;
            state.ownership[index.ownership[&actor.identity]]
                .shares
                .clone_from(&shares);
            state.actors.set(site, actor);
        }
        let mut sites = index.holdings[&self.buyer]
            .sites
            .iter()
            .chain(&index.holdings[&self.seller].sites)
            .map(|&row| state.actors.at(row).identity)
            .collect::<Vec<_>>();
        sites.sort_unstable();
        Ok(Company {
            identity: self.buyer,
            sites,
        })
    }
}

pub(super) fn settle(
    state: &mut State,
    scenario: &Scenario,
    requests: &[RequestWord],
    global_row: impl Fn(usize) -> usize,
) -> Result<()> {
    let mut bids = requests
        .iter()
        .enumerate()
        .filter_map(|(bidder, request)| match request.decode() {
            Request::Purchase(target) => Some((bidder, target)),
            _ => None,
        })
        .peekable();
    if bids.peek().is_some() {
        let index = CompanyIndex::new(state);
        let mut traded = BTreeSet::new();
        let mut merged = Vec::new();
        for (bidder, target) in bids {
            if let Some(sale) =
                Purchase::negotiate(state, scenario, &index, &traded, bidder, target)
            {
                merged.push(sale.complete(state, &index, &global_row)?);
                traded.extend([sale.buyer, sale.seller]);
            }
        }
        state
            .companies
            .retain(|company| !traded.contains(&company.identity));
        state.companies.extend(merged);
    }
    Ok(())
}
