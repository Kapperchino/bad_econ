use super::{
    assets::SiteBook,
    reserve_floor,
    residents::Residents,
    shares::{SHARE_UNITS, cumulative_payments},
};
use anyhow::Result;
use bad_econ_domain::{
    ActorKind, AssignedRow, Field, Identity, Row, Scenario, State,
    arithmetic::add,
    company::{AcquisitionScope, BusinessLine, Company, CompanySize, OwnerStubbornness},
    enterprise::{EnterpriseModel, EnterpriseState, Ownership, OwnershipShare},
};
use bad_econ_world::registry::request::{Request, RequestWord};
use std::{
    cell::OnceCell,
    collections::{BTreeMap, BTreeSet},
};

pub struct CompanyFounders(BTreeMap<Identity, Identity>);

impl CompanyFounders {
    pub fn of(state: &State) -> Self {
        Self(state.company_founders())
    }

    pub fn company(&self, site: Identity) -> Identity {
        self.0.get(&site).copied().unwrap_or(site)
    }

    pub fn sites(&self, companies: &BTreeSet<Identity>) -> impl Iterator<Item = Identity> {
        let absorbed = self
            .0
            .iter()
            .filter(|(_, company)| companies.contains(company))
            .map(|(&site, _)| site);
        companies
            .iter()
            .copied()
            .filter(|&company| self.company(company) == company)
            .chain(absorbed)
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

    fn worth(&self) -> u64 {
        let worth = self.assets.max(1) + self.profit.max(0) * 7;
        u64::try_from(worth).unwrap_or(u64::MAX)
    }

    fn ask(&self, stubbornness: OwnerStubbornness) -> Option<u64> {
        let assets = self.assets.max(1);
        let ask = (assets * i128::from(1500 + stubbornness.per_mille()) / 2000 + self.profit * 30)
            .max(assets / 2)
            .max(1);
        u64::try_from(ask).ok()
    }
}

struct Offer {
    seller: Identity,
    manager: Row,
    ask: u64,
    worth: u64,
}

impl Offer {
    fn new(
        state: &State,
        scenario: &Scenario,
        index: &CompanyIndex,
        target: usize,
    ) -> Option<Self> {
        let seller = index.founder(state, target);
        let owners = &index.issued(state, seller).shares;
        let status = state.code::<EnterpriseState>(target).ok()?;
        let open = matches!(
            status,
            EnterpriseState::Operating | EnterpriseState::Dormant
        ) && owners
            .iter()
            .all(|share| state.get(Field::LivingMembers, index.actors[share.household]) > 0);
        open.then_some(())?;
        let stubbornness = owners
            .iter()
            .map(|owner| OwnerStubbornness::from_seed(scenario.config().seed, owner.household))
            .max()?;
        let value = TargetValue::new(state, &index.holdings[&seller].sites);
        Some(Self {
            seller,
            manager: state.actors.at(index.actors[seller]).owner,
            ask: value.ask(stubbornness)?,
            worth: value.worth(),
        })
    }

    fn agreed_price(&self, available: u64) -> Option<u64> {
        let bid = available.min(self.worth);
        (bid >= self.ask).then_some(bid)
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
            self.size.count_site(actor.typical_capacity());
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
    actors: Residents,
    ownership: BTreeMap<Identity, usize>,
    founders: CompanyFounders,
    holdings: BTreeMap<Identity, Holdings>,
}

impl CompanyIndex {
    fn new(state: &State) -> Self {
        let founders = CompanyFounders::of(state);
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
            actors: Residents::new(&state.actors),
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

#[derive(Clone, Copy)]
enum Bidder {
    Company {
        buyer: Identity,
        site: usize,
        manager: Row,
    },
    Entrepreneur {
        household: usize,
    },
}

impl Bidder {
    fn new(state: &State, index: &CompanyIndex, row: usize) -> Self {
        match state.actors.kind(row) {
            ActorKind::Household => Self::Entrepreneur { household: row },
            ActorKind::Firm(_) => {
                let buyer = index.founder(state, row);
                Self::Company {
                    buyer,
                    site: row,
                    manager: state.actors.at(index.actors[buyer]).owner,
                }
            }
        }
    }

    fn identity(self, state: &State) -> Identity {
        match self {
            Self::Company { buyer, .. } => buyer,
            Self::Entrepreneur { household } => state.actors.at(household).identity,
        }
    }

    fn manager(self) -> Row {
        match self {
            Self::Company { manager, .. } => manager,
            Self::Entrepreneur { household } => Row(household),
        }
    }

    fn payer(self) -> usize {
        match self {
            Self::Company { site, .. } => site,
            Self::Entrepreneur { household } => household,
        }
    }

    fn admits(self, state: &State, index: &CompanyIndex, seller: Identity) -> bool {
        match self {
            Self::Company { buyer, site, .. } => {
                buyer != seller
                    && index.holdings[&buyer].permits(&index.holdings[&seller])
                    && state.get(Field::EnterpriseStatus, site)
                        == u64::from(EnterpriseState::Operating)
                    && index.issued(state, buyer).shares != index.issued(state, seller).shares
            }
            Self::Entrepreneur { .. } => true,
        }
    }

    fn funds(self, state: &State, scenario: &Scenario) -> u64 {
        match self {
            Self::Company { site, .. } => {
                let reserve = state.get(Field::OperatingReserve, site).max(reserve_floor(
                    &state.actors.at(site),
                    scenario.config().reserve,
                ));
                state.get(Field::Cash, site).saturating_sub(reserve)
            }
            Self::Entrepreneur { household } => state.get(Field::Cash, household) / 2,
        }
    }

    fn shares(self, state: &State, index: &CompanyIndex) -> Vec<OwnershipShare> {
        match self {
            Self::Company { buyer, .. } => index.issued(state, buyer).shares.clone(),
            Self::Entrepreneur { household } => vec![OwnershipShare {
                household: state.actors.at(household).identity,
                units: SHARE_UNITS,
            }],
        }
    }

    fn take_over(self, state: &mut State, firm: usize) {
        match self {
            Self::Company { .. } => (),
            Self::Entrepreneur { household } => {
                state.set(
                    Field::InvestmentFirm,
                    household,
                    AssignedRow::from(Some(firm)).word(),
                );
            }
        }
    }

    fn merger(self, state: &State, index: &CompanyIndex, seller: Identity) -> Option<Merger> {
        match self {
            Self::Company { buyer, .. } => {
                let mut sites = index.holdings[&buyer]
                    .sites
                    .iter()
                    .chain(&index.holdings[&seller].sites)
                    .map(|&row| state.actors.at(row).identity)
                    .collect::<Vec<_>>();
                sites.sort_unstable();
                Some(Merger {
                    company: Company {
                        identity: buyer,
                        sites,
                    },
                    seller,
                })
            }
            Self::Entrepreneur { .. } => None,
        }
    }

    fn conclude(self, state: &mut State) {
        match self {
            Self::Company { .. } => (),
            Self::Entrepreneur { household } => state.set(Field::InvestmentGood, household, 0),
        }
    }
}

struct Merger {
    company: Company,
    seller: Identity,
}

struct Purchase {
    buyer: Identity,
    seller: Identity,
    bidder: Bidder,
    price: u64,
}

impl Purchase {
    fn negotiate(
        state: &State,
        scenario: &Scenario,
        index: &CompanyIndex,
        traded: &BTreeSet<Identity>,
        bidder: Bidder,
        offer: &Offer,
    ) -> Option<Self> {
        let price = offer.agreed_price(bidder.funds(state, scenario))?;
        let buyer = bidder.identity(state);
        let seller = offer.seller;
        let manager = bidder.manager();
        let eligible = !traded.contains(&buyer)
            && !traded.contains(&seller)
            && bidder.admits(state, index, seller)
            && state.get(Field::LivingMembers, manager.0) > 0
            && offer.manager != manager;
        eligible.then_some(Self {
            buyer,
            seller,
            bidder,
            price,
        })
    }

    fn complete(
        &self,
        state: &mut State,
        index: &CompanyIndex,
        global_row: &impl Fn(usize) -> usize,
    ) -> Result<Option<Merger>> {
        let payer = self.bidder.payer();
        state.set(
            Field::Cash,
            payer,
            state.get(Field::Cash, payer) - self.price,
        );
        let sellers = index.issued(state, self.seller).shares.clone();
        cumulative_payments(&sellers, self.price).try_for_each(|payment| {
            let receiver = index.actors[payment.household];
            state.set(
                Field::Cash,
                receiver,
                add(state.get(Field::Cash, receiver), payment.amount)?,
            );
            anyhow::Ok(())
        })?;
        let shares = self.bidder.shares(state, index);
        for &site in &index.holdings[&self.seller].sites {
            let mut actor = state.actors.at(site);
            let Row(former) = actor.owner;
            if state.assigned(Field::InvestmentFirm, former).row() == Some(global_row(site)) {
                state.set(Field::InvestmentFirm, former, AssignedRow::NONE.word());
            }
            actor.owner = self.bidder.manager();
            state.ownership[index.ownership[&actor.identity]]
                .shares
                .clone_from(&shares);
            state.actors.set(site, actor);
        }
        self.bidder
            .take_over(state, global_row(index.actors[self.seller]));
        Ok(self.bidder.merger(state, index, self.seller))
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
        let offers = std::iter::repeat_with(OnceCell::new)
            .take(state.actors.len())
            .collect::<Vec<_>>();
        let mut traded = BTreeSet::new();
        let mut mergers = Vec::new();
        for (row, target) in bids {
            let bidder = Bidder::new(state, &index, row);
            let offer = offers[target].get_or_init(|| Offer::new(state, scenario, &index, target));
            if let Some(sale) = offer.as_ref().and_then(|offer| {
                Purchase::negotiate(state, scenario, &index, &traded, bidder, offer)
            }) {
                mergers.extend(sale.complete(state, &index, &global_row)?);
                traded.extend([sale.buyer, sale.seller]);
            }
            bidder.conclude(state);
        }
        let retired = mergers
            .iter()
            .flat_map(|merger| [merger.company.identity, merger.seller])
            .collect::<BTreeSet<_>>();
        state
            .companies
            .retain(|company| !retired.contains(&company.identity));
        state
            .companies
            .extend(mergers.into_iter().map(|merger| merger.company));
    }
    Ok(())
}
