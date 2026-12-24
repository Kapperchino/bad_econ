use super::{
    assets::{SiteBook, TransferableAssets, forfeit_land},
    residents::Residents,
    shares::{SHARE_UNITS, remaining_shares},
    succession::HouseholdIndex,
};
use anyhow::{Context, Result};
use bad_econ_domain::{
    ActorKind, ColumnIndex, Field, Good, Identity, LayoutColumn, Row, Scenario, State, StateColumn,
    arithmetic::{add, mul},
    enterprise::{EnterpriseState, EstateStatus, Ownership, OwnershipShare},
    finance::{LoanField, LoanStatus},
    industry::Plant,
    property::{ProjectStatus, PropertyUse},
    railway::Carting,
};
use bad_econ_world::registry::request::{RequestKind, RequestWord};
use std::{
    cell::OnceCell,
    collections::{BTreeMap, HashMap},
};

pub(super) struct Settlement<'a> {
    scenario: &'a Scenario,
    successors: HashMap<usize, usize>,
    sites: OnceCell<SettlementSites>,
    estate_columns: Vec<ColumnIndex>,
}

enum Claims {
    Cleared,
    Outstanding,
}

impl Claims {
    fn new(scenario: &Scenario, state: &State, actor: usize) -> Result<Self> {
        let identity = state.actors.at(actor).identity;
        let settled = match &scenario.config().finance {
            None => true,
            Some(finance) => {
                let layout = finance.layout(state.actors.len() * scenario.fields())?;
                finance
                    .loans
                    .iter()
                    .enumerate()
                    .filter(|(_, loan)| loan.borrower == identity)
                    .all(|(index, _)| {
                        state.values.at(layout.loan(LoanField::Status, index))
                            == LoanStatus::Repaid as u64
                    })
            }
        };
        Ok(match settled {
            true => Self::Cleared,
            false => Self::Outstanding,
        })
    }
}

fn heirs_of(state: &State) -> HashMap<Identity, usize> {
    (0..state.actors.len())
        .filter_map(|actor| {
            match (
                state.actors.kind(actor),
                state.get(Field::ParentHousehold, actor),
                state.get(Field::LivingMembers, actor),
            ) {
                (ActorKind::Household, parent @ 1.., 1..) => Some((Identity(parent), actor)),
                _ => None,
            }
        })
        .fold(HashMap::new(), |mut heirs, (parent, actor)| {
            heirs.entry(parent).or_insert(actor);
            heirs
        })
}

fn successor(
    scenario: &Scenario,
    state: &State,
    heirs: &OnceCell<HashMap<Identity, usize>>,
    households: &OnceCell<HouseholdIndex>,
    estate: usize,
) -> Result<Option<usize>> {
    let heirs = heirs.get_or_init(|| heirs_of(state));
    match heirs.get(&state.actors.at(estate).identity) {
        Some(&heir) => Ok(Some(heir)),
        None => households
            .get_or_init(|| {
                let living = (0..state.actors.len())
                    .filter(|&candidate| state.get(Field::LivingMembers, candidate) > 0);
                HouseholdIndex::new(&state.actors, living)
            })
            .nearest(
                scenario.config().property.as_ref(),
                state.actors.at(estate).position,
                |_| true,
            ),
    }
}

impl<'a> Settlement<'a> {
    pub fn new(scenario: &'a Scenario, state: &State, requests: &[RequestWord]) -> Result<Self> {
        let heirs = OnceCell::new();
        let households = OnceCell::new();
        let successors = requests
            .iter()
            .enumerate()
            .filter(|(_, request)| request.is(RequestKind::Estate))
            .filter_map(|(estate, _)| {
                successor(scenario, state, &heirs, &households, estate)
                    .map(|found| found.map(|heir| (estate, heir)))
                    .transpose()
            })
            .collect::<Result<HashMap<_, _>>>()?;
        Ok(Self {
            scenario,
            successors,
            sites: OnceCell::new(),
            estate_columns: TransferableAssets::estate(scenario.layout()).collect(),
        })
    }

    pub fn close_firm(&self, state: &mut State, actor: usize) -> Result<()> {
        match Claims::new(self.scenario, state, actor)? {
            Claims::Outstanding => Ok(()),
            Claims::Cleared => {
                let sites = self.sites.get_or_init(|| SettlementSites::new(state));
                seize_strike_fund(state, actor)?;
                liquidate(state, sites, self.scenario, actor)?;
                state.set_code(actor, EnterpriseState::Closed);
                Ok(())
            }
        }
    }

    pub fn inherit(&self, state: &mut State, actor: usize) -> Result<()> {
        match (
            state.get(Field::LivingMembers, actor),
            state.get(Field::EstateSettled, actor),
        ) {
            (0, status) if status != u64::from(EstateStatus::Transferred) => {
                self.settle_estate(state, actor)
            }
            _ => Ok(()),
        }
    }

    fn settle_estate(&self, state: &mut State, actor: usize) -> Result<()> {
        let heir = self.successors.get(&actor).copied();
        let status = match heir {
            Some(_) => EstateStatus::AwaitingSettlement,
            None => EstateStatus::Unclaimed,
        };
        state.set(Field::EstateSettled, actor, u64::from(status));
        match (Claims::new(self.scenario, state, actor)?, heir) {
            (Claims::Cleared, Some(receiver)) => {
                transfer_estate(state, self.scenario, &self.estate_columns, actor, receiver)?;
                state.set(
                    Field::EstateSettled,
                    actor,
                    u64::from(EstateStatus::Transferred),
                );
                state.set(Field::InvestmentFirm, actor, 0);
                let identity = state.actors.at(actor).identity;
                let successor = state.actors.at(receiver).identity;
                state
                    .ownership
                    .iter_mut()
                    .for_each(|ownership| bequeath(&mut ownership.shares, identity, successor));
                state
                    .actors
                    .transfer_firm_ownership(Row(actor), Row(receiver));
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub fn invest(&self, state: &mut State, investor: usize, firm: usize) -> Result<()> {
        let sites = self.sites.get_or_init(|| SettlementSites::new(state));
        let stake = Stake {
            investor,
            firm,
            paid: EQUITY_STAKE,
        };
        stake.buy(state, sites)
    }

    pub fn join(&self, state: &mut State, founder: usize, firm: usize) -> Result<()> {
        let sites = self.sites.get_or_init(|| SettlementSites::new(state));
        let stake = Stake {
            investor: founder,
            firm,
            paid: state.get(Field::Cash, founder) / 2,
        };
        stake.buy(state, sites)?;
        state.set(Field::InvestmentGood, founder, 0);
        open_branch(state, firm)
    }
}

fn open_branch(state: &mut State, firm: usize) -> Result<()> {
    let crew = state.get(Field::WorkersPerPlot, firm).max(1);
    let work = crew * u64::from(Plant::HANDICRAFT.building_work);
    let days = PropertyUse::for_site(state, firm).construction_days();
    let (unfinished, days) = match state.code::<ProjectStatus>(firm)? {
        ProjectStatus::Requested | ProjectStatus::Building => (
            state.get(Field::ConstructionRemaining, firm),
            state.get(Field::ConstructionDaysRemaining, firm),
        ),
        _ => (0, days.into()),
    };
    state.set(Field::ConstructionRemaining, firm, add(unfinished, work)?);
    state.set(Field::ConstructionDaysRemaining, firm, days);
    state.set_code(firm, ProjectStatus::Building);
    let pending = add(state.get(Field::PendingCapacity, firm), crew)?;
    state.set(Field::PendingCapacity, firm, pending);
    let mut group = state.actors.at(firm);
    group.establishments = group.establishments.joined();
    state.actors.set(firm, group);
    Ok(())
}

fn bequeath(shares: &mut Vec<OwnershipShare>, from: Identity, to: Identity) {
    if let Some(share) = shares.iter_mut().find(|share| share.household == from) {
        share.household = to;
    }
    shares.sort_unstable_by_key(|share| share.household);
    shares.dedup_by(|later, prior| {
        let same = later.household == prior.household;
        if same {
            prior.units += later.units;
        }
        same
    });
}

#[derive(Clone, Copy)]
enum EstateRegion {
    Shared,
    Separate,
}

impl EstateRegion {
    fn of(scenario: &Scenario, state: &State, from: usize, to: usize) -> Result<Self> {
        let shared = match &scenario.config().property {
            None => true,
            Some(property) => {
                property.region(state.actors.at(from).position)?
                    == property.region(state.actors.at(to).position)?
            }
        };
        Ok(match shared {
            true => Self::Shared,
            false => Self::Separate,
        })
    }

    fn transfers(self, column: ColumnIndex) -> bool {
        matches!(self, Self::Shared) || !TransferableAssets::is_land(column)
    }
}

fn transfer_estate(
    state: &mut State,
    scenario: &Scenario,
    columns: &[ColumnIndex],
    from: usize,
    to: usize,
) -> Result<()> {
    let region = EstateRegion::of(scenario, state, from, to)?;
    columns
        .iter()
        .copied()
        .filter(|&column| region.transfers(column))
        .try_for_each(|column| match state.get(column, from) {
            0 => anyhow::Ok(()),
            amount => {
                state.set(column, to, add(state.get(column, to), amount)?);
                state.set(column, from, 0);
                anyhow::Ok(())
            }
        })?;
    match region {
        EstateRegion::Separate => forfeit_land(state, from),
        EstateRegion::Shared => (),
    }
    Ok(())
}

struct SettlementSites {
    rows: Residents,
    issued: HashMap<Identity, usize>,
    companies: HashMap<Identity, usize>,
}

impl SettlementSites {
    fn new(state: &State) -> Self {
        Self {
            rows: Residents::new(&state.actors),
            issued: state
                .ownership
                .iter()
                .enumerate()
                .map(|(row, issued)| (issued.firm, row))
                .collect(),
            companies: state
                .companies
                .iter()
                .enumerate()
                .flat_map(|(row, company)| company.sites.iter().map(move |&id| (id, row)))
                .collect(),
        }
    }
}

#[derive(Default)]
struct Freight {
    awaiting: u64,
    payable: u64,
    total: u64,
}

impl Freight {
    fn recount(state: &mut State, scenario: &Scenario, actor: usize) -> Result<Self> {
        let layout = scenario.layout();
        let wage = scenario.config().wage;
        let carting = Carting::of(scenario.config().shifts);
        Good::ALL
            .into_iter()
            .try_fold(Self::default(), |freight, good| {
                let (freight, transit) =
                    (0..layout.ring()).try_fold((freight, 0u64), |(freight, transit), slot| {
                        let waiting = state.get(
                            layout.column(LayoutColumn::Cartage { good, days: slot }),
                            actor,
                        );
                        let awaiting = add(freight.awaiting, waiting)?;
                        let rate = carting.fare(wage, good, slot as u32);
                        let payable = add(freight.payable, mul(waiting, rate)?)?;
                        let shipped =
                            state.get(layout.column(LayoutColumn::Shipment { good, slot }), actor);
                        let transit = add(transit, add(shipped, waiting)?)?;
                        anyhow::Ok((
                            Self {
                                awaiting,
                                payable,
                                ..freight
                            },
                            transit,
                        ))
                    })?;
                state.set(StateColumn::Transit(good), actor, transit);
                Ok(Self {
                    total: add(freight.total, transit)?,
                    ..freight
                })
            })
    }

    fn post(&self, state: &mut State, actor: usize) {
        state.set(Field::Transit, actor, self.total);
        state.set(Field::RoadFreight, actor, self.awaiting);
        state.set(
            Field::CartagePayable,
            actor,
            self.payable - state.get(Field::DeliveryEscrow, actor),
        );
    }
}

fn settle_freight(
    state: &mut State,
    scenario: &Scenario,
    firm: usize,
    receiver: usize,
) -> Result<()> {
    let freight = Freight::recount(state, scenario, firm)?;
    let deposit = state.get(Field::DeliveryEscrow, firm);
    let transferred = deposit.saturating_sub(freight.payable);
    state.set(Field::DeliveryEscrow, firm, deposit - transferred);
    state.set(
        Field::DeliveryEscrow,
        receiver,
        add(state.get(Field::DeliveryEscrow, receiver), transferred)?,
    );
    freight.post(state, firm);
    Freight::recount(state, scenario, receiver)?.post(state, receiver);
    Ok(())
}

fn seize_strike_fund(state: &mut State, firm: usize) -> Result<()> {
    let fund = state.get(Field::StrikeFund, firm);
    state.set(Field::Cash, firm, add(state.get(Field::Cash, firm), fund)?);
    state.set(Field::StrikeFund, firm, 0);
    Ok(())
}

fn liquidate(
    state: &mut State,
    sites: &SettlementSites,
    scenario: &Scenario,
    firm: usize,
) -> Result<()> {
    let issued = sites
        .issued
        .get(&state.actors.at(firm).identity)
        .context("liquidation requires ownership")?;
    let ownership = state.ownership[*issued].clone();
    remaining_shares(&ownership.shares).try_for_each(|share| {
        let receiver = sites
            .rows
            .row(share.household)
            .context("liquidation shareholder is missing")?;
        TransferableAssets::liquidation(scenario.layout()).try_for_each(|column| {
            let balance = state.get(column, firm);
            let amount = share.portion(balance);
            state.set(column, firm, balance - amount);
            state.set(column, receiver, add(state.get(column, receiver), amount)?);
            anyhow::Ok(())
        })?;
        settle_freight(state, scenario, firm, receiver)
    })
}

const EQUITY_STAKE: u64 = 5000;
const MAXIMUM_STAKE_UNITS: u128 = 250_000;

struct Stake {
    investor: usize,
    firm: usize,
    paid: u64,
}

impl Stake {
    fn buy(self, state: &mut State, index: &SettlementSites) -> Result<()> {
        let Self {
            investor,
            firm,
            paid,
        } = self;
        let household_cash = state
            .get(Field::Cash, investor)
            .checked_sub(paid)
            .context("unfunded household investment")?;
        let funds = add(state.get(Field::Cash, firm), paid)?;
        let identity = state.actors.at(firm).identity;
        let sites = index
            .companies
            .get(&identity)
            .map_or(std::slice::from_ref(&identity), |&row| {
                state.companies[row].sites.as_slice()
            });
        let book = u128::from(paid)
            + sites
                .iter()
                .filter_map(|&id| index.rows.row(id))
                .map(|site| SiteBook::read(state, site).book_value())
                .sum::<u128>();
        let units = (u128::from(paid) * u128::from(SHARE_UNITS) / book.max(1))
            .clamp(1, MAXIMUM_STAKE_UNITS) as u32;
        let owner = state.actors.at(investor).identity;
        let issued = *index
            .issued
            .get(&identity)
            .context("investment requires issued shares")?;
        let mut combined = state.ownership[issued]
            .shares
            .iter()
            .map(|share| {
                let retained = (u64::from(share.units) * u64::from(SHARE_UNITS - units)
                    / u64::from(SHARE_UNITS)) as u32;
                (share.household, retained)
            })
            .filter(|&(_, retained)| retained > 0)
            .collect::<BTreeMap<Identity, u32>>();
        *combined.entry(owner).or_default() += units;
        let allocated = combined.values().sum::<u32>();
        let founder = state.actors.at(state.actors.at(firm).owner.0).identity;
        *combined.entry(founder).or_default() += SHARE_UNITS - allocated;
        if combined.get(&founder).copied().unwrap_or(0) == 0 {
            combined.insert(founder, 1);
            *combined
                .get_mut(&owner)
                .context("investment shares are missing")? -= 1;
        }
        let ownership = Ownership::new(Ownership {
            firm: identity,
            shares: combined
                .into_iter()
                .filter(|(_, units)| *units > 0)
                .map(|(household, units)| OwnershipShare { household, units })
                .collect(),
        })?;
        for row in sites.iter().filter_map(|site| index.issued.get(site)) {
            state.ownership[*row].shares.clone_from(&ownership.shares);
        }
        state.set(Field::Cash, investor, household_cash);
        state.set(Field::Cash, firm, funds);
        state.set(Field::EquityInvested, investor, paid);
        Ok(())
    }
}
