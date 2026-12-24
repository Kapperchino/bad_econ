use super::{
    Lineage, ProfileChanges, RegistrySource,
    records::PendingRecord,
    request::{Request, RequestWord},
    rows::{RowSet, RowSlots},
    staged_state,
    staging::{Settling, StagedRows},
};
use anyhow::{Context, Result};
use bad_econ_compute::{parallel::sparse::resident_zeros, storage::layout::NO_ACTOR};
use bad_econ_core::{
    operator::{RowMask, TickPatch},
    stream::StreamStore,
    world::TableStore,
};
use bad_econ_domain::{
    Actor, ActorRows, Identity, Row, Scenario, State, company::Company, enterprise::Ownership,
};
use bad_econ_economy::accounting::audit::Suspect;
use bad_econ_enterprise::{HouseholdIndex, acquisitions::CompanyFounders};
use bad_econ_world::world::World;
use std::{
    cell::OnceCell,
    collections::{BTreeSet, HashMap, HashSet},
};
mod moves;

pub(crate) struct SettlementBatch {
    pub issues: Vec<ShareIssue>,
    pub companies: Option<Vec<Company>>,
    pub owners: Vec<OwnerChange>,
    pub settled: TableStore,
    changes: Vec<TickPatch>,
    moves: moves::IndependentMoves,
}

pub(crate) struct ShareIssue {
    position: usize,
    ownership: Ownership,
}

struct SelectedRows {
    rows: RowSlots,
}

impl SelectedRows {
    fn actors(&self, actors: &ActorRows) -> ActorRows {
        self.rows
            .rows()
            .iter()
            .map(|&row| {
                let actor = actors.at(row);
                Actor {
                    owner: self
                        .rows
                        .slot(actor.owner.0)
                        .map_or(Row(NO_ACTOR as usize), Row),
                    ..actor
                }
            })
            .collect()
    }

    fn actions(&self, requests: &[PendingRecord]) -> Result<Vec<RequestWord>> {
        requests
            .iter()
            .filter(|record| record.request.is_some())
            .filter_map(|record| Some((self.rows.slot(record.actor as usize)?, record.request)))
            .try_fold(
                vec![RequestWord::NONE; self.rows.rows().len()],
                |mut actions, (slot, request)| {
                    actions[slot] = match request.decode() {
                        Request::Move(target)
                        | Request::Invest(target)
                        | Request::Join(target)
                        | Request::Purchase(target) => request.retarget(
                            self.rows
                                .slot(target)
                                .context("missing settlement target")?,
                        ),
                        _ => request,
                    };
                    Ok(actions)
                },
            )
    }
}

pub(crate) struct OwnerChange {
    pub firm: usize,
    owner: Row,
}

impl SettlementBatch {
    pub fn required(requests: &[PendingRecord]) -> bool {
        requests.iter().any(|record| {
            matches!(
                record.request.decode(),
                Request::Close
                    | Request::Estate
                    | Request::Invest(_)
                    | Request::Purchase(_)
                    | Request::Shrink(_)
                    | Request::Join(_)
            )
        })
    }

    pub fn new(
        source: RegistrySource<'_>,
        requests: &[PendingRecord],
        lineage: Lineage<'_>,
        living: &RowMask,
    ) -> Result<Option<Self>> {
        Self::required(requests)
            .then(|| Self::prepare(source, requests, lineage, living))
            .transpose()
    }

    fn prepare(
        source: RegistrySource<'_>,
        requests: &[PendingRecord],
        lineage: Lineage<'_>,
        living: &RowMask,
    ) -> Result<Self> {
        let RegistrySource { world, metadata } = source;
        let World {
            scenario, clock, ..
        } = world;
        let device = &world.device;
        let context = SettlementContext {
            scenario,
            metadata,
            lineage,
            living,
            households: OnceCell::new(),
        };
        let selection = SettlementSelection::requested(&context, requests)?
            .with_inherited_firms(metadata)
            .with_companies(metadata);
        let settled = selection
            .firms
            .iter()
            .map(|firm| metadata.actors.at(firm).identity)
            .collect::<HashSet<_>>();
        let owned = metadata
            .ownership
            .iter()
            .enumerate()
            .filter(|(_, ownership)| settled.contains(&ownership.firm))
            .map(|(position, ownership)| (ownership.firm, position))
            .collect::<HashMap<_, _>>();
        let issued = IssuedShares::new(metadata, &owned, &selection.firms)?;
        let shareholders = shareholder_rows(scenario, metadata, issued.shareholders)?;
        let thorough = selection.thorough(scenario, metadata, &owned)?;
        let selected = SelectedRows {
            rows: moves::connected(
                requests,
                selection
                    .selected
                    .joined(issued.founders)
                    .joined(shareholders)
                    .joined(thorough.rows().iter().copied()),
            )
            .into(),
        };
        let staged = StagedRows::settling(
            source,
            Settling {
                selected: &selected.rows,
                thorough: &thorough,
                ring_end: scenario.layout().ring_end(),
            },
        )?;
        let awaited = staged.request(device);
        device.flush()?;
        let moves = moves::IndependentMoves::new(requests, &selected.rows);
        let actions = selected.actions(requests)?;
        let actors = selected.actors(&metadata.actors);
        let mut values = resident_zeros(staged.ticks());
        let held = awaited.read(device)?;
        held.lay(&mut values);
        let mut compact = State {
            day: clock.day,
            ownership: issued.ownership,
            companies: metadata.companies.clone(),
            ..staged_state(metadata, actors, staged.laid(&values))
        };
        let previous_owners = compact
            .actors
            .iter()
            .map(|actor| actor.owner)
            .collect::<Vec<_>>();
        let rows = selected.rows.rows();
        bad_econ_enterprise::transitions_in_rows(&mut compact, scenario, &actions, |row| {
            rows[row]
        })?;
        let companies = (compact.companies != metadata.companies).then_some(compact.companies);
        let owners = compact
            .actors
            .iter()
            .enumerate()
            .filter(|(index, actor)| actor.owner != previous_owners[*index])
            .map(|(index, actor)| OwnerChange {
                firm: rows[index],
                owner: Row(rows[actor.owner.0]),
            })
            .collect();
        let issues = compact
            .ownership
            .into_iter()
            .filter_map(|ownership| {
                let &position = owned.get(&ownership.firm)?;
                (metadata.ownership[position] != ownership).then_some(ShareIssue {
                    position,
                    ownership,
                })
            })
            .collect();
        let values = staged.gathered(&compact.values);
        Ok(Self {
            companies,
            issues,
            owners,
            settled: Suspect::listed(
                device,
                &rows.iter().map(|&row| row as u32).collect::<Vec<_>>(),
            ),
            moves,
            changes: staged.changes(&held, &values),
        })
    }

    pub fn update_owners(&self, actors: &mut ActorRows) {
        for change in &self.owners {
            let mut actor = actors.at(change.firm);
            actor.owner = change.owner;
            actors.set(change.firm, actor);
        }
    }

    pub fn reowned(
        &self,
        source: RegistrySource<'_>,
        profiles: &TableStore,
        actors: &ActorRows,
    ) -> TableStore {
        source
            .revision(
                profiles,
                ProfileChanges {
                    previous: actors,
                    current: actors,
                    rows: self.owners.iter().map(|change| change.firm).collect(),
                },
            )
            .run(&source.world.device)
    }

    pub fn reorganizes(&self) -> bool {
        !self.owners.is_empty() || self.companies.is_some()
    }

    pub fn exchange_shares(&mut self, metadata: &mut State) {
        if let Some(companies) = &mut self.companies {
            std::mem::swap(&mut metadata.companies, companies);
        }
        for ShareIssue {
            position,
            ownership,
        } in &mut self.issues
        {
            std::mem::swap(&mut metadata.ownership[*position], ownership);
        }
    }

    pub fn issued<'a>(&'a self, metadata: &'a State) -> Vec<&'a Ownership> {
        self.issues
            .iter()
            .fold(metadata.ownership.iter().collect(), |mut issued, issue| {
                issued[issue.position] = &issue.ownership;
                issued
            })
    }

    pub fn apply(&self, world: &mut World, petitions: StreamStore) -> Result<()> {
        world.amend(&self.changes)?;
        self.moves.apply(world, petitions);
        Ok(())
    }
}

struct SettlementContext<'a> {
    scenario: &'a Scenario,
    metadata: &'a State,
    lineage: Lineage<'a>,
    living: &'a RowMask,
    households: OnceCell<HouseholdIndex>,
}

impl SettlementContext<'_> {
    fn successor(&self, identity: Identity, estate: usize) -> Result<Option<usize>> {
        match self
            .lineage
            .children(identity)
            .find(|&row| self.living.contains(row))
        {
            Some(heir) => Ok(Some(heir)),
            None => self
                .lineage
                .neighbors
                .unwrap_or_else(|| {
                    self.households.get_or_init(|| {
                        HouseholdIndex::new(&self.metadata.actors, self.living.rows())
                    })
                })
                .nearest(
                    self.scenario.config().property.as_ref(),
                    self.metadata.actors.at(estate).position,
                    |row| self.living.contains(row),
                ),
        }
    }
}

struct SettlementSelection {
    selected: RowSet,
    firms: RowSet,
    closing: Vec<usize>,
    investing: Vec<usize>,
    bequeathing: Vec<usize>,
    estates: BTreeSet<Identity>,
}

impl SettlementSelection {
    fn requested(context: &SettlementContext<'_>, requests: &[PendingRecord]) -> Result<Self> {
        let nobody = RowSet::within(context.metadata.actors.len());
        let empty = Self {
            selected: nobody.clone(),
            firms: nobody,
            closing: Vec::new(),
            investing: Vec::new(),
            bequeathing: Vec::new(),
            estates: BTreeSet::new(),
        };
        requests
            .iter()
            .filter(|record| {
                !matches!(
                    record.request.decode(),
                    Request::None | Request::Move(_) | Request::Arrive | Request::Part(_)
                )
            })
            .try_fold(empty, |selection, record| {
                selection.request(context, record)
            })
    }

    fn request(mut self, context: &SettlementContext<'_>, record: &PendingRecord) -> Result<Self> {
        let actor = record.actor as usize;
        self.selected.insert(actor);
        match record.request.decode() {
            Request::Invest(target) | Request::Join(target) => {
                let Row(owner) = context.metadata.actors.at(target).owner;
                self.selected.insert(target);
                self.firms.insert(target);
                self.investing.extend([actor, owner]);
            }
            Request::Purchase(target) => {
                self.selected.insert(target);
                self.firms.insert(target);
            }
            Request::Close => {
                self.firms.insert(actor);
                self.closing.push(actor);
            }
            Request::Estate => {
                let identity = context.metadata.actors.at(actor).identity;
                self.estates.insert(identity);
                let successor = context.successor(identity, actor)?;
                self.selected.extend(successor);
                self.bequeathing
                    .extend(successor.into_iter().chain([actor]));
            }
            _ => (),
        }
        Ok(self)
    }

    fn thorough(
        &self,
        scenario: &Scenario,
        metadata: &State,
        owned: &HashMap<Identity, usize>,
    ) -> Result<RowSlots> {
        let holders = self
            .closing
            .iter()
            .filter_map(|&firm| owned.get(&metadata.actors.at(firm).identity))
            .flat_map(|&position| &metadata.ownership[position].shares)
            .map(|share| share.household)
            .collect();
        let investing = match self.closing.is_empty() {
            true => &[],
            false => self.investing.as_slice(),
        };
        let nobody = RowSet::within(metadata.actors.len());
        Ok(nobody
            .joined(shareholder_rows(scenario, metadata, holders)?)
            .joined(self.closing.iter().chain(investing).copied())
            .joined(self.bequeathing.iter().copied())
            .into())
    }

    fn with_inherited_firms(mut self, metadata: &State) -> Self {
        let inherited = metadata
            .ownership
            .iter()
            .filter(|ownership| {
                ownership
                    .shares
                    .iter()
                    .any(|share| self.estates.contains(&share.household))
            })
            .map(|ownership| ownership.firm)
            .collect::<BTreeSet<_>>();
        let rows = metadata
            .actors
            .firm_indices()
            .filter(|&index| inherited.contains(&metadata.actors.at(index).identity))
            .collect::<Vec<_>>();
        self.selected.extend(rows);
        self.firms.extend(
            self.selected
                .iter()
                .filter(|&index| metadata.actors.is_firm(index)),
        );
        self
    }

    fn with_companies(mut self, metadata: &State) -> Self {
        let founders = CompanyFounders::of(metadata);
        let company_of = |index| founders.company(metadata.actors.at(index).identity);
        let companies = self.firms.iter().map(company_of).collect::<HashSet<_>>();
        let members = metadata
            .actors
            .firm_indices()
            .filter(|&index| companies.contains(&company_of(index)))
            .collect::<Vec<_>>();
        self.firms.extend(members.iter().copied());
        self.selected.extend(members);
        self
    }
}

struct IssuedShares {
    ownership: Vec<Ownership>,
    founders: Vec<usize>,
    shareholders: BTreeSet<Identity>,
}

impl IssuedShares {
    fn new(metadata: &State, owned: &HashMap<Identity, usize>, firms: &RowSet) -> Result<Self> {
        let empty = Self {
            ownership: Vec::new(),
            founders: Vec::new(),
            shareholders: BTreeSet::new(),
        };
        firms
            .iter()
            .try_fold(empty, |shares, firm| shares.issue(metadata, owned, firm))
    }

    fn issue(
        mut self,
        metadata: &State,
        owned: &HashMap<Identity, usize>,
        firm: usize,
    ) -> Result<Self> {
        let actor = metadata.actors.at(firm);
        let Row(founder) = actor.owner;
        let founder_identity = metadata.actors.at(founder).identity;
        self.founders.push(founder);
        let &position = owned
            .get(&actor.identity)
            .context("settlement requires issued shares")?;
        let issued = &metadata.ownership[position];
        self.ownership.push(issued.clone());
        self.shareholders.extend(
            issued
                .shares
                .iter()
                .map(|share| share.household)
                .filter(|&household| household != founder_identity),
        );
        Ok(self)
    }
}

fn shareholder_rows(
    scenario: &Scenario,
    metadata: &State,
    shareholders: BTreeSet<Identity>,
) -> Result<Vec<usize>> {
    let identities = metadata.actors.identities();
    let mut rows = Vec::new();
    let mut missing = BTreeSet::new();
    for identity in shareholders {
        match scenario
            .row_of(identity)
            .filter(|&Row(row)| identities.get(row) == Some(&identity))
        {
            Some(Row(row)) => rows.push(row),
            None => {
                missing.insert(identity);
            }
        }
    }
    if !missing.is_empty() {
        rows.extend(
            identities
                .iter()
                .enumerate()
                .filter(|(_, identity)| missing.remove(*identity))
                .map(|(row, _)| row),
        );
    }
    missing
        .is_empty()
        .then_some(rows)
        .context("settlement shareholder is missing")
}
