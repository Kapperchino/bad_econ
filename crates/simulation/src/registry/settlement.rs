use super::{
    Lineage, ProfileChanges, RegistrySource,
    records::PendingRecord,
    request::{Request, RequestKind, RequestWord},
    staged_state,
    staging::StagedRows,
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    parallel::{columns::WordPatch, sparse::resident_zeros},
    storage::layout::NO_ACTOR,
};
use bad_econ_core::{operator::RowMask, stream::StreamStore, world::TableStore};
use bad_econ_domain::{
    Actor, ActorRows, BASE_FIELDS, Identity, Row, Scenario, State, company::Company,
    enterprise::Ownership,
};
use bad_econ_economy::accounting::audit::Suspect;
use bad_econ_enterprise::HouseholdIndex;
use bad_econ_world::{tables::Actor as ActorTable, world::World};
use std::{
    cell::OnceCell,
    collections::{BTreeMap, BTreeSet, HashSet},
};
mod moves;

pub(crate) struct SettlementBatch {
    pub issues: Vec<ShareIssue>,
    pub companies: Option<Vec<Company>>,
    pub owners: Vec<OwnerChange>,
    pub settled: TableStore,
    changes: Vec<WordPatch>,
    moves: moves::IndependentMoves,
}

pub(crate) struct ShareIssue {
    position: usize,
    ownership: Ownership,
}

enum Delivering {
    Everyone,
    Slots(Vec<usize>),
}

struct DeliveryColumns {
    rows: usize,
    delivering: Delivering,
    fields: usize,
}

impl DeliveryColumns {
    fn new(scenario: &Scenario, rows: usize, delivering: Delivering) -> Self {
        Self {
            fields: match &delivering {
                Delivering::Slots(slots) if slots.is_empty() => BASE_FIELDS,
                Delivering::Slots(_) | Delivering::Everyone => scenario.layout().ring_end(),
            },
            rows,
            delivering,
        }
    }

    fn start(&self) -> usize {
        self.rows * BASE_FIELDS
    }

    fn cells<'a>(&'a self, slots: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
        (BASE_FIELDS..self.fields)
            .flat_map(move |field| slots.iter().map(move |slot| field * self.rows + slot))
    }

    fn spread(&self, mut values: Vec<u64>) -> Vec<u64> {
        match &self.delivering {
            Delivering::Everyone => values,
            Delivering::Slots(slots) => {
                let delivered = values.split_off(self.start());
                values.resize(self.rows * self.fields, 0);
                self.cells(slots)
                    .zip(delivered)
                    .for_each(|(cell, value)| values[cell] = value);
                values
            }
        }
    }

    fn staged(&self, mut values: Vec<u64>) -> Vec<u64> {
        match &self.delivering {
            Delivering::Everyone => values,
            Delivering::Slots(slots) => {
                let delivered = self.cells(slots).map(|cell| values[cell]);
                let delivered = delivered.collect::<Vec<_>>();
                values.truncate(self.start());
                values.extend(delivered);
                values
            }
        }
    }
}

struct SelectedRows {
    rows: Vec<usize>,
}

impl SelectedRows {
    fn slot(&self, row: usize) -> Option<usize> {
        self.rows.binary_search(&row).ok()
    }

    fn actors(&self, actors: &ActorRows) -> ActorRows {
        self.rows
            .iter()
            .map(|&row| {
                let actor = actors.at(row);
                Actor {
                    owner: self.slot(actor.owner.0).map_or(Row(NO_ACTOR as usize), Row),
                    ..actor
                }
            })
            .collect()
    }

    fn actions(&self, requests: &[PendingRecord]) -> Result<Vec<RequestWord>> {
        requests
            .iter()
            .filter(|record| record.request.is_some())
            .filter_map(|record| Some((self.slot(record.actor as usize)?, record.request)))
            .try_fold(
                vec![RequestWord::NONE; self.rows.len()],
                |mut actions, (slot, request)| {
                    actions[slot] = match request.decode() {
                        Request::Move(target)
                        | Request::Invest(target)
                        | Request::Purchase(target) => request
                            .retarget(self.slot(target).context("missing settlement target")?),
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
                Request::Close | Request::Estate | Request::Invest(_) | Request::Purchase(_)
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
            scenario,
            clock,
            core,
            ..
        } = world;
        let device = &core.device;
        let requested = |kind: RequestKind| requests.iter().any(|record| record.request.is(kind));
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
            .map(|&firm| metadata.actors.at(firm).identity)
            .collect::<HashSet<_>>();
        let owned = metadata
            .ownership
            .iter()
            .enumerate()
            .filter(|(_, ownership)| settled.contains(&ownership.firm))
            .map(|(position, ownership)| (ownership.firm, position))
            .collect::<BTreeMap<_, _>>();
        let issued = IssuedShares::new(metadata, &owned, &selection.firms)?;
        let shareholders = shareholder_rows(scenario, metadata, issued.shareholders)?;
        let settling = moves::SettlingRows::connected(
            metadata.actors.len(),
            requests,
            selection
                .selected
                .into_iter()
                .chain(issued.founders)
                .chain(shareholders),
        );
        let selected = SelectedRows {
            rows: settling.rows(),
        };
        let delivering = selection.delivering.into_iter().collect::<Vec<_>>();
        let (delivering, slots) = match requested(RequestKind::Close) {
            true => (selected.rows.as_slice(), Delivering::Everyone),
            false => (
                delivering.as_slice(),
                Delivering::Slots(
                    delivering
                        .iter()
                        .filter_map(|&row| selected.slot(row))
                        .collect(),
                ),
            ),
        };
        let staged = StagedRows::new(source, &selected.rows, delivering, "settlement staging")?;
        let deliveries = DeliveryColumns::new(scenario, selected.rows.len(), slots);
        let awaited = staged.request(device);
        device.flush()?;
        let moves = moves::IndependentMoves::new(requests, &settling);
        let actions = selected.actions(requests)?;
        let actors = selected.actors(&metadata.actors);
        let mut values = resident_zeros(staged.ticks());
        let held = awaited.read(device)?;
        held.lay(&mut values);
        let mut compact = State {
            day: clock.day,
            ownership: issued.ownership,
            companies: metadata.companies.clone(),
            ..staged_state(metadata, actors, deliveries.spread(values))
        };
        let previous_owners = compact
            .actors
            .iter()
            .map(|actor| actor.owner)
            .collect::<Vec<_>>();
        bad_econ_enterprise::transitions_in_rows(&mut compact, scenario, &actions, |row| {
            selected.rows[row]
        })?;
        let companies = (compact.companies != metadata.companies).then_some(compact.companies);
        let owners = compact
            .actors
            .iter()
            .enumerate()
            .filter(|(index, actor)| actor.owner != previous_owners[*index])
            .map(|(index, actor)| OwnerChange {
                firm: selected.rows[index],
                owner: Row(selected.rows[actor.owner.0]),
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
        let values = deliveries.staged(compact.values);
        Ok(Self {
            companies,
            issues,
            owners,
            settled: Suspect::listed(
                device,
                &selected
                    .rows
                    .iter()
                    .map(|&row| row as u32)
                    .collect::<Vec<_>>(),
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

    pub fn apply(&self, world: &World, petitions: StreamStore) {
        world.amend::<ActorTable>(&self.changes);
        self.moves.apply(world, petitions);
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

#[derive(Default)]
struct SettlementSelection {
    selected: BTreeSet<usize>,
    firms: BTreeSet<usize>,
    estates: BTreeSet<Identity>,
    delivering: BTreeSet<usize>,
}

impl SettlementSelection {
    fn requested(context: &SettlementContext<'_>, requests: &[PendingRecord]) -> Result<Self> {
        requests
            .iter()
            .filter(|record| {
                !matches!(
                    record.request.decode(),
                    Request::None | Request::Move(_) | Request::Arrive
                )
            })
            .try_fold(Self::default(), |selection, record| {
                selection.request(context, record)
            })
    }

    fn request(mut self, context: &SettlementContext<'_>, record: &PendingRecord) -> Result<Self> {
        let actor = record.actor as usize;
        self.selected.insert(actor);
        match record.request.decode() {
            Request::Invest(target) | Request::Purchase(target) => {
                self.selected.insert(target);
                self.firms.insert(target);
            }
            Request::Close => {
                self.firms.insert(actor);
            }
            Request::Estate => {
                let identity = context.metadata.actors.at(actor).identity;
                self.estates.insert(identity);
                let successor = context.successor(identity, actor)?;
                self.selected.extend(successor);
                self.delivering.extend(successor.into_iter().chain([actor]));
            }
            _ => (),
        }
        Ok(self)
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
            .collect::<BTreeSet<_>>();
        self.firms.extend(&rows);
        self.selected.extend(rows);
        self.firms.extend(
            self.selected
                .iter()
                .copied()
                .filter(|&index| metadata.actors.is_firm(index)),
        );
        self
    }

    fn with_companies(mut self, metadata: &State) -> Self {
        let founders = metadata.company_founders();
        let company_of = |index| {
            let id = metadata.actors.at(index).identity;
            founders.get(&id).copied().unwrap_or(id)
        };
        let companies = self
            .firms
            .iter()
            .copied()
            .map(company_of)
            .collect::<BTreeSet<_>>();
        let members = metadata
            .actors
            .firm_indices()
            .filter(|&index| companies.contains(&company_of(index)))
            .collect::<BTreeSet<_>>();
        self.firms.extend(&members);
        self.selected.extend(members);
        self
    }
}

struct IssuedShares {
    ownership: Vec<Ownership>,
    founders: BTreeSet<usize>,
    shareholders: BTreeSet<Identity>,
}

impl IssuedShares {
    fn new(
        metadata: &State,
        owned: &BTreeMap<Identity, usize>,
        firms: &BTreeSet<usize>,
    ) -> Result<Self> {
        let empty = Self {
            ownership: Vec::with_capacity(firms.len()),
            founders: BTreeSet::new(),
            shareholders: BTreeSet::new(),
        };
        firms
            .iter()
            .try_fold(empty, |shares, &firm| shares.issue(metadata, owned, firm))
    }

    fn issue(
        mut self,
        metadata: &State,
        owned: &BTreeMap<Identity, usize>,
        firm: usize,
    ) -> Result<Self> {
        let actor = metadata.actors.at(firm);
        let Row(founder) = actor.owner;
        let founder_identity = metadata.actors.at(founder).identity;
        self.founders.insert(founder);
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
) -> Result<BTreeSet<usize>> {
    let identities = metadata.actors.identities();
    let mut rows = BTreeSet::new();
    let mut missing = BTreeSet::new();
    for identity in shareholders {
        match scenario
            .row_of(identity)
            .filter(|&Row(row)| identities.get(row) == Some(&identity))
        {
            Some(Row(row)) => rows.insert(row),
            None => missing.insert(identity),
        };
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
