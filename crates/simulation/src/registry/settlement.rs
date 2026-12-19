use super::staging::{LivingRows, Selection, StagedRows, Transfer, transfer};
use super::{
    Lineage, RegistrySource, World, metadata,
    records::PendingRecord,
    request::{Request, RequestKind, RequestWord},
    staged_state,
};
use anyhow::{Context, Result};
use bad_econ_compute::storage::layout::{NO_ACTOR, encode};
use bad_econ_domain::{
    ActorRows, BASE_FIELDS, Identity, Row, Scenario, State, company::Company, enterprise::Ownership,
};
use bad_econ_economy::buffers::DeviceEconomy;
use bad_econ_enterprise::LivingHouseholds;
use burn_wgpu::CubeTensor;
use std::{
    cell::OnceCell,
    collections::{BTreeMap, BTreeSet},
};
mod moves;
mod tiles;

enum SettlementValues {
    Rows(CubeTensor),
    Changes(tiles::TileChanges),
}

pub(crate) struct SettlementBatch {
    pub issues: Vec<ShareIssue>,
    pub companies: Option<Vec<Company>>,
    pub owners: Vec<OwnerChange>,
    pub selection: Selection,
    values: SettlementValues,
    moves: moves::IndependentMoves,
}

pub(crate) struct ShareIssue {
    position: usize,
    ownership: Ownership,
}

struct DeliveryColumns {
    rows: usize,
    delivering: Vec<usize>,
    fields: usize,
}

impl DeliveryColumns {
    fn new(scenario: &Scenario, rows: usize, delivering: Vec<usize>) -> Self {
        Self {
            fields: match delivering.as_slice() {
                [] => BASE_FIELDS,
                _ => scenario.layout().ring_end(),
            },
            rows,
            delivering,
        }
    }

    fn start(&self) -> usize {
        self.rows * BASE_FIELDS
    }

    fn cells(&self) -> impl Iterator<Item = usize> + '_ {
        (BASE_FIELDS..self.fields).flat_map(move |field| {
            self.delivering
                .iter()
                .map(move |slot| field * self.rows + slot)
        })
    }

    fn spread(&self, values: &mut [u64], staged: usize) {
        let delivered = values[self.start()..staged].to_vec();
        values[self.start()..staged].fill(0);
        self.cells()
            .zip(delivered)
            .for_each(|(cell, value)| values[cell] = value);
    }

    fn staged(&self, mut values: Vec<u64>) -> Vec<u64> {
        let delivered = self.cells().map(|cell| values[cell]).collect::<Vec<_>>();
        values.truncate(self.start());
        values.extend(delivered);
        values
    }
}

struct SelectedRows {
    rows: Vec<usize>,
    slots: Vec<u32>,
}

impl SelectedRows {
    fn new(actors: usize, rows: Vec<usize>) -> Self {
        let slots = rows
            .iter()
            .zip(0..)
            .fold(vec![NO_ACTOR; actors], |mut slots, (&row, slot)| {
                slots[row] = slot;
                slots
            });
        Self { rows, slots }
    }

    fn slot(&self, row: usize) -> Option<usize> {
        self.slots
            .get(row)
            .filter(|&&slot| slot != NO_ACTOR)
            .map(|&slot| slot as usize)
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
        day: u64,
        lineage: Lineage<'_>,
        living: &LivingRows,
    ) -> Result<Option<Self>> {
        Self::required(requests)
            .then(|| Self::prepare(source, requests, day, lineage, living))
            .transpose()
    }

    fn prepare(
        source: RegistrySource<'_>,
        requests: &[PendingRecord],
        day: u64,
        lineage: Lineage<'_>,
        living: &LivingRows,
    ) -> Result<Self> {
        let RegistrySource {
            device,
            scenario,
            metadata,
            state,
            shape,
        } = source;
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
        let owned = metadata
            .ownership
            .iter()
            .enumerate()
            .map(|(position, ownership)| (ownership.firm, position))
            .collect::<BTreeMap<_, _>>();
        let issued = IssuedShares::new(metadata, &owned, &selection.firms)?;
        let shareholders = shareholder_rows(scenario, metadata, issued.shareholders)?;
        let actors = metadata.actors.len();
        let settling = moves::SettlingRows::connected(
            actors,
            requests,
            selection
                .selected
                .into_iter()
                .chain(issued.founders)
                .chain(shareholders),
        );
        let moves = moves::IndependentMoves::new(device, requests, &settling);
        let selected = SelectedRows::new(actors, settling.rows());
        let delivering = match requested(RequestKind::Close) {
            true => selected.rows.clone(),
            false => selection.delivering.into_iter().collect(),
        };
        let staged = StagedRows::new(
            device,
            shape,
            &selected.rows,
            &delivering,
            "settlement staging",
        )?;
        let deliveries = DeliveryColumns::new(
            scenario,
            selected.rows.len(),
            delivering
                .iter()
                .filter_map(|&row| selected.slot(row))
                .collect(),
        );
        let tiles = tiles::GatheredTiles::supported(device, staged.elements)
            .then(|| {
                tiles::GatheredTiles::read(
                    device,
                    state,
                    &staged.selection,
                    staged.shape,
                    staged.elements,
                )
            })
            .transpose()?;
        let mut values = vec![0; deliveries.rows * deliveries.fields];
        match &tiles {
            Some(tiles) => tiles.unpack(&mut values[..staged.elements]),
            None => values[..staged.elements].copy_from_slice(&staged.read(device, state)?),
        }
        deliveries.spread(&mut values, staged.elements);
        let mut compact = State {
            day,
            ownership: issued.ownership,
            companies: metadata.companies.clone(),
            ..staged_state(
                metadata,
                selected
                    .rows
                    .iter()
                    .map(|&index| {
                        let mut actor = metadata.actors.at(index);
                        actor.owner = selected
                            .slot(actor.owner.0)
                            .map_or(Row(NO_ACTOR as usize), Row);
                        actor
                    })
                    .collect(),
                values,
            )
        };
        let mut actions = vec![RequestWord::NONE; selected.rows.len()];
        for record in requests.iter().filter(|record| record.request.is_some()) {
            if let Some(actor) = selected.slot(record.actor as usize) {
                actions[actor] = match record.request.decode() {
                    Request::Move(target) | Request::Invest(target) | Request::Purchase(target) => {
                        record
                            .request
                            .retarget(selected.slot(target).context("missing settlement target")?)
                    }
                    _ => record.request,
                };
            }
        }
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
            selection: staged.selection,
            moves,
            values: match tiles {
                Some(tiles) => SettlementValues::Changes(tiles.changes(device, &values)),
                None => {
                    SettlementValues::Rows(device.tensor(bytemuck::cast_slice(&encode(&values))))
                }
            },
        })
    }

    pub fn update_owners(&self, actors: &mut ActorRows) {
        for change in &self.owners {
            let mut actor = actors.at(change.firm);
            actor.owner = change.owner;
            actors.set(change.firm, actor);
        }
    }

    pub fn reorganizes(&self) -> bool {
        !self.owners.is_empty() || self.companies.is_some()
    }

    pub fn patch_owners(&self, world: &World, buffer: CubeTensor, rows: &ActorRows) -> CubeTensor {
        match self.owners.as_slice() {
            [] => buffer,
            owners => metadata::patch_actors(
                &world.device,
                &world.scenario,
                &buffer,
                rows,
                owners.iter().map(|change| change.firm),
            ),
        }
    }

    pub fn update_shares(&mut self, metadata: &mut State) {
        if let Some(companies) = self.companies.take() {
            metadata.companies = companies;
        }
        for ShareIssue {
            position,
            ownership,
        } in self.issues.drain(..)
        {
            metadata.ownership[position] = ownership;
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

    pub fn apply(
        &self,
        gpu: DeviceEconomy<'_>,
        requests: &CubeTensor,
        control: &CubeTensor,
        day: u32,
    ) {
        self.moves.apply(gpu, requests, control, day);
        let device = gpu.device;
        let state = gpu.state;
        let shape = gpu.config.shape();
        match &self.values {
            SettlementValues::Rows(values) => transfer(
                device,
                values,
                state,
                &self.selection,
                shape,
                Transfer::Scatter,
            ),
            SettlementValues::Changes(changes) => {
                changes.apply(device, state, &self.selection, shape)
            }
        }
    }
}

struct SettlementContext<'a> {
    scenario: &'a Scenario,
    metadata: &'a State,
    lineage: Lineage<'a>,
    living: &'a LivingRows,
    households: OnceCell<LivingHouseholds>,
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
                .households
                .get_or_init(|| {
                    LivingHouseholds::new(&self.metadata.actors, |row| self.living.contains(row))
                })
                .nearest(
                    self.scenario.config().property.as_ref(),
                    self.metadata.actors.at(estate).position,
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
