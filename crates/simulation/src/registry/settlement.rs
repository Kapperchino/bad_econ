use super::staging::{LivingRows, StagedRows, Transfer, transfer};
use super::{
    MigrationRegistry, RegistrySource,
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
    pub ownership: Option<Vec<Ownership>>,
    pub companies: Option<Vec<Company>>,
    pub owners: Vec<OwnerChange>,
    pub indices: CubeTensor,
    values: SettlementValues,
    moves: moves::IndependentMoves,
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
        migrations: &MigrationRegistry,
    ) -> Result<Option<Self>> {
        Self::required(requests)
            .then(|| Self::prepare(source, requests, day, migrations))
            .transpose()
    }

    fn prepare(
        source: RegistrySource<'_>,
        requests: &[PendingRecord],
        day: u64,
        migrations: &MigrationRegistry,
    ) -> Result<Self> {
        let RegistrySource {
            device,
            scenario,
            metadata,
            state,
            shape,
        } = source;
        let requested = |kind: RequestKind| requests.iter().any(|record| record.request.is(kind));
        let living = requested(RequestKind::Estate)
            .then(|| LivingRows::read(device, state, shape, metadata.actors.len()))
            .transpose()?
            .unwrap_or_default();
        let context = SettlementContext {
            scenario,
            metadata,
            migrations,
            living: &living,
            households: OnceCell::new(),
        };
        let selection = SettlementSelection::requested(&context, requests)?
            .with_inherited_firms(metadata)
            .with_companies(metadata);
        let owned = metadata
            .ownership
            .iter()
            .map(|ownership| (ownership.firm, ownership))
            .collect::<BTreeMap<_, _>>();
        let issued = IssuedShares::new(metadata, &owned, &selection.firms)?;
        let shareholders = shareholder_rows(scenario, metadata, issued.shareholders)?;
        let mut selected = selection
            .selected
            .into_iter()
            .chain(issued.founders)
            .chain(shareholders)
            .collect::<BTreeSet<_>>();
        let moves = moves::IndependentMoves::new(device, requests, &mut selected);
        let selected = selected.into_iter().collect::<Vec<_>>();
        let fields = match requested(RequestKind::Close) || requested(RequestKind::Estate) {
            true => scenario.layout().ring_end(),
            false => BASE_FIELDS,
        };
        let staged = StagedRows::new(device, shape, &selected, "settlement staging", fields)?;
        let tiles = tiles::GatheredTiles::supported(device, staged.elements)
            .then(|| {
                tiles::GatheredTiles::read(
                    device,
                    state,
                    &staged.indices,
                    staged.shape,
                    staged.elements,
                )
            })
            .transpose()?;
        let values = match &tiles {
            Some(tiles) => tiles.unpack(staged.elements),
            None => staged.read(device, state)?,
        };
        let mut compact = State {
            day,
            ownership: issued.ownership,
            companies: metadata.companies.clone(),
            ..staged_state(
                metadata,
                selected
                    .iter()
                    .map(|&index| {
                        let mut actor = metadata.actors.at(index);
                        actor.owner = selected
                            .binary_search(&actor.owner.0)
                            .map_or(Row(NO_ACTOR as usize), Row);
                        actor
                    })
                    .collect(),
                values,
            )
        };
        let mut actions = vec![RequestWord::NONE; selected.len()];
        for record in requests.iter().filter(|record| record.request.is_some()) {
            if let Ok(actor) = selected.binary_search(&(record.actor as usize)) {
                actions[actor] = match record.request.decode() {
                    Request::Move(target) | Request::Invest(target) | Request::Purchase(target) => {
                        record.request.retarget(
                            selected
                                .binary_search(&target)
                                .ok()
                                .context("missing settlement target")?,
                        )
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
            selected[row]
        })?;
        let companies = (compact.companies != metadata.companies).then_some(compact.companies);
        let owners = compact
            .actors
            .iter()
            .enumerate()
            .filter(|(index, actor)| actor.owner != previous_owners[*index])
            .map(|(index, actor)| OwnerChange {
                firm: selected[index],
                owner: Row(selected[actor.owner.0]),
            })
            .collect();
        let changed = compact
            .ownership
            .into_iter()
            .filter(|issued| owned.get(&issued.firm).copied() != Some(issued))
            .map(|issued| (issued.firm, issued))
            .collect::<BTreeMap<_, _>>();
        let ownership = (!changed.is_empty()).then(|| {
            metadata
                .ownership
                .iter()
                .map(|issued| changed.get(&issued.firm).unwrap_or(issued).clone())
                .collect()
        });
        Ok(Self {
            companies,
            ownership,
            owners,
            indices: staged.indices,
            moves,
            values: match tiles {
                Some(tiles) => SettlementValues::Changes(tiles.changes(device, &compact.values)),
                None => SettlementValues::Rows(
                    device.tensor(bytemuck::cast_slice(&encode(&compact.values))),
                ),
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

    pub fn update_shares(&mut self, metadata: &mut State) {
        if let Some(companies) = self.companies.take() {
            metadata.companies = companies;
        }
        if let Some(ownership) = self.ownership.take() {
            metadata.ownership = ownership;
        }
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
                &self.indices,
                shape,
                Transfer::Scatter,
            ),
            SettlementValues::Changes(changes) => {
                changes.apply(device, state, &self.indices, shape)
            }
        }
    }
}

struct SettlementContext<'a> {
    scenario: &'a Scenario,
    metadata: &'a State,
    migrations: &'a MigrationRegistry,
    living: &'a LivingRows,
    households: OnceCell<LivingHouseholds>,
}

impl SettlementContext<'_> {
    fn successor(&self, identity: Identity, estate: usize) -> Result<Option<usize>> {
        match self
            .migrations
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
                self.selected.extend(context.successor(identity, actor)?);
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
        owned: &BTreeMap<Identity, &Ownership>,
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
        owned: &BTreeMap<Identity, &Ownership>,
        firm: usize,
    ) -> Result<Self> {
        let actor = metadata.actors.at(firm);
        let Row(founder) = actor.owner;
        let founder_identity = metadata.actors.at(founder).identity;
        self.founders.insert(founder);
        let issued = owned
            .get(&actor.identity)
            .context("settlement requires issued shares")?;
        self.ownership.push((*issued).clone());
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
