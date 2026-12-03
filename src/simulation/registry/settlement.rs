use super::staging::{LivingRows, StagedRows, Staging, Transfer, transfer};
use super::{
    MigrationRegistry,
    records::PendingRecord,
    request::{RequestKind, RequestWord},
};
use crate::domain::{ActorRows, BASE_FIELDS, Good, Scenario, State, enterprise::Ownership};
use crate::simulation::{Device, encode, enterprise, storage::layout::NO_ACTOR};
use anyhow::{Context, Result, anyhow};
use burn_wgpu::CubeTensor;
use std::collections::{BTreeMap, BTreeSet};
mod moves;
mod tiles;

enum SettlementValues {
    Rows(CubeTensor),
    Changes(tiles::TileChanges),
}

pub(in crate::simulation) struct SettlementBatch {
    pub ownership: Option<Vec<Ownership>>,
    pub companies: Option<Vec<crate::domain::company::Company>>,
    pub owners: Vec<OwnerChange>,
    pub readback_bytes: u64,
    indices: CubeTensor,
    values: SettlementValues,
    moves: moves::IndependentMoves,
}

pub(in crate::simulation) struct OwnerChange {
    pub firm: usize,
    owner: u32,
}

impl SettlementBatch {
    pub fn required(requests: &[PendingRecord]) -> bool {
        requests.iter().any(|record| {
            matches!(
                record.request.kind(),
                Some(
                    RequestKind::Close
                        | RequestKind::Estate
                        | RequestKind::Invest
                        | RequestKind::Purchase
                )
            )
        })
    }

    pub fn new(
        device: &Device,
        scenario: &Scenario,
        metadata: &State,
        state: &CubeTensor,
        requests: &[PendingRecord],
        day: u64,
        migrations: &MigrationRegistry,
    ) -> Result<Option<Self>> {
        match Self::required(requests) {
            false => Ok(None),
            true => Self::prepare(device, scenario, metadata, state, requests, day, migrations)
                .map(Some),
        }
    }

    fn prepare(
        device: &Device,
        scenario: &Scenario,
        metadata: &State,
        state: &CubeTensor,
        requests: &[PendingRecord],
        day: u64,
        migrations: &MigrationRegistry,
    ) -> Result<Self> {
        let living = match requests
            .iter()
            .any(|record| record.request.is(RequestKind::Estate))
        {
            true => LivingRows::read(device, state, scenario.fields(), metadata.actors.len())?,
            false => LivingRows::default(),
        };
        let context = SettlementContext {
            scenario,
            metadata,
            migrations,
            living: &living,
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
        if crate::simulation::profiling_day(day)
            && std::env::var_os("BAD_ECON_PROFILE_REGISTRY").is_some()
        {
            let tiles = selected
                .iter()
                .map(|actor| actor / crate::simulation::economy::accounting::audit::TILE_ACTORS)
                .collect::<BTreeSet<_>>()
                .len();
            eprintln!(
                "REGISTRY {day} Settlement actors={} total_actors={} tiles={tiles} total_tiles={}",
                selected.len(),
                metadata.actors.len(),
                metadata
                    .actors
                    .len()
                    .div_ceil(crate::simulation::economy::accounting::audit::TILE_ACTORS),
            );
        }
        let fields = match requests.iter().any(|record| {
            matches!(
                record.request.kind(),
                Some(RequestKind::Close | RequestKind::Estate)
            )
        }) {
            true => BASE_FIELDS + 2 * scenario.ring() * Good::COUNT,
            false => BASE_FIELDS,
        };
        let staged = StagedRows::new(
            device,
            state,
            scenario.fields(),
            &selected,
            Staging::Settlement { fields },
        )?;
        let tiles = tiles::GatheredTiles::supported(device, staged.elements)
            .then(|| {
                tiles::GatheredTiles::read(
                    device,
                    state,
                    &staged.indices,
                    staged.stride,
                    staged.elements,
                )
            })
            .transpose()?;
        let readback_bytes = living.readback_bytes()
            + tiles
                .as_ref()
                .map_or(staged.readback_bytes(), |tiles| tiles.readback_bytes());
        let values = match &tiles {
            Some(tiles) => tiles.unpack(staged.elements),
            None => staged.read(device, state)?,
        };
        let mut compact = State {
            day,
            ownership: issued.ownership,
            companies: metadata.companies.clone(),
            ..super::staged_state(
                metadata,
                selected
                    .iter()
                    .map(|&index| {
                        let mut actor = metadata.actors.at(index);
                        actor.owner = selected
                            .binary_search(&(actor.owner as usize))
                            .map_or(NO_ACTOR, |row| row as u32);
                        actor
                    })
                    .collect(),
                values,
            )
        };
        let mut actions = vec![RequestWord::NONE; selected.len()];
        for record in requests.iter().filter(|record| record.request.is_some()) {
            if let Ok(actor) = selected.binary_search(&(record.actor as usize)) {
                actions[actor] = match record.request.kind() {
                    Some(RequestKind::Move | RequestKind::Invest | RequestKind::Purchase) => {
                        record.request.retarget(
                            selected
                                .binary_search(&record.request.target())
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
        enterprise::transitions_in_rows(&mut compact, scenario, &actions, |row| selected[row])?;
        let companies = (compact.companies != metadata.companies).then_some(compact.companies);
        let owners = compact
            .actors
            .iter()
            .enumerate()
            .filter(|(index, actor)| actor.owner != previous_owners[*index])
            .map(|(index, actor)| OwnerChange {
                firm: selected[index],
                owner: selected[actor.owner as usize] as u32,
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
            readback_bytes,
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

    pub fn indices(&self) -> &CubeTensor {
        &self.indices
    }

    pub fn apply(
        &self,
        gpu: crate::simulation::DeviceEconomy<'_>,
        requests: &CubeTensor,
        control: &CubeTensor,
        day: u32,
    ) {
        self.moves.apply(gpu, requests, control, day);
        let device = gpu.device;
        let state = gpu.state;
        let actors = gpu.config.state_stride as usize;
        match &self.values {
            SettlementValues::Rows(values) => transfer(
                device,
                values,
                state,
                &self.indices,
                actors,
                Transfer::Scatter,
            ),
            SettlementValues::Changes(changes) => {
                changes.apply(device, state, &self.indices, actors)
            }
        }
    }
}

struct SettlementContext<'a> {
    scenario: &'a Scenario,
    metadata: &'a State,
    migrations: &'a MigrationRegistry,
    living: &'a LivingRows,
}

impl SettlementContext<'_> {
    fn successor(&self, identity: u64, estate: usize) -> Result<Option<usize>> {
        match self
            .migrations
            .children(identity)
            .find(|&row| self.living.contains(row))
        {
            Some(heir) => Ok(Some(heir)),
            None => enterprise::nearest_living_household(
                &self.metadata.actors,
                self.scenario.config().property.as_ref(),
                estate,
                |row| self.living.contains(row),
            ),
        }
    }
}

#[derive(Default)]
struct SettlementSelection {
    selected: BTreeSet<usize>,
    firms: BTreeSet<usize>,
    estates: BTreeSet<u64>,
}

impl SettlementSelection {
    fn requested(context: &SettlementContext<'_>, requests: &[PendingRecord]) -> Result<Self> {
        requests
            .iter()
            .filter(|record| {
                record.request.is_some()
                    && !matches!(
                        record.request.kind(),
                        Some(RequestKind::Move | RequestKind::Arrive)
                    )
            })
            .try_fold(Self::default(), |selection, record| {
                selection.request(context, record)
            })
    }

    fn request(mut self, context: &SettlementContext<'_>, record: &PendingRecord) -> Result<Self> {
        let actor = record.actor as usize;
        self.selected.insert(actor);
        match record.request.kind() {
            Some(RequestKind::Invest | RequestKind::Purchase) => {
                let target = record.request.target();
                self.selected.insert(target);
                self.firms.insert(target);
            }
            Some(RequestKind::Close) => {
                self.firms.insert(actor);
            }
            Some(RequestKind::Estate) => {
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
                .filter(|&index| metadata.actors.at(index).kind > 0),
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
    shareholders: BTreeSet<u64>,
}

impl IssuedShares {
    fn new(
        metadata: &State,
        owned: &BTreeMap<u64, &Ownership>,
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
        owned: &BTreeMap<u64, &Ownership>,
        firm: usize,
    ) -> Result<Self> {
        let actor = metadata.actors.at(firm);
        let founder = actor.owner as usize;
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
    shareholders: BTreeSet<u64>,
) -> Result<BTreeSet<usize>> {
    let identities = metadata.actors.identities();
    let (indexed, unindexed) = shareholders.into_iter().fold(
        (BTreeSet::new(), BTreeSet::new()),
        |(mut indexed, mut unindexed), identity| {
            match scenario
                .index_of(identity)
                .filter(|&row| identities.get(row) == Some(&identity))
            {
                Some(row) => indexed.insert(row),
                None => unindexed.insert(identity),
            };
            (indexed, unindexed)
        },
    );
    let (scanned, missing) = match unindexed.is_empty() {
        true => (BTreeSet::new(), unindexed),
        false => identities.iter().enumerate().fold(
            (BTreeSet::new(), unindexed),
            |(mut scanned, mut missing), (index, identity)| {
                match missing.remove(identity) {
                    true => scanned.insert(index),
                    false => false,
                };
                (scanned, missing)
            },
        ),
    };
    match missing.is_empty() {
        true => Ok(indexed.into_iter().chain(scanned).collect()),
        false => Err(anyhow!("settlement shareholder is missing")),
    }
}
