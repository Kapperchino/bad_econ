use super::growth::StateStride;
use super::request::{Request, RequestWord};
use super::staging::{StagedRows, Transfer, transfer};
use super::*;
use bad_econ_compute::storage::layout::{TICK_WORDS, encode};
use bad_econ_compute::system::{Partitioning, Tiling};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use bad_econ_domain::{
    BASE_FIELDS, NextIdentity, Row,
    enterprise::{CommercialNetworks, EnterpriseModel},
};
use bad_econ_economy::{buffers::state_capacity, registry::HouseholdFormation};
use bad_econ_enterprise::{MarketQuery, MerchantMarkets};
use bad_econ_world::world::LedgerColumns;
use cubecl::tile::TileTensor;
use std::collections::BTreeSet;

pub(crate) fn registry_stride(scenario: &Scenario, actors: &ActorRows, spare_bytes: u64) -> usize {
    let count = actors.len();
    let row_words = scenario.fields() * TICK_WORDS;
    let spare_rows = spare_bytes / (row_words * size_of::<u32>() * 2) as u64;
    let households = count - actors.firms();
    let expected_entries = households
        * scenario
            .config()
            .entrepreneurship
            .interested_per_mille
            .get() as usize
        / 1000;
    let preferred =
        state_capacity(count).max((count + expected_entries.min(count / 8)).next_multiple_of(256));
    preferred
        .min(count.saturating_add(spare_rows as usize))
        .min(u32::MAX as usize / row_words)
        .max(count)
}

pub(crate) struct EntryRequests {
    pub transitions: Vec<PendingRecord>,
    entries: Vec<PendingRecord>,
}

impl EntryRequests {
    pub fn new(scenario: &Scenario, actors: usize, requests: &[PendingRecord]) -> Option<Self> {
        let (entries, transitions) = requests
            .iter()
            .copied()
            .partition::<Vec<_>, _>(|record| Self::is_entry(record.request));
        let sourced = entries.iter().all(|record| match record.request.decode() {
            Request::SourcedEntry(source) => source < actors,
            _ => true,
        });
        (scenario.config().finance.is_none() && !entries.is_empty() && sourced).then_some(Self {
            transitions,
            entries,
        })
    }

    fn is_entry(request: RequestWord) -> bool {
        matches!(
            request.decode(),
            Request::Produce(_) | Request::SourcedEntry(_) | Request::Household
        )
    }
}

pub(crate) struct EntryGrowth {
    pub requests: EntryRequests,
    pub plan: RegistryPlan,
}

impl EntryGrowth {
    pub fn new(
        scenario: &Scenario,
        metadata: &State,
        migrations: &MigrationRegistry,
        requests: &[PendingRecord],
    ) -> Result<Option<Self>> {
        match EntryRequests::new(scenario, metadata.actors.len(), requests) {
            Some(requests) => Ok(RegistryPlan::new(
                scenario,
                metadata,
                migrations,
                &requests.transitions,
                requests.entries.len(),
            )?
            .map(|plan| Self { requests, plan })),
            None => Ok(None),
        }
    }
}

pub(crate) struct EntryBatch {
    pub metadata: State,
    pub formations: Vec<HouseholdFormation>,
    pub brokers: Vec<u32>,
    pub indices: CubeTensor,
    values: CubeTensor,
}

impl EntryBatch {
    pub fn new(
        source: RegistrySource<'_>,
        entries: &EntryRequests,
        plan: &mut RegistryPlan,
        next_identity: NextIdentity,
    ) -> Result<Self> {
        let RegistrySource {
            device,
            scenario,
            metadata,
            state,
            shape,
        } = source;
        let selected = entries
            .entries
            .iter()
            .flat_map(|record| {
                let source = match record.request.decode() {
                    Request::SourcedEntry(source) => Some(source),
                    _ => None,
                };
                std::iter::once(record.actor as usize).chain(source)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let staged = StagedRows::new(device, shape, &selected, "entry staging", BASE_FIELDS)?;
        let gathered = staged.read_entry(device, state)?;
        let owner_row = |record: &PendingRecord| {
            selected
                .binary_search(&(record.actor as usize))
                .expect("selected owner")
        };
        let mut compact = State {
            next_identity,
            ..staged_state(
                metadata,
                selected
                    .iter()
                    .map(|&index| metadata.actors.at(index))
                    .collect(),
                gathered,
            )
        };
        let compact_requests = entries.entries.iter().fold(
            vec![RequestWord::NONE; selected.len()],
            |mut requests, record| {
                requests[owner_row(record)] = match record.request.decode() {
                    Request::SourcedEntry(source) => record
                        .request
                        .retarget(selected.binary_search(&source).expect("selected source")),
                    _ => record.request,
                };
                requests
            },
        );
        let markets = MerchantMarkets::read(
            &mut LedgerColumns {
                device,
                state,
                shape,
            },
            &metadata.actors,
            scenario,
            &MarketQuery::of(&compact, &compact_requests),
        )?;
        bad_econ_enterprise::enter_markets(&mut compact, scenario, &compact_requests, &markets)?;
        let before = metadata.actors.len();
        let global_actor = |index: usize| {
            selected
                .get(index)
                .copied()
                .unwrap_or_else(|| before + index - selected.len())
        };
        let formations =
            bad_econ_enterprise::form_households(&mut compact, scenario, &compact_requests)?
                .into_iter()
                .map(|formation| HouseholdFormation {
                    parent: selected[formation.parent],
                    household: before + formation.household - selected.len(),
                    person: formation.person,
                })
                .collect::<Vec<_>>();
        plan.migrations
            .extend_households(&metadata.actors, &formations);
        let prepared_actors = match SettlementBatch::required(&entries.transitions) {
            true => None,
            false => plan.actors.take(),
        };
        let mut actors = prepared_actors.unwrap_or_else(|| {
            metadata
                .actors
                .clone_for_growth(compact.actors.len() - selected.len())
        });
        actors.extend(compact.actors.iter_from(selected.len()).map(|mut actor| {
            actor.owner = Row(global_actor(actor.owner.0));
            actor
        }));
        let grown = State {
            next_identity: compact.next_identity,
            ownership: metadata
                .ownership
                .iter()
                .chain(&compact.ownership)
                .cloned()
                .collect(),
            companies: metadata.companies.clone(),
            ..staged_state(metadata, actors, Vec::new())
        };
        let owners = entries.entries.iter().map(owner_row);
        let patches = owners
            .chain(selected.len()..compact.actors.len())
            .collect::<Vec<_>>();
        for (offset, record) in entries
            .entries
            .iter()
            .filter(|record| !matches!(record.request.decode(), Request::Household))
            .enumerate()
        {
            compact.set(
                Field::InvestmentFirm,
                owner_row(record),
                (before + offset + 1) as u64,
            );
        }
        let indices = patches
            .iter()
            .map(|&index| global_actor(index) as u32)
            .collect::<Vec<_>>();
        let compact_values = &compact.values;
        let compact_count = compact.actors.len();
        let values = (0..BASE_FIELDS)
            .flat_map(|field| {
                patches
                    .iter()
                    .map(move |&actor| compact_values[field * compact_count + actor])
            })
            .collect::<Vec<_>>();
        Ok(Self {
            brokers: (selected.len()..compact_count)
                .filter(|&i| {
                    matches!(
                        scenario.config().commercial_networks,
                        CommercialNetworks::Information | CommercialNetworks::Enabled
                    ) && compact.get(Field::EnterpriseModel, i)
                        == EnterpriseModel::Distributor as u64
                })
                .map(|i| global_actor(i) as u32)
                .collect(),
            metadata: grown,
            formations,
            indices: device.tensor(&indices),
            values: device.tensor(bytemuck::cast_slice(&encode(&values))),
        })
    }

    pub(super) fn grow(
        &self,
        device: &Device,
        previous: &CubeTensor,
        shape: LedgerShape,
        stride: StateStride,
    ) -> CubeTensor {
        let target = shape.with_stride(stride.rows());
        let grown = match stride {
            StateStride::Retained(_) => previous.clone(),
            StateStride::Grown(_) => StateGrowth {
                previous,
                source: shape,
                target,
            }
            .launch(device),
        };
        transfer(
            device,
            &self.values,
            &grown,
            &self.indices,
            target,
            Transfer::Scatter,
        );
        grown
    }
}

struct StateGrowth<'a> {
    previous: &'a CubeTensor,
    source: LedgerShape,
    target: LedgerShape,
}

impl StateGrowth<'_> {
    fn launch(&self, device: &Device) -> CubeTensor {
        let grown = device.state_buffer(self.target.words());
        dispatch::<_, GrowFieldsInput>(
            device,
            grow_fields,
            over_words(
                Tiling::over(ITEM, self.target.stride, device.workgroup()),
                [self.previous, &grown],
            ),
            |binder| GrowFieldsInputLaunch {
                source: bind_words(binder, self.previous),
                target: bind_words(binder, &grown),
                before: self.source.launch(),
                after: self.target.launch(),
                fields: self.target.fields as u32,
            },
        );
        grown
    }
}

#[derive(CubeType, CubeLaunch)]
struct GrowFieldsInput {
    source: TileTensor<'static>,
    target: TileTensor<'static>,
    before: StoredShape,
    after: StoredShape,
    fields: u32,
}

#[system(raw)]
fn grow_fields(input: Config<GrowFieldsInput>, space: &Partitioning) {
    let mut input = input.value;
    let source = Words::of(&input.source.tile(space), WORD);
    let mut target = Words::of(&input.target.tile_mut(space), WORD);
    for group in space {
        for unit in &group {
            let row = unit.origin(ITEM) as u32;
            if row < input.after.stride {
                let retained = row < input.before.stride;
                for field in 0..input.fields {
                    let held = input
                        .before
                        .logical(field)
                        .load(&source, select(retained, row, 0u32));
                    input.after.logical(field).store(
                        &mut target,
                        row,
                        select(retained, held, zero()),
                    );
                }
            }
        }
    }
}
