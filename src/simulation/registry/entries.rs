use super::request::{RequestKind, RequestWord};
use super::staging::{StagedRows, Staging, Transfer, transfer};
use super::*;
use crate::simulation::system::{GroupSpan, Kernel, MAX_GRID_GROUPS};
use crate::simulation::{encode, enterprise, storage::layout::TICK_WORDS};
use std::collections::BTreeSet;
use std::marker::PhantomData;

pub(in crate::simulation) fn state_capacity(count: usize) -> usize {
    let growth = (count / 64).next_power_of_two().clamp(64, 16_384);
    (count + growth).next_multiple_of(growth)
}

pub(in crate::simulation) fn registry_stride(
    scenario: &Scenario,
    actors: &crate::domain::ActorRows,
    spare_bytes: u64,
) -> usize {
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

pub(in crate::simulation) struct EntryRequests {
    pub transitions: Vec<PendingRecord>,
    entries: Vec<PendingRecord>,
}

impl EntryRequests {
    pub fn new(scenario: &Scenario, actors: usize, requests: &[PendingRecord]) -> Option<Self> {
        let entries = requests
            .iter()
            .copied()
            .filter(|record| Self::is_entry(record.request))
            .collect::<Vec<_>>();
        let sources = entries.iter().all(|record| {
            !record.request.is_sourced_entry()
                || (1..=actors as u32).contains(&record.request.payload())
        });
        match (
            scenario.config().finance.as_ref(),
            entries.is_empty(),
            sources,
        ) {
            (None, false, true) => Some(Self {
                transitions: requests
                    .iter()
                    .copied()
                    .filter(|record| !Self::is_entry(record.request))
                    .collect(),
                entries,
            }),
            _ => None,
        }
    }

    fn is_entry(request: RequestWord) -> bool {
        request.enters_enterprise() || request.is(RequestKind::Household)
    }
}

pub(in crate::simulation) struct EntryGrowth {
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
        EntryRequests::new(scenario, metadata.actors.len(), requests)
            .map(|requests| {
                RegistryPlan::with_growth(
                    scenario,
                    metadata,
                    migrations,
                    &requests.transitions,
                    requests.entries.len(),
                )
                .map(|plan| plan.map(|plan| Self { requests, plan }))
            })
            .transpose()
            .map(Option::flatten)
    }
}

pub(in crate::simulation) struct EntryBatch {
    pub metadata: State,
    pub formations: Vec<enterprise::HouseholdFormation>,
    pub brokers: Vec<u32>,
    indices: CubeTensor,
    values: CubeTensor,
}

impl EntryBatch {
    pub fn new(
        device: &Device,
        scenario: &Scenario,
        metadata: &State,
        state: &CubeTensor,
        entries: &EntryRequests,
        plan: &mut RegistryPlan,
        next_identity: u64,
    ) -> Result<Self> {
        let selected = entries
            .entries
            .iter()
            .flat_map(|record| {
                let source = record
                    .request
                    .is_sourced_entry()
                    .then(|| record.request.target());
                std::iter::once(record.actor as usize).chain(source)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let fields = crate::domain::BASE_FIELDS;
        let staged = StagedRows::new(device, state, scenario.fields(), &selected, Staging::Entry)?;
        let gathered = staged.read_entry(device, state)?;
        let owner_row = |record: &PendingRecord| {
            selected
                .binary_search(&(record.actor as usize))
                .expect("selected owner")
        };
        let mut compact = State {
            next_identity,
            research: metadata.research.clone(),
            people: metadata.people.clone(),
            ..super::staged_state(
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
                requests[owner_row(record)] = match record.request.is_sourced_entry() {
                    true => record.request.retarget(
                        selected
                            .binary_search(&record.request.target())
                            .expect("selected source"),
                    ),
                    false => record.request,
                };
                requests
            },
        );
        enterprise::enter(&mut compact, scenario, &compact_requests)?;
        let before = metadata.actors.len();
        let global_actor = |index: usize| {
            selected
                .get(index)
                .copied()
                .unwrap_or_else(|| before + index - selected.len())
        };
        let formations = enterprise::form_households(&mut compact, scenario, &compact_requests)?
            .into_iter()
            .map(|formation| enterprise::HouseholdFormation {
                parent: selected[formation.parent],
                household: before + formation.household - selected.len(),
                person: formation.person,
            })
            .collect::<Vec<_>>();
        plan.migrations
            .extend_households(&metadata.actors, &formations);
        let prepared_actors =
            match super::settlement::SettlementBatch::required(&entries.transitions) {
                true => None,
                false => plan.actors.take(),
            };
        let mut actors = prepared_actors.unwrap_or_else(|| {
            metadata
                .actors
                .clone_for_growth(compact.actors.len() - selected.len())
        });
        actors.extend(compact.actors.iter_from(selected.len()).map(|mut actor| {
            actor.owner = global_actor(actor.owner as usize) as u32;
            actor
        }));
        let grown = State {
            next_identity: compact.next_identity,
            research: metadata.research.clone(),
            people: metadata.people.clone(),
            ownership: metadata
                .ownership
                .iter()
                .chain(&compact.ownership)
                .cloned()
                .collect(),
            companies: metadata.companies.clone(),
            ..super::staged_state(metadata, actors, metadata.values.clone())
        };
        let owners = entries.entries.iter().map(owner_row);
        let patches = owners
            .chain(selected.len()..compact.actors.len())
            .collect::<Vec<_>>();
        for (offset, record) in entries
            .entries
            .iter()
            .filter(|record| !record.request.is(RequestKind::Household))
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
        let values = (0..fields)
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
                        crate::domain::enterprise::CommercialNetworks::Information
                            | crate::domain::enterprise::CommercialNetworks::Enabled
                    ) && compact.get(Field::EnterpriseModel, i)
                        == crate::domain::enterprise::EnterpriseModel::Distributor as u64
                })
                .map(|i| global_actor(i) as u32)
                .collect(),
            metadata: grown,
            formations,
            indices: device.tensor(&indices),
            values: device.tensor(bytemuck::cast_slice(&encode(&values))),
        })
    }

    pub fn indices(&self) -> &CubeTensor {
        &self.indices
    }

    pub fn grow(
        &self,
        device: &Device,
        previous: &CubeTensor,
        fields: usize,
        stride: usize,
    ) -> CubeTensor {
        let before = previous.meta.num_elements() / (fields * TICK_WORDS);
        let grown = match stride == before {
            true => previous.clone(),
            false => StateGrowth {
                previous,
                fields,
                before,
                stride,
            }
            .launch(device),
        };
        transfer(
            device,
            &self.values,
            &grown,
            &self.indices,
            stride,
            Transfer::Scatter,
        );
        grown
    }
}

struct StateGrowth<'a> {
    previous: &'a CubeTensor,
    fields: usize,
    before: usize,
    stride: usize,
}

impl StateGrowth<'_> {
    fn launch(&self, device: &Device) -> CubeTensor {
        let grown = device.state_buffer(self.stride * self.fields * TICK_WORDS);
        match (self.before | self.stride) % 2 {
            0 => self.copy::<Const<4>>(device, &grown),
            _ => self.copy::<Const<2>>(device, &grown),
        }
        grown
    }

    fn copy<N: Size>(&self, device: &Device, grown: &CubeTensor) {
        let old_width = self.before * TICK_WORDS / N::value();
        let new_width = self.stride * TICK_WORDS / N::value();
        let span = GroupSpan::new(new_width.div_ceil(device.workgroup as usize * 4));
        GrowFields::<N>::launch(
            device,
            LaunchShape::new(
                CubeCount::Static(
                    span.columns as u32,
                    self.fields.min(MAX_GRID_GROUPS) as u32,
                    span.layers as u32,
                ),
                CubeDim::new_1d(device.workgroup),
            ),
            GrowFieldsInputLaunch {
                source: self.previous.buffer_arg(),
                target: grown.buffer_arg(),
                old_width: old_width as u32,
                new_width: new_width as u32,
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct GrowFieldsInput<N: Size> {
    source: Box<[Vector<u32, N>]>,
    target: Box<[Vector<u32, N>]>,
    old_width: u32,
    new_width: u32,
}

struct GrowFields<N: Size>(PhantomData<N>);

#[cube]
impl<N: Size> Kernel for GrowFields<N> {
    type Input = GrowFieldsInput<N>;

    fn execute(mut input: GrowFieldsInput<N>) {
        let mut field = CUBE_POS_Y;
        let fields = input.target.len() / input.new_width as usize;
        let block = CUBE_POS_X + CUBE_POS_Z * CUBE_COUNT_X;
        while (field as usize) < fields {
            #[unroll]
            for part in 0..4u32 {
                let column = (block * 4 + part) * CUBE_DIM + UNIT_POS;
                if column < input.new_width {
                    let mut value = Vector::<u32, N>::new(0);
                    if column < input.old_width {
                        value = input.source[(field * input.old_width + column) as usize];
                    }
                    input.target[(field * input.new_width + column) as usize] = value;
                }
            }
            field += CUBE_COUNT_Y;
        }
    }
}
