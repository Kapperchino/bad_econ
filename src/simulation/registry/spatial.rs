use super::request::RequestKind;
use super::*;
use crate::simulation::parallel::search::{
    Midpoint, SortedProbe, SortedProbeExpand, partition_point,
};
use crate::simulation::storage::{
    layout::{SpatialGrid, SpatialIndex, SpatialIndexLayout, SpatialSegment, SpatialSegments},
    rows::{RecordView, word_layout},
    state::ActorTable,
};

#[derive(CubeType, CubeLaunch)]
struct SpatialGrowth {
    before: u32,
    added: u32,
    market: SpatialGrid,
    query: SpatialGrid,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum CellKind {
    Market,
    Query,
}

pub(in crate::simulation) fn extend(
    device: &Device,
    scenario: &Scenario,
    prior: &CubeTensor,
    actors: &CubeTensor,
    additions: &ActorRows,
) -> CubeTensor {
    let count = actors.meta.num_elements() / A::WORDS;
    let layout = SpatialIndexLayout::new(scenario.config(), count);
    let added = device.tensor(&SpatialIndex::from_actors(scenario, additions).words);
    let output = device.empty(layout.words());
    device.clear(&output);
    SpatialGrowthSystem::launch_elements(
        device,
        count.max(layout.cells().max(layout.query.cells() as usize) + 1),
        SpatialGrowthInputLaunch {
            prior: prior.buffer_arg(),
            additions: added.into_buffer_arg(),
            actors: actors.buffer_arg(),
            output: output.buffer_arg(),
            growth: SpatialGrowthLaunch {
                before: (count - additions.len()) as u32,
                added: additions.len() as u32,
                market: layout.market.launch(),
                query: layout.query.launch(),
            },
        },
    );
    output
}

#[cube]
fn cell(
    actors: &ActorTable<'_>,
    growth: &SpatialGrowth,
    actor: u32,
    #[comptime] kind: CellKind,
) -> u32 {
    let x = actors.x(actor);
    let y = actors.y(actor);
    match kind {
        CellKind::Market => growth.market.cell_at(x, y),
        CellKind::Query => growth.query.cell_at(x, y),
    }
}

#[derive(CubeType, CubeLaunch)]
struct SpatialGrowthInput {
    prior: Box<[u32]>,
    additions: Box<[u32]>,
    actors: Box<[u32]>,
    output: Box<[u32]>,
    growth: SpatialGrowth,
}

struct SpatialGrowthSystem;
struct MergeSpatialRows;

impl System for SpatialGrowthSystem {
    type Input = SpatialGrowthInput;
    type Passes = gpu_passes![MergeSpatialRows];
}

#[cube]
impl GpuPass<SpatialGrowthInput> for MergeSpatialRows {
    type Output = ();

    fn execute(mut input: SpatialGrowthInput) {
        merge(
            &input.prior,
            &input.additions,
            &ActorTable::with_stride(
                &input.actors,
                (input.growth.before + input.growth.added) as usize,
            ),
            &mut input.output,
            &input.growth,
        );
    }
}

#[cube]
fn merge(
    prior: &[u32],
    additions: &[u32],
    actors: &ActorTable<'_>,
    output: &mut [u32],
    growth: &SpatialGrowth,
) {
    let id = ABSOLUTE_POS as u32;
    let cells = growth.market.cell_count();
    let before = growth.before;
    let added = growth.added;
    let count = before + added;
    let previous = SpatialSegments::new(cells, before);
    let extension = SpatialSegments::new(cells, added);
    let merged = SpatialSegments::new(cells, count);
    #[unroll]
    for part in 1..3u32 {
        let old = previous.part(part);
        let extra = extension.part(part);
        let destination = merged.part(part);
        if id <= cells {
            output[(destination + id) as usize] =
                prior[(old + id) as usize] + additions[(extra + id) as usize];
        }
        if id < prior[(old + cells) as usize] {
            let actor = prior[(old + cells + 1 + id) as usize];
            let cell = cell(actors, growth, actor, comptime!(CellKind::Market));
            let slot = id + additions[(extra + cell) as usize];
            output[(destination + cells + 1 + slot) as usize] = actor;
        }
        if id < additions[(extra + cells) as usize] {
            let actor = additions[(extra + cells + 1 + id) as usize] + before;
            let cell = cell(actors, growth, actor, comptime!(CellKind::Market));
            let slot = prior[(old + cell + 1) as usize] + id;
            output[(destination + cells + 1 + slot) as usize] = actor;
        }
    }
    let prior_query = previous.query_members();
    let added_query = extension.query_members();
    let query = merged.query_members();
    if id <= growth.query.cell_count() {
        output[(merged.query_offsets() + id) as usize] = prior
            [(previous.query_offsets() + id) as usize]
            + additions[(extension.query_offsets() + id) as usize];
    }
    if id < before {
        let actor = prior[(prior_query + id) as usize];
        let cell = cell(actors, growth, actor, comptime!(CellKind::Query));
        let slot = id + additions[(extension.query_offsets() + cell) as usize];
        output[(query + slot) as usize] = actor;
    }
    if id < added {
        let actor = additions[(added_query + id) as usize] + before;
        let cell = cell(actors, growth, actor, comptime!(CellKind::Query));
        let slot = id + prior[(previous.query_offsets() + cell + 1) as usize];
        output[(query + slot) as usize] = actor;
    }
}

pub(in crate::simulation) struct SpatialMigration<'a> {
    pub spatial: &'a CubeTensor,
    pub actors: &'a CubeTensor,
    pub previous: &'a ActorRows,
    pub current: &'a ActorRows,
    pub requests: &'a [PendingRecord],
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum SpatialPopulation {
    MarketActors,
    MarketFirms,
    QueryActors,
}

impl SpatialPopulation {
    fn grid(self, layout: SpatialIndexLayout) -> SpatialGrid {
        match self {
            Self::MarketActors | Self::MarketFirms => layout.market,
            Self::QueryActors => layout.query,
        }
    }

    fn includes(self, actor: &crate::domain::Actor) -> bool {
        match self {
            Self::MarketFirms => actor.kind.is_firm(),
            Self::MarketActors | Self::QueryActors => true,
        }
    }

    fn segment(self, layout: SpatialIndexLayout) -> usize {
        match self {
            Self::MarketActors => layout.segment(SpatialSegment::Actors),
            Self::MarketFirms => layout.segment(SpatialSegment::Firms),
            Self::QueryActors => layout.query_members(),
        }
    }

    fn border(self, layout: SpatialIndexLayout) -> u32 {
        match self {
            Self::MarketActors | Self::MarketFirms => layout.cells() as u32 + 1,
            Self::QueryActors => 0,
        }
    }
}

word_layout!(
    struct SpatialRecord {
        cell: u32 => CELL,
        actor: u32 => ACTOR,
    }
);

#[derive(CubeType, CubeLaunch)]
struct SpatialMigrationParameters {
    source: u32,
    target: u32,
    members: u32,
    border: u32,
    before: u32,
    cells: u32,
    grid: SpatialGrid,
    removed_start: u32,
    removed_count: u32,
    inserted_start: u32,
    inserted_count: u32,
}

pub(in crate::simulation) fn migrate(
    device: &Device,
    scenario: &Scenario,
    migration: SpatialMigration<'_>,
) -> CubeTensor {
    let count = migration.current.len();
    let before = migration.previous.len();
    let previous = SpatialIndexLayout::new(scenario.config(), before);
    let current = SpatialIndexLayout::new(scenario.config(), count);
    let output = device.empty(current.words());
    device.clear(&output);
    let arrivals = migration
        .requests
        .iter()
        .filter(|record| record.request.is(RequestKind::Arrive))
        .map(|record| record.actor as usize)
        .collect::<Vec<_>>();
    let records = |actors: &ActorRows, indices: &[usize], population: SpatialPopulation| {
        let grid = population.grid(current);
        let mut records = indices
            .iter()
            .filter_map(|&index| {
                let actor = actors.at(index);
                population.includes(&actor).then_some(SpatialRecord {
                    cell: grid.cell(actor.position),
                    actor: index as u32,
                })
            })
            .collect::<Vec<_>>();
        records.sort_unstable_by_key(|record| (record.cell, record.actor));
        records
    };
    let inserted = arrivals
        .iter()
        .copied()
        .chain(before..count)
        .collect::<Vec<_>>();
    for population in [
        SpatialPopulation::MarketActors,
        SpatialPopulation::MarketFirms,
        SpatialPopulation::QueryActors,
    ] {
        let mut removed = records(migration.previous, &arrivals, population);
        let inserted = records(migration.current, &inserted, population);
        let removed_count = removed.len();
        let inserted_count = inserted.len();
        removed.extend(inserted);
        let changes = device.tensor(bytemuck::cast_slice(&removed));
        let grid = population.grid(current);
        let members = match population {
            SpatialPopulation::MarketFirms => migration.previous.firms(),
            SpatialPopulation::MarketActors | SpatialPopulation::QueryActors => before,
        };
        let parameters = SpatialMigrationParametersLaunch {
            source: population.segment(previous) as u32,
            target: population.segment(current) as u32,
            members: members as u32,
            border: population.border(current),
            before: before as u32,
            cells: grid.cells(),
            grid: grid.launch(),
            removed_start: 0,
            removed_count: removed_count as u32,
            inserted_start: removed_count as u32,
            inserted_count: inserted_count as u32,
        };
        SpatialMigrationSystem::launch_elements(
            device,
            members.max(inserted_count).max(grid.cells() as usize + 1),
            SpatialMigrationInputLaunch {
                prior: migration.spatial.buffer_arg(),
                actors: migration.actors.buffer_arg(),
                changes: changes.into_buffer_arg(),
                output: output.buffer_arg(),
                parameters,
                population,
            },
        );
    }
    output
}

#[derive(CubeType, CubeLaunch)]
struct SpatialMigrationInput {
    prior: Box<[u32]>,
    actors: Box<[u32]>,
    changes: Box<[u32]>,
    output: Box<[u32]>,
    parameters: SpatialMigrationParameters,
    #[cube(comptime)]
    population: SpatialPopulation,
}

struct SpatialMigrationSystem;
struct MigrateSpatialRows;

impl System for SpatialMigrationSystem {
    type Input = SpatialMigrationInput;
    type Passes = gpu_passes![MigrateSpatialRows];
}

#[cube]
impl GpuPass<SpatialMigrationInput> for MigrateSpatialRows {
    type Output = ();

    fn execute(mut input: SpatialMigrationInput) {
        migrate_rows(
            &input.prior,
            &ActorTable::with_stride(&input.actors, input.parameters.before as usize),
            &input.changes,
            &mut input.output,
            &input.parameters,
            comptime!(input.population),
        );
    }
}

#[cube]
fn change(changes: &[u32], index: u32) -> RecordView<'_> {
    RecordView::at(changes, (index * SpatialRecord::WORDS as u32) as usize)
}

#[derive(CubeType)]
struct ChangeOrder<'a> {
    changes: &'a [u32],
    start: u32,
    cell: u32,
    actor: u32,
}

#[cube]
impl<'a> SortedProbe for ChangeOrder<'a> {
    fn precedes(&self, index: u32) -> bool {
        let record = change(self.changes, self.start + index);
        let other_cell = record.number(SpatialRecord::CELL);
        let other_actor = record.number(SpatialRecord::ACTOR);
        other_cell < self.cell || (other_cell == self.cell && other_actor < self.actor)
    }
}

#[cube]
fn changed_offset<'a>(changes: &'a [u32], start: u32, count: u32, cell: u32, actor: u32) -> u32 {
    let order = ChangeOrder::<'a> {
        changes,
        start,
        cell,
        actor,
    };
    partition_point::<ChangeOrder<'a>>(&order, 0u32, count, comptime!(Midpoint::Sum))
}

#[derive(CubeType)]
struct PriorOrder<'a, 'b> {
    prior: &'a [u32],
    actors: &'a ActorTable<'b>,
    parameters: &'a SpatialMigrationParameters,
    cell: u32,
    actor: u32,
}

#[cube]
impl<'a, 'b> SortedProbe for PriorOrder<'a, 'b> {
    fn precedes(&self, index: u32) -> bool {
        let other = self.prior[(self.parameters.source + self.parameters.border + index) as usize];
        let other_cell = previous_cell(self.actors, self.parameters, other);
        other_cell < self.cell || (other_cell == self.cell && other < self.actor)
    }
}

#[cube]
fn prior_offset<'a, 'b>(
    prior: &'a [u32],
    actors: &'a ActorTable<'b>,
    parameters: &'a SpatialMigrationParameters,
    cell: u32,
    actor: u32,
) -> u32 {
    let order = PriorOrder::<'a, 'b> {
        prior,
        actors,
        parameters,
        cell,
        actor,
    };
    partition_point::<PriorOrder<'a, 'b>>(
        &order,
        0u32,
        parameters.members,
        comptime!(Midpoint::Sum),
    )
}

#[cube]
fn previous_cell(
    actors: &ActorTable<'_>,
    parameters: &SpatialMigrationParameters,
    actor: u32,
) -> u32 {
    let x = actors.x(actor);
    let y = actors.y(actor);
    parameters.grid.cell_at(x, y)
}

#[cube]
fn migrate_rows(
    prior: &[u32],
    actors: &ActorTable<'_>,
    changes: &[u32],
    output: &mut [u32],
    parameters: &SpatialMigrationParameters,
    #[comptime] population: SpatialPopulation,
) {
    let id = ABSOLUTE_POS as u32;
    if id <= parameters.cells {
        let removed = changed_offset(
            changes,
            parameters.removed_start,
            parameters.removed_count,
            id,
            0,
        );
        let inserted = changed_offset(
            changes,
            parameters.inserted_start,
            parameters.inserted_count,
            id,
            0,
        );
        let mut source = parameters.source;
        let mut target = parameters.target;
        if comptime!(population == SpatialPopulation::QueryActors) {
            source += parameters.members;
            target += parameters.members - parameters.removed_count + parameters.inserted_count;
        }
        output[(target + id) as usize] = prior[(source + id) as usize] - removed + inserted;
    }
    if id < parameters.members {
        let actor = prior[(parameters.source + parameters.border + id) as usize];
        let cell = previous_cell(actors, parameters, actor);
        let removed = changed_offset(
            changes,
            parameters.removed_start,
            parameters.removed_count,
            cell,
            actor,
        );
        let mut retained = true;
        if removed < parameters.removed_count {
            retained = change(changes, parameters.removed_start + removed)
                .number(SpatialRecord::ACTOR)
                != actor;
        }
        if retained {
            let inserted = changed_offset(
                changes,
                parameters.inserted_start,
                parameters.inserted_count,
                cell,
                actor,
            );
            output[(parameters.target + parameters.border + id - removed + inserted) as usize] =
                actor;
        }
    }
    if id < parameters.inserted_count {
        let record = change(changes, parameters.inserted_start + id);
        let cell = record.number(SpatialRecord::CELL);
        let actor = record.number(SpatialRecord::ACTOR);
        let previous = prior_offset(prior, actors, parameters, cell, actor);
        let removed = changed_offset(
            changes,
            parameters.removed_start,
            parameters.removed_count,
            cell,
            actor,
        );
        output[(parameters.target + parameters.border + previous - removed + id) as usize] = actor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::Experiment;
    use crate::simulation::storage::layout::{ActorLayout, ActorMetadataRows};

    #[test]
    fn migrating_spatial_growth_matches_complete_indexes_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(257, 42, Experiment::Transport)?;
        let initial = scenario.initial()?;
        let workgroup = 64;
        let device = crate::simulation::tests::device(workgroup)?;
        let mut previous = initial.actors.clone();
        for generation in 0..4 {
            let mut current = previous.clone();
            let indices = match generation {
                0 | 1 => vec![0, 31, 128, 256, previous.len() - 1],
                2 => (0..previous.len()).collect(),
                _ => Vec::new(),
            };
            for &index in &indices {
                let mut actor = current.at(index);
                actor.position = match index % 3 {
                    0 => Position { x: 0, y: 0 },
                    1 => Position { x: 999, y: 999 },
                    _ => Position { x: 500, y: 500 },
                };
                current.set(index, actor);
            }
            let additions = match generation {
                0 | 2 => 0,
                _ => 3,
            };
            current.extend((0..additions).map(|offset| {
                let mut actor = previous.at(previous.len() - 1);
                actor.identity += 10_000 + generation * 10 + offset;
                actor.position = Position {
                    x: offset as u32 * 300,
                    y: generation as u32 * 200,
                };
                actor
            }));
            let requests = indices
                .iter()
                .map(|&actor| PendingRecord {
                    actor: actor as u32,
                    request: super::super::request::RequestWord::bare(
                        super::super::request::RequestKind::Arrive,
                    ),
                    birth: 0,
                })
                .collect::<Vec<_>>();
            let rows = previous
                .iter()
                .map(|actor| ActorLayout::new(&actor, &scenario))
                .collect::<ActorMetadataRows>();
            let actors = device.tensor(&rows.words());
            let spatial = device.tensor(&SpatialIndex::from_actors(&scenario, &previous).words);
            let actual = migrate(
                &device,
                &scenario,
                SpatialMigration {
                    spatial: &spatial,
                    actors: &actors,
                    previous: &previous,
                    current: &current,
                    requests: &requests,
                },
            );
            let expected = SpatialIndex::from_actors(&scenario, &current);
            let actual = device.read(&actual)?;
            for (word, (actual, expected)) in actual.iter().zip(&expected.words).enumerate() {
                assert_eq!(
                    actual, expected,
                    "workgroup {workgroup}, generation {generation}, word {word}"
                );
            }
            assert_eq!(actual.len(), expected.words.len());
            previous = current;
        }
        Ok(())
    }

    #[test]
    fn incremental_spatial_growth_matches_complete_indexes_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(257, 42, Experiment::Transport)?;
        let initial = scenario.initial()?;
        let expected = SpatialIndex::new(&scenario, &initial);
        let workgroup = 64;
        let device = crate::simulation::tests::device(workgroup)?;
        for before in [1, 31, 128, initial.actors.len() - 1] {
            let prior = initial.actors.iter().take(before).collect::<ActorRows>();
            let additions = initial.actors.iter().skip(before).collect::<ActorRows>();
            let prior_rows = prior
                .iter()
                .map(|actor| ActorLayout::new(&actor, &scenario))
                .collect::<ActorMetadataRows>();
            let added_rows = additions
                .iter()
                .map(|actor| ActorLayout::new(&actor, &scenario))
                .collect::<ActorMetadataRows>();
            let prior_actors = device.tensor(&prior_rows.words());
            let actors = super::super::extend_actors(&device, &prior_actors, &added_rows);
            let complete_rows = initial
                .actors
                .iter()
                .map(|actor| ActorLayout::new(&actor, &scenario))
                .collect::<ActorMetadataRows>();
            assert_eq!(device.read(&actors)?, complete_rows.words());
            let prior_index = device.tensor(&SpatialIndex::from_actors(&scenario, &prior).words);
            let actual = extend(&device, &scenario, &prior_index, &actors, &additions);
            assert_eq!(
                device.read(&actual)?,
                expected.words,
                "workgroup {workgroup}, before {before}"
            );
        }
        Ok(())
    }
}
