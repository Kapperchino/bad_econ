use super::request::RequestKind;
use super::views::{ActorColumns, WordSpan};
use super::*;
use crate::simulation::parallel::search::{
    Midpoint, SortedProbe, SortedProbeExpand, partition_point,
};
use crate::simulation::storage::{
    layout::{SpatialGrid, SpatialIndex, SpatialIndexLayout, SpatialSegment, SpatialSegments},
    rows::word_layout,
};
use crate::simulation::system::{Kernel, Partitioning};
use cubecl::tile::{Tile, TileTensor};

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
    let [prior_words, added_words, actor_words, output_words] =
        [prior, &added, actors, &output].map(|tensor| tensor.meta.num_elements());
    SpatialGrowthSystem::launch_tiled(
        device,
        Tiling::over(
            ITEM,
            count.max(layout.cells().max(layout.query.cells() as usize) + 1),
            device.workgroup,
        )
        .axis(
            WORD,
            prior_words
                .max(added_words)
                .max(actor_words)
                .max(output_words),
        ),
        |binder| SpatialGrowthInputLaunch {
            prior: binder.bind(prior, &[WORD], &[prior_words]),
            additions: binder.bind(&added, &[WORD], &[added_words]),
            actors: binder.bind(actors, &[WORD], &[actor_words]),
            output: binder.bind(&output, &[WORD], &[output_words]),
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
    actors: &ActorColumns,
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
    prior: TileTensor<'static>,
    additions: TileTensor<'static>,
    actors: TileTensor<'static>,
    output: TileTensor<'static>,
    growth: SpatialGrowth,
}

struct SpatialGrowthSystem;

#[cube]
impl Kernel for SpatialGrowthSystem {
    type Input = SpatialGrowthInput;

    fn execute(mut input: SpatialGrowthInput, space: &Partitioning) {
        let prior = input.prior.tile(space);
        let additions = input.additions.tile(space);
        let actors = ActorColumns::new(
            Words::of(&input.actors.tile(space), WORD),
            input.growth.before + input.growth.added,
        );
        let mut output = Words::of(&input.output.tile_mut(space), WORD);
        for group in space {
            for unit in &group {
                merge(
                    &prior,
                    &additions,
                    &actors,
                    &mut output,
                    &input.growth,
                    unit.origin(ITEM) as u32,
                );
            }
        }
    }
}

#[cube]
fn merge(
    prior: &Tile,
    additions: &Tile,
    actors: &ActorColumns,
    output: &mut Words,
    growth: &SpatialGrowth,
    id: u32,
) {
    let cells = growth.market.cell_count();
    let before = growth.before;
    let added = growth.added;
    let count = before + added;
    let previous = SpatialSegments::new(cells, before);
    let extension = SpatialSegments::new(cells, added);
    let merged = SpatialSegments::new(cells, count);
    #[unroll]
    for part in 1..3u32 {
        let old = WordSpan::at(prior, previous.part(part));
        let extra = WordSpan::at(additions, extension.part(part));
        let destination = merged.part(part);
        if id <= cells {
            output.set(destination + id, old.get(id) + extra.get(id));
        }
        if id < old.get(cells) {
            let actor = old.get(cells + 1 + id);
            let cell = cell(actors, growth, actor, comptime!(CellKind::Market));
            let slot = id + extra.get(cell);
            output.set(destination + cells + 1 + slot, actor);
        }
        if id < extra.get(cells) {
            let actor = extra.get(cells + 1 + id) + before;
            let cell = cell(actors, growth, actor, comptime!(CellKind::Market));
            let slot = old.get(cell + 1) + id;
            output.set(destination + cells + 1 + slot, actor);
        }
    }
    let prior_query = WordSpan::at(prior, previous.query_members());
    let added_query = WordSpan::at(additions, extension.query_members());
    let prior_offsets = WordSpan::at(prior, previous.query_offsets());
    let added_offsets = WordSpan::at(additions, extension.query_offsets());
    let query = merged.query_members();
    if id <= growth.query.cell_count() {
        output.set(
            merged.query_offsets() + id,
            prior_offsets.get(id) + added_offsets.get(id),
        );
    }
    if id < before {
        let actor = prior_query.get(id);
        let cell = cell(actors, growth, actor, comptime!(CellKind::Query));
        let slot = id + added_offsets.get(cell);
        output.set(query + slot, actor);
    }
    if id < added {
        let actor = added_query.get(id) + before;
        let cell = cell(actors, growth, actor, comptime!(CellKind::Query));
        let slot = id + prior_offsets.get(cell + 1);
        output.set(query + slot, actor);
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
        let [prior_words, actor_words, change_words, output_words] =
            [migration.spatial, migration.actors, &changes, &output]
                .map(|tensor| tensor.meta.num_elements());
        SpatialMigrationSystem::launch_tiled(
            device,
            Tiling::over(
                ITEM,
                members.max(inserted_count).max(grid.cells() as usize + 1),
                device.workgroup,
            )
            .axis(
                WORD,
                prior_words
                    .max(actor_words)
                    .max(change_words)
                    .max(output_words),
            ),
            |binder| SpatialMigrationInputLaunch {
                prior: binder.bind(migration.spatial, &[WORD], &[prior_words]),
                actors: binder.bind(migration.actors, &[WORD], &[actor_words]),
                changes: binder.bind(&changes, &[WORD], &[change_words]),
                output: binder.bind(&output, &[WORD], &[output_words]),
                parameters,
                population,
            },
        );
    }
    output
}

#[derive(CubeType, CubeLaunch)]
struct SpatialMigrationInput {
    prior: TileTensor<'static>,
    actors: TileTensor<'static>,
    changes: TileTensor<'static>,
    output: TileTensor<'static>,
    parameters: SpatialMigrationParameters,
    #[cube(comptime)]
    population: SpatialPopulation,
}

struct SpatialMigrationSystem;

#[cube]
impl Kernel for SpatialMigrationSystem {
    type Input = SpatialMigrationInput;

    fn execute(mut input: SpatialMigrationInput, space: &Partitioning) {
        let prior = input.prior.tile(space);
        let actors = input.actors.tile(space);
        let changes = input.changes.tile(space);
        let mut output = Words::of(&input.output.tile_mut(space), WORD);
        for group in space {
            for unit in &group {
                migrate_rows(
                    &prior,
                    &actors,
                    &changes,
                    &mut output,
                    &input.parameters,
                    comptime!(input.population),
                    unit.origin(ITEM) as u32,
                );
            }
        }
    }
}

#[cube]
fn change(changes: &Words, index: u32, #[comptime] field: usize) -> u32 {
    changes.get(index * comptime!(SpatialRecord::WORDS as u32) + comptime!(field as u32))
}

#[derive(CubeType)]
struct ChangeOrder {
    changes: Words,
    start: u32,
    cell: u32,
    actor: u32,
}

#[cube]
impl SortedProbe for ChangeOrder {
    fn precedes(&self, index: u32) -> bool {
        let at = self.start + index;
        let other_cell = change(&self.changes, at, SpatialRecord::CELL);
        let other_actor = change(&self.changes, at, SpatialRecord::ACTOR);
        other_cell < self.cell || (other_cell == self.cell && other_actor < self.actor)
    }
}

#[cube]
fn changed_offset(changes: &Tile, start: u32, count: u32, cell: u32, actor: u32) -> u32 {
    let order = ChangeOrder {
        changes: Words::of(changes, WORD),
        start,
        cell,
        actor,
    };
    partition_point::<ChangeOrder>(&order, 0u32, count, comptime!(Midpoint::Sum))
}

#[derive(CubeType)]
struct PriorOrder {
    members: WordSpan,
    actors: ActorColumns,
    grid: SpatialGrid,
    cell: u32,
    actor: u32,
}

#[cube]
impl SortedProbe for PriorOrder {
    fn precedes(&self, index: u32) -> bool {
        let other = self.members.get(index);
        let other_cell = previous_cell(&self.actors, &self.grid, other);
        other_cell < self.cell || (other_cell == self.cell && other < self.actor)
    }
}

#[cube]
fn prior_offset(
    prior: &Tile,
    actors: &Tile,
    parameters: &SpatialMigrationParameters,
    cell: u32,
    actor: u32,
) -> u32 {
    let order = PriorOrder {
        members: WordSpan::at(prior, parameters.source + parameters.border),
        actors: ActorColumns::new(Words::of(actors, WORD), parameters.before),
        grid: SpatialGrid {
            side: parameters.grid.side,
            tile: parameters.grid.tile,
        },
        cell,
        actor,
    };
    partition_point::<PriorOrder>(&order, 0u32, parameters.members, comptime!(Midpoint::Sum))
}

#[cube]
fn previous_cell(actors: &ActorColumns, grid: &SpatialGrid, actor: u32) -> u32 {
    grid.cell_at(actors.x(actor), actors.y(actor))
}

#[cube]
fn migrate_rows(
    prior: &Tile,
    actor_tile: &Tile,
    changes: &Tile,
    output: &mut Words,
    parameters: &SpatialMigrationParameters,
    #[comptime] population: SpatialPopulation,
    id: u32,
) {
    let actors = ActorColumns::new(Words::of(actor_tile, WORD), parameters.before);
    let records = Words::of(changes, WORD);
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
        output.set(
            target + id,
            WordSpan::at(prior, source).get(id) - removed + inserted,
        );
    }
    if id < parameters.members {
        let actor = WordSpan::at(prior, parameters.source + parameters.border).get(id);
        let cell = previous_cell(&actors, &parameters.grid, actor);
        let removed = changed_offset(
            changes,
            parameters.removed_start,
            parameters.removed_count,
            cell,
            actor,
        );
        let listed = removed < parameters.removed_count
            && change(
                &records,
                parameters.removed_start + removed,
                SpatialRecord::ACTOR,
            ) == actor;
        if !listed {
            let inserted = changed_offset(
                changes,
                parameters.inserted_start,
                parameters.inserted_count,
                cell,
                actor,
            );
            output.set(
                parameters.target + parameters.border + id - removed + inserted,
                actor,
            );
        }
    }
    if id < parameters.inserted_count {
        let at = parameters.inserted_start + id;
        let cell = change(&records, at, SpatialRecord::CELL);
        let actor = change(&records, at, SpatialRecord::ACTOR);
        let previous = prior_offset(prior, actor_tile, parameters, cell, actor);
        let removed = changed_offset(
            changes,
            parameters.removed_start,
            parameters.removed_count,
            cell,
            actor,
        );
        output.set(
            parameters.target + parameters.border + previous - removed + id,
            actor,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::Experiment;
    use crate::simulation::storage::layout::ActorMetadataRows;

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
                    birth: crate::simulation::registry::records::BirthCode::NONE,
                })
                .collect::<Vec<_>>();
            let rows = ActorMetadataRows::from_actors(&scenario, &previous);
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
            let prior_rows = ActorMetadataRows::from_actors(&scenario, &prior);
            let added_rows = ActorMetadataRows::from_actors(&scenario, &additions);
            let prior_actors = device.tensor(&prior_rows.words());
            let actors = super::super::extend_actors(&device, &prior_actors, &added_rows);
            let complete_rows = ActorMetadataRows::from_actors(&scenario, &initial.actors);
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
