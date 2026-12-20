use bad_econ_compute::{
    Device,
    parallel::roster::{Roster, RosterChange},
    storage::segments::Member,
};
use bad_econ_domain::{Actor, ActorRows, Scenario};
use bad_econ_economy::spatial::{SpatialGrid, SpatialIndexLayout, SpatialSegment};
use burn_wgpu::CubeTensor;

pub(crate) struct SpatialMigration<'a> {
    pub previous: &'a ActorRows,
    pub current: &'a ActorRows,
    pub arrivals: &'a [usize],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpatialPopulation {
    MarketActors,
    MarketFirms,
    QueryActors,
}

impl SpatialPopulation {
    const ALL: [Self; 3] = [Self::MarketActors, Self::MarketFirms, Self::QueryActors];

    fn grid(self, layout: SpatialIndexLayout) -> SpatialGrid {
        match self {
            Self::MarketActors | Self::MarketFirms => layout.market,
            Self::QueryActors => layout.query,
        }
    }

    fn includes(self, actor: &Actor) -> bool {
        match self {
            Self::MarketFirms => actor.kind.is_firm(),
            Self::MarketActors | Self::QueryActors => true,
        }
    }

    fn held(self, actors: &ActorRows) -> usize {
        match self {
            Self::MarketFirms => actors.firms(),
            Self::MarketActors | Self::QueryActors => actors.len(),
        }
    }

    fn roster(self, words: &CubeTensor, layout: SpatialIndexLayout) -> Roster<'_> {
        let market = |segment| Roster {
            words,
            offsets: layout.segment(segment),
            members: layout.segment(segment) + layout.cells() + 1,
        };
        match self {
            Self::MarketActors => market(SpatialSegment::Actors),
            Self::MarketFirms => market(SpatialSegment::Firms),
            Self::QueryActors => Roster {
                words,
                offsets: layout.query_offsets(),
                members: layout.query_members(),
            },
        }
    }

    fn members(
        self,
        grid: SpatialGrid,
        actors: &ActorRows,
        rows: impl Iterator<Item = usize>,
    ) -> Vec<Member<u32>> {
        let mut members = rows
            .filter_map(|row| {
                let actor = actors.at(row);
                self.includes(&actor).then(|| Member {
                    group: grid.cell(actor.position) as usize,
                    entry: row as u32,
                })
            })
            .collect::<Vec<_>>();
        members.sort_unstable_by_key(|member| (member.group, member.entry));
        members
    }
}

struct PopulationChange {
    population: SpatialPopulation,
    held: usize,
    leaving: Vec<Member<u32>>,
    joining: Vec<Member<u32>>,
}

pub(crate) struct SpatialChange {
    before: SpatialIndexLayout,
    after: SpatialIndexLayout,
    populations: [PopulationChange; 3],
}

impl SpatialChange {
    pub fn of(scenario: &Scenario, migration: SpatialMigration<'_>) -> Self {
        let SpatialMigration {
            previous,
            current,
            arrivals,
        } = migration;
        let [before, after] = [previous, current]
            .map(|actors| SpatialIndexLayout::new(scenario.config(), actors.len()));
        let moved = || arrivals.iter().copied();
        Self {
            before,
            after,
            populations: SpatialPopulation::ALL.map(|population| {
                let grid = population.grid(after);
                PopulationChange {
                    population,
                    held: population.held(previous),
                    leaving: population.members(grid, previous, moved()),
                    joining: population.members(
                        grid,
                        current,
                        moved().chain(previous.len()..current.len()),
                    ),
                }
            }),
        }
    }

    pub fn apply(self, device: &Device, spatial: &CubeTensor) -> CubeTensor {
        let Self {
            before,
            after,
            populations,
        } = self;
        let migrated = device.empty(after.words());
        device.clear(&migrated);
        populations.into_iter().for_each(|change| {
            let PopulationChange {
                population,
                held,
                leaving,
                joining,
            } = change;
            RosterChange {
                source: population.roster(spatial, before),
                target: population.roster(&migrated, after),
                groups: population.grid(after).cells() as usize,
                held,
                leaving,
                joining,
            }
            .run(device);
        });
        migrated
    }
}

#[cfg(test)]
mod tests {
    use super::{super::metadata::ActorProfiles, *};
    use anyhow::Result;
    use bad_econ_domain::{Experiment, Identity, Position};
    use bad_econ_economy::{layout::ActorMetadataRows, spatial::SpatialIndex};

    #[test]
    fn migrating_spatial_growth_matches_complete_indexes_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(257, 42, Experiment::Transport)?;
        let initial = scenario.initial()?;
        let device = bad_econ_compute::testing::device(64)?;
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
                actor.identity = Identity(actor.identity.0 + 10_000 + generation * 10 + offset);
                actor.position = Position {
                    x: offset as u32 * 300,
                    y: generation as u32 * 200,
                };
                actor
            }));
            let spatial = device.tensor(&SpatialIndex::from_actors(&scenario, &previous).words);
            let migrated = SpatialChange::of(
                &scenario,
                SpatialMigration {
                    previous: &previous,
                    current: &current,
                    arrivals: &indices,
                },
            )
            .apply(&device, &spatial);
            let expected = SpatialIndex::from_actors(&scenario, &current).words;
            assert_eq!(device.read(&migrated)?, expected, "generation {generation}");
            previous = current;
        }
        Ok(())
    }

    #[test]
    fn incremental_growth_matches_complete_indexes_and_profiles_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(257, 42, Experiment::Transport)?;
        let initial = scenario.initial()?;
        let expected = SpatialIndex::new(&scenario, &initial);
        let complete = ActorMetadataRows::from_actors(&scenario, &initial.actors).words();
        let device = bad_econ_compute::testing::device(64)?;
        for before in [1, 31, 128, initial.actors.len() - 1] {
            let prior = initial.actors.iter().take(before).collect::<ActorRows>();
            let held = ActorMetadataRows::from_actors(&scenario, &prior).words();
            let profiles = ActorProfiles {
                device: &device,
                scenario: &scenario,
                words: &device.tensor(&held),
            };
            assert_eq!(
                device.read(&profiles.extended(&initial.actors))?,
                complete,
                "before {before}"
            );
            let spatial = device.tensor(&SpatialIndex::from_actors(&scenario, &prior).words);
            let migrated = SpatialChange::of(
                &scenario,
                SpatialMigration {
                    previous: &prior,
                    current: &initial.actors,
                    arrivals: &[],
                },
            )
            .apply(&device, &spatial);
            assert_eq!(device.read(&migrated)?, expected.words, "before {before}");
        }
        Ok(())
    }
}
